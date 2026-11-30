"""Train the fixed four-epoch endpoints on the prepared Train split."""

import argparse
import fcntl
import gc
import json
import math
from pathlib import Path
import tempfile


def bind_pair(path, record):
    # Publish once, under a lock shared by paired groups for this part and seed.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if json.loads(path.read_text()) != record:
                raise ValueError("Initialization, inputs or epoch orders differ across paired groups")
        else:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=2) + "\n")
            tmp.replace(path)


def run(endpoint, source, signature, cfg, rows, codec, part, group, seed, device):
    import torch
    from safetensors.torch import save_file
    from transformers import get_cosine_schedule_with_warmup
    from . import model as m

    folder = endpoint.parent
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f".{group}_{seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        net = m.Regressor(source, cfg, seed, device)
        orders = m.epoch_orders(rows, seed, cfg)
        binding = dict(part=part, seed=seed, initial_sha256=m.state_digest(m.trainable_state(net)),
                       epoch_order_sha256=[digest for _, digest in orders], **signature)
        bind_pair(folder / f"pairing_{seed}.json", binding)
        scratch = folder / f".{group}_{seed}.latest.pt"
        if endpoint.exists():
            metadata = m.restore_endpoint(net, endpoint, part, group, seed)
            if metadata["binding"] != binding:
                raise ValueError("Existing endpoint uses another configuration or inputs")
            scratch.unlink(missing_ok=True)
            return

        key = f"G4_{m.SEEDS.index(seed)}" if group == "G4" else group
        seq = m.encode(rows, key, codec, cfg["max_length"])
        gold = torch.tensor([float(r["gold"]) for r in rows], dtype=torch.float32, device=device)
        if not torch.isfinite(gold).all():
            raise ValueError("Non-finite Train labels")
        effective, micro = cfg["effective_batch"], cfg["micro_batch"]
        steps_per_epoch = math.ceil(len(rows) / effective)
        total_steps = cfg["epochs"] * steps_per_epoch
        trainable = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        scheduler = get_cosine_schedule_with_warmup(
            opt, math.ceil(cfg["warmup_fraction"] * total_steps), total_steps
        )
        completed = 0
        if scratch.is_file():
            saved = torch.load(scratch, map_location="cpu", weights_only=True)
            if saved["binding"] != binding or saved["group"] != group:
                raise ValueError("Stale epoch checkpoint")
            params = {n: p for n, p in net.named_parameters() if p.requires_grad}
            if params.keys() != saved["state"].keys():
                raise ValueError("Incomplete trainable checkpoint")
            with torch.no_grad():
                for name, param in params.items():
                    param.copy_(saved["state"][name])
            opt.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            completed = saved["epoch"]
            if not 0 <= completed <= cfg["epochs"] or scheduler.last_epoch != completed * steps_per_epoch:
                raise ValueError("Unexpected optimizer step count")
            del saved
        for epoch in range(completed + 1, cfg["epochs"] + 1):
            m.seed_all(seed + epoch * cfg["epoch_seed_stride"])
            net.train()
            indices = orders[epoch - 1][0]
            loss_sum = 0.0
            for start in range(0, len(indices), effective):
                block = sorted(indices[start:start + effective], key=lambda i: len(seq[i]))
                opt.zero_grad(set_to_none=True)
                for offset in range(0, len(block), micro):
                    take = block[offset:offset + micro]
                    pred = m.forward_batch(net, seq, take, codec.pad_token_id)
                    loss = (pred - gold[take]).square().sum()
                    (loss / len(block)).backward()
                    loss_sum += loss.detach().item()
                torch.nn.utils.clip_grad_norm_(trainable, cfg["max_grad_norm"], error_if_nonfinite=True)
                opt.step()
                scheduler.step()
            next_file = scratch.with_suffix(".tmp")
            torch.save(dict(binding=binding, group=group, epoch=epoch, state=m.trainable_state(net),
                            optimizer=opt.state_dict(), scheduler=scheduler.state_dict()), next_file)
            next_file.replace(scratch)
            print(f"{part}/{group}/{seed} epoch {epoch}: train MSE {loss_sum / len(rows):.6f}", flush=True)

        meta = dict(part=part, group=group, seed=seed, epoch=cfg["epochs"], binding=binding,
                    final_sha256=m.state_digest(m.trainable_state(net)))
        with tempfile.TemporaryDirectory(dir=folder, prefix=".finishing-") as work:
            staging = Path(work) / "endpoint"
            net.qwen.save_pretrained(staging, safe_serialization=True, save_embedding_layers=False)
            adapter_config = staging / "adapter_config.json"
            config = json.loads(adapter_config.read_text())
            config["base_model_name_or_path"] = cfg["base"]
            adapter_config.write_text(json.dumps(config, indent=2) + "\n")
            (staging / "README.md").unlink(missing_ok=True)
            save_file({n: p.detach().cpu().contiguous() for n, p in net.head.state_dict().items()},
                      str(staging / "regression_head.safetensors"))
            meta["files"] = {name: m.digest_file(staging / name) for name in (
                "adapter_config.json", "adapter_model.safetensors", "regression_head.safetensors"
            )}
            (staging / "endpoint.json").write_text(json.dumps(meta, indent=2) + "\n")
            m.restore_endpoint(net, staging, part, group, seed)
            staging.rename(endpoint)
        scratch.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing train.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Directory for paired checkpoints")
    parser.add_argument("--model", help="Local base snapshot or Hub repository")
    parser.add_argument("--revision", help="Optional Hub commit")
    parser.add_argument("--part", choices=["P1", "P3", "P4", "P5"])
    parser.add_argument("--group", choices=["G1", "G2", "G3", "G4"])
    parser.add_argument("--seed", type=int, choices=[1011, 2022, 3033])
    args = parser.parse_args()
    import torch
    from . import model as m

    cfg = json.loads(m.CONFIG.read_text())
    jobs = m.configurations(args.part, args.group, args.seed)
    device = m.select_device()
    base, base_hash = m.resolve_base(args.model or cfg["base"], args.revision)
    codec = m.vocabulary(base)
    signature = dict(base_sha256=base_hash, config_sha256=m.digest_file(m.CONFIG),
                     data_sha256=m.digest_file(args.data / "train.jsonl"))
    for part in dict.fromkeys(job[0] for job in jobs):
        rows = m.read_rows(args.data, "train", part)
        if len(rows) != cfg["train_size"][part]:
            raise ValueError(f"Incomplete official training cohort for {part}")
        for p, group, seed in jobs:
            if p == part:
                endpoint = args.output / part / f"{group}_{seed}"
                run(endpoint, base, signature, cfg, rows, codec, part, group, seed, device)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
