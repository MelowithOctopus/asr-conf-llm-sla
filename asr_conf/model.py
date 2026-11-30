"""The paired LoRA text scorer and its shared input and checkpoint conventions."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "model.json"
PARTS = ("P1", "P3", "P4", "P5")
SEEDS = (1011, 2022, 3033)
GROUPS = ("G1", "G2", "G3", "G4")


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configurations(part=None, group=None, seed=None):
    result = []
    for p in PARTS if part is None else (part,):
        allowed = GROUPS if p == "P3" else GROUPS[:2]
        for g in allowed:
            if group is None or group == g:
                for s in SEEDS if seed is None else (seed,):
                    result.append((p, g, s))
    if not result:
        raise ValueError("No matching experiment: localized tags are defined only for P3")
    return result


def read_rows(data, split, part):
    if split not in {"train", "dev", "eval"}:
        raise ValueError("Unknown split")
    rows = []
    with (data / f"{split}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["part"] == part:
                if split == "eval" and "gold" in row:
                    raise ValueError("Blind inference requires prepared Eval inputs without labels")
                rows.append(row)
    if not rows or len({r["submission_id"] for r in rows}) != len(rows):
        raise ValueError(f"Missing or duplicated {split} submissions in {part}")
    # P3 training and Dev used full recording IDs. Blind inference used submission IDs.
    rows.sort(key=lambda r: order_id(r) if split != "eval" else r["submission_id"])
    return rows


def order_id(row):
    if row["part"] == "P3":
        rid, = row["recording_ids"]
        return rid
    return row["submission_id"]


def epoch_orders(rows, seed, cfg):
    output = []
    for epoch in range(1, cfg["epochs"] + 1):
        indices = list(range(len(rows)))
        random.Random(seed + epoch * cfg["epoch_seed_stride"]).shuffle(indices)
        sequence = "\n".join(order_id(rows[i]) for i in indices)
        output.append((indices, hashlib.sha256(sequence.encode()).hexdigest()))
    return output


def select_device():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required")
    return torch.device("cuda", 0)


class Regressor(torch.nn.Module):
    def __init__(self, source, cfg, seed, device, revision=None):
        super().__init__()
        if (cfg["precision"], cfg["head_precision"], cfg["gradient_checkpointing"],
                cfg["use_reentrant"]) != ("bfloat16", "float32", True, False):
            raise ValueError("Unexpected precision or gradient checkpointing protocol")
        seed_all(seed)
        base, info = AutoModelForCausalLM.from_pretrained(
            source, revision=revision, dtype=torch.bfloat16,
            attn_implementation=cfg["attention"], output_loading_info=True,
        )
        if any(info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Incomplete base checkpoint")
        base.config.use_cache = False
        if base.config.hidden_size != cfg["hidden_size"] or base.config._attn_implementation != "sdpa":
            raise ValueError("Unexpected backbone size or attention implementation")
        # The causal-LM class maps the released checkpoint onto its text backbone.
        # Reset after model construction so initialization is paired across conditions.
        seed_all(seed)
        self.qwen = get_peft_model(base, LoraConfig(**cfg["lora"]))
        self.qwen.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": cfg["use_reentrant"]}
        )
        self.head = torch.nn.Linear(cfg["hidden_size"], 1, dtype=torch.float32)
        self.to(device)
        names = {name for name, p in self.named_parameters() if p.requires_grad}
        targets = {n.split(".lora_A.", 1)[0].split(".")[-1] for n in names if ".lora_A." in n}
        if (targets != set(cfg["lora"]["target_modules"])
                or {n for n in names if ".lora_" not in n} != {"head.weight", "head.bias"}
                or not base.is_gradient_checkpointing):
            raise RuntimeError("Trainable parameters or checkpointing differ from the protocol")

    def forward(self, ids, mask):
        hidden = self.qwen.get_base_model().model(
            input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True
        ).last_hidden_state
        batch = torch.arange(ids.shape[0], device=ids.device)
        last = mask.sum(dim=1) - 1
        return self.head(hidden[batch, last].float()).squeeze(-1)


def vocabulary(source, revision=None):
    codec = AutoTokenizer.from_pretrained(source, revision=revision)
    if codec.pad_token_id is None or len(codec) != 248077:
        raise ValueError("Unexpected vocabulary; confidence markers use ordinary text pieces")
    return codec


def encode(rows, key, codec, max_length):
    texts = [r["texts"][key] for r in rows]
    ids = codec(texts, padding=False, truncation=False, add_special_tokens=True)["input_ids"]
    if len(ids) != len(rows) or any(not 0 < len(s) <= max_length for s in ids):
        raise ValueError("Empty or overlength input; the study uses untruncated text")
    return [torch.tensor(s, dtype=torch.long) for s in ids]


def forward_batch(model, sequences, indices, pad):
    batch = [sequences[i] for i in indices]
    device = model.head.weight.device
    ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=pad).to(device)
    lengths = torch.tensor([len(s) for s in batch], device=device)
    mask = torch.arange(ids.size(1), device=device)[None, :] < lengths[:, None]
    return model(ids, mask.long())


def trainable_state(model):
    return {n: p.detach().cpu().contiguous() for n, p in model.named_parameters() if p.requires_grad}


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def restore_endpoint(model, directory, part, group, seed):
    metadata = json.loads((directory / "endpoint.json").read_text())
    if (metadata["part"], metadata["group"], metadata["seed"], metadata["epoch"]) != (part, group, seed, 4):
        raise ValueError("Endpoint identity or training budget mismatch")
    for name in ("adapter_config.json", "adapter_model.safetensors", "regression_head.safetensors"):
        if digest_file(directory / name) != metadata["files"][name]:
            raise ValueError(f"Endpoint artifact failed verification: {name}")
    adapter = load_file(str(directory / "adapter_model.safetensors"))
    set_peft_model_state_dict(model.qwen, adapter, adapter_name="default")
    model.head.load_state_dict(load_file(str(directory / "regression_head.safetensors")), strict=True)
    if state_digest(trainable_state(model)) != metadata["final_sha256"]:
        raise ValueError("Restored adapter or regression head failed integrity verification")
    return metadata


def resolve_base(source, revision=None):
    """Pin Hub downloads to one snapshot and fingerprint local weights and vocabulary."""
    path = Path(source)
    if not path.is_dir():
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(
            source, revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"],
        ))
    files = sorted(p for p in path.iterdir()
                   if p.suffix in {".safetensors", ".model", ".tiktoken"}
                   or p.name in {"config.json", "tokenizer.json", "tokenizer_config.json",
                                 "vocab.json", "merges.txt", "special_tokens_map.json",
                                 "added_tokens.json", "model.safetensors.index.json"})
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("Base snapshot must include SafeTensors weights")
    fingerprint = hashlib.sha256()
    for p in files:
        fingerprint.update(f"{p.name}\n{digest_file(p)}\n".encode())
    return str(path), fingerprint.hexdigest()
