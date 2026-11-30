"""Apply completed endpoints to Dev or blind Eval and write raw continuous scores."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile


def conditions(group):
    if group != "G4":
        yield group, "", group
    if group in {"G3", "G4"}:
        output = "G3_on_G4" if group == "G3" else "G4"
        for draw in range(3):
            yield output, draw, f"G4_{draw}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory of prepared inputs")
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "eval"], required=True)
    parser.add_argument("--output", type=Path, required=True, help="New long-form CSV")
    parser.add_argument("--model", help="Local base snapshot or Hub repository")
    parser.add_argument("--revision", help="Optional Hub commit")
    parser.add_argument("--part", choices=["P1", "P3", "P4", "P5"])
    parser.add_argument("--group", choices=["G1", "G2", "G3", "G4"])
    parser.add_argument("--seed", type=int, choices=[1011, 2022, 3033])
    args = parser.parse_args()
    import torch
    from . import model as m

    if args.output.exists():
        raise FileExistsError(f"Choose a new prediction file: {args.output}")
    cfg = json.loads(m.CONFIG.read_text())
    jobs = m.configurations(args.part, args.group, args.seed)
    device = m.select_device()
    base, base_hash = m.resolve_base(args.model or cfg["base"], args.revision)
    codec = m.vocabulary(base)
    net = m.Regressor(base, cfg, m.SEEDS[0], device)
    net.eval()
    cfg_hash = m.digest_file(m.CONFIG)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=args.output.parent, delete=False)
    try:
        with tmp, torch.inference_mode():
            writer = csv.writer(tmp)
            writer.writerow(["submission_id", "part", "group", "seed", "shuffle", "prediction"])
            for part in dict.fromkeys(job[0] for job in jobs):
                rows = m.read_rows(args.data, args.split, part)
                encoded = {}
                for p, group, seed in jobs:
                    if p != part:
                        continue
                    folder = args.checkpoints / part / f"{group}_{seed}"
                    meta = m.restore_endpoint(net, folder, part, group, seed)
                    if (meta["binding"]["base_sha256"] != base_hash
                            or meta["binding"]["config_sha256"] != cfg_hash):
                        raise ValueError("Training and inference snapshot or configuration mismatch")
                    for label, draw, key in conditions(group):
                        if key not in encoded:
                            encoded[key] = m.encode(rows, key, codec, cfg["max_length"])
                        for start in range(0, len(rows), cfg["micro_batch"]):
                            subset = range(start, min(start + cfg["micro_batch"], len(rows)))
                            values = m.forward_batch(net, encoded[key], subset, codec.pad_token_id).cpu().tolist()
                            if len(values) != len(subset) or not all(map(math.isfinite, values)):
                                raise ValueError("Invalid endpoint predictions")
                            for i, prediction in zip(subset, values):
                                writer.writerow([rows[i]["submission_id"], part, label, seed, draw, prediction])
        # An exclusive link also protects against another process publishing the same path.
        args.output.hardlink_to(tmp.name)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
