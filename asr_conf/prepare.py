"""Build private part-level examples from the official reference-materials directory."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

import numpy as np

from .prompts import CONFIDENCE, PARTS, features, render

RID = re.compile(r"(.+)-(P[1-5])([0-9]+)\Z")
TIME = re.compile(r"(\d+)(?:\.(\d{1,2}))?\Z")
EXPECTED = {
    "train": {"P1": 3068, "P3": 3060, "P4": 3005, "P5": 3085},
    "dev": dict.fromkeys(PARTS, 438),
}


@contextmanager
def official_reader(path):
    """Accept an extracted corpus, its reference directory, or the official ZIP."""
    path = Path(path)
    if path.is_dir():
        roots = [path] if path.name == "reference-materials" else [
            path / "reference-materials", path / "sandi-corpus-2025/reference-materials"]
        roots = [root for root in roots if root.is_dir()]
        if len(roots) > 1:
            raise ValueError("Multiple corpus layouts found")
        if roots:
            yield lambda member: (roots[0] / member).read_text(encoding="utf-8-sig")
            return
        path = path / "sandi-corpus-2025.zip"
    with ZipFile(path) as archive:
        def read(member):
            options = [f"reference-materials/{member}", f"sandi-corpus-2025/reference-materials/{member}"]
            matches = [key for key in options if key in archive.NameToInfo]
            if not matches:
                raise FileNotFoundError(member)
            if len(matches) != 1:
                raise ValueError(f"Ambiguous member {member}")
            return archive.read(matches[0]).decode("utf-8-sig")
        yield read


def table(text):
    result = {}
    for line in text.splitlines():
        if line.strip():
            key, value = line.split("\t")
            if key in result:
                raise ValueError("Duplicate TSV key")
            result[key] = value
    return result


def ticks(text):
    match = TIME.fullmatch(text)
    if not match:
        raise ValueError("Expected nonnegative CTM time in centiseconds")
    return int(match[1]) * 100 + int((match[2] or "").ljust(2, "0"))


def parse_ctm(text, listed):
    entries = defaultdict(list)
    for line in text.splitlines():
        if not line.strip():
            continue
        rid, channel, start, duration, word, probability = line.split()
        if rid not in listed:
            continue  # Flist alone decides which question recordings enter a score.
        start = ticks(start)
        ticks(duration)
        p = float(probability)
        if channel != "1" or not (0 <= p <= 1):
            raise ValueError("Invalid CTM channel or probability")
        entries[rid].append((start, word, p))
    return {rid: [(w, p) for _, w, p in sorted(seq, key=lambda x: x[0])]
            for rid, seq in entries.items()}


def question_texts(read, split):
    prompts = {}
    for kind in ("trans-ref", "notrans-quesonly"):
        try:
            records = json.loads(read(f"annotations/{split}-{kind}.json"))["files"]
        except FileNotFoundError:
            if split == "eval":
                continue
            raise
        for entry in records:
            rid = entry["File-id"]
            match = RID.fullmatch(rid)
            if not match or match[2] not in PARTS:
                continue
            if rid in prompts:
                raise ValueError("Nonunique question metadata")
            question = entry["Question"]
            if isinstance(question, str):
                question = json.loads(question)
            # Decode newlines escaped inside the released question field.
            prompt = re.sub(r"\\+n", "\n", question["text"])
            prompts[rid] = prompt if prompt.strip() else "[question unavailable]"
    return prompts


def prepare_part(read, split, part, prompts, means, check_counts):
    stem = f"{split}-sla-{part}"
    files = table(read(f"flists.flac/{stem}.tsv"))
    ctm = parse_ctm(read(f"pre-norm/{stem}.ctm"), files)
    groups = defaultdict(list)
    for rid, filename in files.items():
        match = RID.fullmatch(rid)
        if not match or match[2] != part or Path(filename).stem != rid:
            raise ValueError("Recording ID, part and flist filename must agree")
        sid, _, number = match.groups()
        groups[sid].append((int(number), rid, prompts[rid], ctm.get(rid, [])))
    if not groups:
        raise ValueError(f"No scoring units in {split}/{part}")
    if split != "eval":
        marks = table(read(f"sla-marks/{stem}.tsv"))
        if groups.keys() != marks.keys():
            raise ValueError("Scored submissions differ from the flist")
        if check_counts and len(groups) != EXPECTED[split][part]:
            raise ValueError(f"Unexpected submission count for {split}/{part}")
    rows = []
    for sid, units in sorted(groups.items()):
        units.sort(key=lambda u: (u[0], u[1]))
        if len(set(u[0] for u in units)) != len(units):
            raise ValueError("Duplicate within-part question number")
        row = {"split": split, "part": part, "submission_id": sid, "recording_ids": [u[1] for u in units],
               "features": features([u[3] for u in units])}
        if split != "eval":
            row["gold"] = float(marks[sid])
            if not math.isfinite(row["gold"]):
                raise ValueError("Invalid score")
        rows.append(row)
    if split == "train":
        populated = [r["features"] for r in rows if r["features"]["word_count"]]
        if not populated:
            raise ValueError(f"No training words in {part}")
        means[part] = {k: float(np.mean([f[k] for f in populated])) for k in CONFIDENCE}
    for row in rows:
        if not row["features"]["word_count"]:
            row["features"].update(means[part])
        row["texts"] = render(part, groups[row["submission_id"]], row["features"], split)
    if part == "P3":
        rows.sort(key=lambda r: r["recording_ids"][0])
    return rows


def write_private(path, lines):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        try:
            handle.writelines(line + "\n" for line in lines)
            handle.close()
            os.replace(handle.name, path)
        finally:
            Path(handle.name).unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--corpus", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--split", choices=("train", "dev", "eval"),
                     help="Default: prepare train then dev. Eval uses only prompts, flists and CTMs.")
    cli.add_argument("--allow-subset", action="store_true", help="Permit smaller Train/Dev fixture counts.")
    args = cli.parse_args()
    out = args.output
    if out.resolve().is_relative_to(args.corpus.resolve()):
        cli.error("Choose a private output directory outside the corpus")
    out.mkdir(parents=True, exist_ok=True)
    means_path = out / "train_conf_means.json"
    splits = [args.split] if args.split else ["train", "dev"]
    if splits[0] != "train" and not means_path.is_file():
        cli.error("Prepare train first to freeze the confidence imputation values")
    means = {} if splits[0] == "train" else json.loads(means_path.read_text(encoding="utf-8"))
    prior = set()
    for s in ("train", "dev"):
        # Independent CLI invocations still check submission-level separation.
        if s not in splits and (s == "train" or splits == ["eval"]) and (out / f"{s}.jsonl").is_file():
            with (out / f"{s}.jsonl").open(encoding="utf-8") as handle:
                prior.update(json.loads(line)["submission_id"] for line in handle)
    with official_reader(args.corpus) as read:
        for split in splits:
            prompts = question_texts(read, split)
            rows = [row for part in PARTS for row in prepare_part(
                read, split, part, prompts, means, not args.allow_subset)]
            ids = {row["submission_id"] for row in rows}
            if ids & prior:
                raise ValueError("Submission overlap across splits")
            prior.update(ids)
            write_private(out / f"{split}.jsonl",
                          (json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rows))
            if split == "train":
                write_private(means_path, [json.dumps(means, allow_nan=False, indent=2)])
            print(f"{split}: {len(rows)} part-level examples")


if __name__ == "__main__":
    main()
