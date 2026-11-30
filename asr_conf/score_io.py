"""Private tabular inputs for the linear baselines and paired evaluation."""

import csv
import json
from pathlib import Path
from contextlib import contextmanager
from tempfile import NamedTemporaryFile

import numpy as np

from .prompts import CONFIDENCE, LENGTHS, PARTS

SEEDS = (1011, 2022, 3033)
POSITIONAL = ("G3", "G4", "G3_on_G4")
PERMUTED = ("G4", "G3_on_G4")
FUSION = "G1+7_conf_stats_RidgeCV"
BASELINE = "L+C_RidgeCV"
DESIGNS = {
    BASELINE: LENGTHS + CONFIDENCE,
    "G1_cal": ("G1_raw",),
    "G2_cal": ("G2_raw",),
    FUSION: ("G1_raw",) + CONFIDENCE,
}


def records(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        if Path(path).suffix == ".jsonl":
            for line in handle:
                yield json.loads(line)
        else:
            yield from csv.DictReader(handle)


def put(partition, sid, value):
    if not isinstance(sid, str) or not sid or sid in partition:
        raise ValueError("Empty or duplicate submission ID within one condition")
    partition[sid] = value


def aligned(mapping, ids):
    if set(mapping) != set(ids):
        raise ValueError("Incomplete or extra submission IDs in a score condition")
    values = np.asarray([mapping[sid] for sid in ids], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("A score is nonfinite")
    return values


def read_raw(paths):
    """Store each seed and each positional draw as a separate condition."""
    predictions = {}
    for path in paths:
        for row in records(path):
            part, group, seed = row["part"], row["group"], int(row["seed"])
            if group not in ("G1", "G2") + POSITIONAL or part not in PARTS or seed not in SEEDS:
                raise ValueError("Unrecognized part, system or training seed")
            if group in POSITIONAL and part != "P3":
                raise ValueError("Positional conditions apply to P3")
            draw = row["shuffle"]
            if (group in PERMUTED and draw not in ("0", "1", "2")) or (group not in PERMUTED and draw != ""):
                raise ValueError("Invalid shuffle index")
            condition = predictions.setdefault((part, group), {}).setdefault((seed, draw), {})
            put(condition, row["submission_id"], float(row["prediction"]))
    if not predictions:
        raise ValueError("Empty raw predictions")
    return predictions


def cube(raw, part, group, ids):
    """Dimensions are seed, shuffle, submission; require the complete product."""
    draws = ("0", "1", "2") if group in PERMUTED else ("",)
    conditions = raw[part, group]
    if set(conditions) != {(seed, draw) for seed in SEEDS for draw in draws}:
        raise ValueError(f"Missing seed or draw for {part} {group}")
    return np.stack([[aligned(conditions[seed, draw], ids) for draw in draws] for seed in SEEDS])


@contextmanager
def publish(path):
    """Publish a complete private artifact and refuse to clobber a different file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                              encoding="utf-8", newline="")
    staging = Path(temp.name)
    try:
        with temp:
            yield temp
        try:
            path.hardlink_to(staging)
        except FileExistsError:
            if path.read_bytes() != staging.read_bytes():
                raise
    finally:
        staging.unlink(missing_ok=True)


def write_csv(path, rows):
    with publish(path) as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
