"""Score private predictions after joining reference scores by submission and part."""

import argparse
from pathlib import Path

import numpy as np

from .score_io import (DESIGNS, FUSION, PARTS, POSITIONAL, SEEDS, aligned, cube,
                       put, read_raw, records, write_csv)

METRICS = ("RMSE", "MAE", "PCC")
POINT_PLUS_DRAWS = 10001


def reference_scores(path):
    labels = {}
    for row in records(path):
        part = row["part"]
        if part not in PARTS + ("Overall",):
            raise ValueError("Unrecognized reference part")
        put(labels.setdefault(part, {}), row["submission_id"], float(row["gold"]))
    if not labels:
        raise ValueError("Empty reference labels")
    return labels


def linear_scores(path):
    estimates = {}
    if path:
        for row in records(path):
            key = (row["part"], row["system"])
            if key[0] not in PARTS or key[1] not in DESIGNS:
                raise ValueError("Unrecognized linear estimate")
            put(estimates.setdefault(key, {}), row["submission_id"], float(row["prediction"]))
    return estimates


def matched_weights(n):
    """Use the same bootstrap multiplicities for every system, seed and part."""
    rng = np.random.default_rng(2026)
    weights = np.ones((POINT_PLUS_DRAWS, n), dtype=np.uint16)
    for start in range(1, POINT_PLUS_DRAWS, 250):
        size = min(250, POINT_PLUS_DRAWS - start)
        sample = rng.integers(0, n, (size, n), dtype=np.int32)
        rows = np.arange(size, dtype=np.int64)[:, None] * n
        counts = np.bincount((sample + rows).ravel(), minlength=size * n)
        weights[start:start + size] = counts.reshape(size, n)
    return weights


def measure(gold, scores, weights):
    error = scores - gold
    g = gold - gold.mean()
    p = scores - scores.mean()
    moments = np.column_stack((error ** 2, abs(error), g, p, g * p, g ** 2, p ** 2))
    sums = weights @ moments
    count = weights.sum(axis=1, keepdims=True)
    avg = np.divide(sums, count, out=np.full_like(sums, np.nan), where=count > 0)
    cov = avg[:, 4] - avg[:, 2] * avg[:, 3]
    den = np.sqrt(np.maximum(0, avg[:, 5] - avg[:, 2] ** 2) *
                  np.maximum(0, avg[:, 6] - avg[:, 3] ** 2))
    corr = np.divide(cov, den, where=den > 1e-14, out=np.full_like(cov, np.nan))
    return np.column_stack((np.sqrt(avg[:, 0]), avg[:, 1], np.clip(corr, -1, 1)))


def integrate_draws(scores):
    """Pool squared losses before the root; average per-draw correlations."""
    values = np.stack(scores)
    result = values.mean(axis=0)
    result[:, 0] = np.sqrt(np.square(values[:, :, 0]).mean(axis=0))
    return result


def append_metric(rows, part, family, name, mode, scores, n, seed="", spread=None):
    row = {"part": part, "analysis": family, "system": name, "mode": mode, "seed": seed, "n": n}
    row.update(zip(METRICS, scores[0]))
    row.update(zip((m + "_sd" for m in METRICS), spread if spread is not None else ("",) * len(METRICS)))
    rows.append(row)


def analyze(part, family, y, systems, weights, metrics, intervals):
    lookup = {}
    for system, values in systems.items():
        # One row per independent perturbation after averaging training seeds.
        ensemble = integrate_draws([measure(y, p, weights) for p in values.mean(axis=0)])
        lookup[system, "A_single"] = ensemble
        append_metric(metrics, part, family, system, "A_single", ensemble, len(y))
        if len(values) == 1:
            continue  # Linear baselines are fitted on features or seed-ensemble scores.
        per_seed = []
        conditions = []
        for seed, draws in zip(SEEDS, values):
            scores = [measure(y, p, weights) for p in draws]
            conditions.extend(scores)
            per_seed.append(integrate_draws(scores))
            append_metric(metrics, part, family, system, "single_seed", per_seed[-1], len(y), seed)
        if family == "P3_position":
            marginal = integrate_draws(conditions)
        else:
            # The four-part analysis averages each seed's metric, including RMSE.
            marginal = np.mean(per_seed, axis=0)
        lookup[system, "B_single"] = marginal
        spread = np.std([s[0] for s in per_seed], axis=0, ddof=1)
        append_metric(metrics, part, family, system, "B_single", marginal, len(y), spread=spread)
    pairs = [("G2", "G1"), ("G2_cal", "G1_cal"), (FUSION, "G1_cal"),
             ("G2_cal", FUSION), ("G2", FUSION)]
    if family == "P3_position":
        pairs = [("G3", "G4"), ("G3", "G2"), ("G3", "G3_on_G4")]
    for left, right in pairs:
        for mode in ("A_single", "B_single"):
            if (left, mode) not in lookup or (right, mode) not in lookup:
                continue
            delta = lookup[left, mode] - lookup[right, mode]
            for j, metric in enumerate(METRICS):
                finite = delta[1:, j][np.isfinite(delta[1:, j])]
                lo, hi = np.percentile(finite, [2.5, 97.5]) if len(finite) else (np.nan, np.nan)
                intervals.append({"part": part, "analysis": family, "left": left, "right": right,
                                  "mode": mode, "metric": metric, "n": len(y), "delta": delta[0, j],
                                  "ci_low": lo, "ci_high": hi, "resamples": len(delta) - 1,
                                  "effective": len(finite), "bootstrap_seed": 2026})


def run(args):
    labels = reference_scores(args.gold)
    raw = read_raw(args.raw)
    linear = linear_scores(args.linear)
    parts = [p for p in PARTS if p in labels]
    if set(parts) != {p for p, _ in raw}:
        raise ValueError("Reference and neural prediction parts differ")
    if args.linear and set(linear) != {(p, system) for p in parts for system in DESIGNS}:
        raise ValueError("Incomplete linear estimates")
    union = sorted(set().union(*(labels[p] for p in parts)))
    all_weights = matched_weights(len(union))
    positions = {sid: i for i, sid in enumerate(union)}
    metrics, intervals = [], []
    part_scores = {}
    for part in parts:
        ids = sorted(labels[part])
        y = aligned(labels[part], ids)
        weights = all_weights[:, [positions[i] for i in ids]].astype(float, order="C")
        main = {g: cube(raw, part, g, ids) for g in ("G1", "G2")}
        for name in DESIGNS:
            if (part, name) in linear:
                main[name] = aligned(linear[part, name], ids)[None, None, :]
        analyze(part, "main", y, main, weights, metrics, intervals)
        part_scores[part] = (ids, main)
        if part == "P3" and any((part, g) in raw for g in POSITIONAL):
            pos = {g: cube(raw, part, g, ids) for g in ("G1", "G2") + POSITIONAL}
            analyze(part, "P3_position", y, pos, weights, metrics, intervals)
    if len(parts) == len(PARTS):
        common = sorted(set.intersection(*(set(labels[p]) for p in PARTS)))
        if not common:
            raise ValueError("No complete four-part submissions")
        y = np.mean([[labels[p][i] for i in common] for p in PARTS], axis=0)
        if "Overall" in labels:
            # Some submissions may have an official grade but lack a scorable part.
            official = [labels["Overall"][sid] for sid in common]
            np.testing.assert_array_equal(y, official)
        term = {k: [] for k in part_scores[PARTS[0]][1]}
        for ids, main in part_scores.values():
            lookup = {sid: i for i, sid in enumerate(ids)}
            take = [lookup[i] for i in common]
            for system, values in main.items():
                term[system].append(values[:, :, take])
        overall = {k: np.mean(v, axis=0) for k, v in term.items()}
        weights = all_weights[:, [positions[i] for i in common]].astype(float, order="C")
        analyze("Overall", "main", y, overall, weights, metrics, intervals)
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "metrics.csv", metrics)
    write_csv(args.out / "paired_bootstrap.csv", intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", required=True, type=Path,
                        help="Private gold CSV (submission_id,part,gold) or prepared Dev JSONL")
    parser.add_argument("--raw", required=True, nargs="+", type=Path)
    parser.add_argument("--linear", type=Path, help="Optional held-out or frozen linear scores")
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
