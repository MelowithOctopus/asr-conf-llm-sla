"""Cross-fit on Dev, seal the linear endpoints, then apply to blind inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .score_io import (BASELINE, CONFIDENCE, DESIGNS, LENGTHS, PARTS,
                       cube, publish, put, read_raw, records, write_csv)

ALPHAS = (1000., 100., 10., 1., .1)


def folds():
    return KFold(n_splits=5, shuffle=True, random_state=2026)


def read_parts(directory, split):
    parts = {p: {} for p in PARTS}
    for row in records(directory / f"{split}.jsonl"):
        if split == "eval" and "gold" in row:
            raise ValueError("Blind application requires label-free Eval inputs")
        part = row["part"]
        info = {k: float(row["features"][k]) for k in LENGTHS + CONFIDENCE}
        if not np.isfinite(list(info.values())).all():
            raise ValueError("Expected finite features, including the frozen Train fill for empty parts")
        if split in ("train", "dev"):
            info["gold"] = float(row["gold"])
            if not np.isfinite(info["gold"]):
                raise ValueError("Nonfinite reference score")
        put(parts[part], row["submission_id"], info)
    if not all(parts.values()):
        raise ValueError(f"Missing part in {split}")
    return parts


def columns(part_rows, names):
    return np.asarray([[part_rows[sid][k] for k in names] for sid in sorted(part_rows)])


def digest_id(sid):
    return hashlib.sha256(sid.encode("utf-8")).hexdigest()


def attach_scores(part, rows, raw):
    ids = sorted(rows)
    for group in ("G1", "G2"):
        values = cube(raw, part, group, ids).mean(axis=0)[0]
        for sid, value in zip(ids, values):
            rows[sid][group + "_raw"] = value


def fit(x, y, names):
    if len(names) == 1:
        model = make_pipeline(StandardScaler(), LinearRegression()).fit(x, y)
        alpha = None
    else:
        # Each inner split fits a fresh scaler; the single-alpha RidgeCV
        # reproduces the estimator used in each cell of the archived grid.
        estimator = make_pipeline(StandardScaler(), RidgeCV())
        search = GridSearchCV(estimator, {"ridgecv__alphas": [[a] for a in ALPHAS]},
                              cv=folds(), scoring="neg_mean_squared_error",
                              n_jobs=1, refit=True, error_score="raise").fit(x, y)
        model = search.best_estimator_
        alpha = search.best_params_["ridgecv__alphas"][0]
    scaler, linear = model[0], model[1]
    return {"features": list(names), "n_fit": len(y), "alpha": alpha,
            "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": linear.coef_.tolist(), "intercept": float(linear.intercept_)}


def predict(spec, x):
    return (x - spec["mean"]) / spec["scale"] @ spec["coef"] + spec["intercept"]


def score_rows(part, ids, name, values, fold_numbers):
    return [{"part": part, "submission_id": sid, "system": name, "prediction": float(p), "fold": f}
            for sid, p, f in zip(ids, values, fold_numbers)]


def serialize(spec):
    return json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def lock_on_dev(args):
    if args.lock.exists():
        raise FileExistsError("Choose a fresh private lock path for a new fit")
    train, dev = (read_parts(args.data, split) for split in ("train", "dev"))
    dev_ids = sorted(dev[PARTS[0]])
    train_ids = set.union(*(set(r) for r in train.values()))
    if train_ids.intersection(dev_ids) or any(set(r) != set(dev_ids) for r in dev.values()):
        raise ValueError("Train/Dev overlap or unmatched Dev submissions across parts")
    outer = list(folds().split(dev_ids))
    fold_id = np.zeros(len(dev_ids), dtype=int)
    for j, (_, valid) in enumerate(outer, 1):
        fold_id[valid] = j
    raw = read_raw(args.raw)
    rules, output = {}, []
    for part in PARTS:
        attach_scores(part, dev[part], raw)
        rules[part] = {}
        for system, names in DESIGNS.items():
            source = train[part] if system == BASELINE else dev[part]
            x, y = columns(source, names), columns(source, ("gold",)).ravel()
            full = fit(x, y, names)
            rules[part][system] = dict(full, fit_split="train" if system == BASELINE else "dev")
            if system == BASELINE:
                estimates = predict(full, columns(dev[part], names))
            else:
                estimates = np.full(len(y), np.nan)
                for tr, valid in outer:
                    fitted = fit(x[tr], y[tr], names)
                    estimates[valid] = predict(fitted, x[valid])
            if not np.isfinite(estimates).all():
                raise ValueError("Incomplete held-out estimates")
            output.extend(score_rows(part, dev_ids, system, estimates, fold_id))
    state = {"version": 1, "fold_seed": 2026, "parts": rules,
             "fit_id_digests": sorted(map(digest_id, train_ids.union(dev_ids)))}
    envelope = {"sha256": hashlib.sha256(serialize(state)).hexdigest(), "state": state}
    args.lock.parent.mkdir(parents=True, exist_ok=True)
    if args.oof.resolve() == args.lock.resolve():
        raise ValueError("OOF scores and lock need distinct paths")
    write_csv(args.oof, output)
    with publish(args.lock) as handle:
        json.dump(envelope, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def apply_lock(args):
    envelope = json.loads(args.lock.read_text(encoding="utf-8"))
    state = envelope["state"]
    if hashlib.sha256(serialize(state)).hexdigest() != envelope["sha256"] or state["version"] != 1:
        raise ValueError("Frozen model integrity check failed")
    if args.out.resolve() == args.lock.resolve():
        raise ValueError("Output cannot overwrite the lock")
    fit_ids = set(state["fit_id_digests"])
    parts = read_parts(args.data, "eval")
    raw = read_raw(args.raw)
    output = []
    for part, rows in parts.items():
        ids = sorted(rows)
        if any(digest_id(i) in fit_ids for i in ids):
            raise ValueError("Application submissions overlap model-fitting data")
        attach_scores(part, rows, raw)
        for name, names in DESIGNS.items():
            spec = state["parts"][part][name]
            if tuple(spec["features"]) != names:
                raise ValueError("Frozen design changed")
            values = predict(spec, columns(rows, names))
            output.extend(score_rows(part, ids, name, values, [""] * len(ids)))
    write_csv(args.out, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for mode, fn in (("fit", lock_on_dev), ("apply", apply_lock)):
        sub = modes.add_parser(mode)
        sub.add_argument("--data", type=Path, required=True, help="Prepared split directory")
        sub.add_argument("--raw", type=Path, nargs="+", required=True, help="Private inference CSVs for this split")
        sub.add_argument("--lock", type=Path, required=True)
        sub.add_argument("--oof" if mode == "fit" else "--out", type=Path, required=True)
        sub.set_defaults(run=fn)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
