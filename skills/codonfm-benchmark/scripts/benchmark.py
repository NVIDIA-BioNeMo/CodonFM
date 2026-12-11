#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare saved EnCodon outputs against the same labeled records on CPU."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median, pstdev

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, roc_auc_score


def read_csv(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        missing = set(columns) - set(fields)
        if missing or len(fields) != len(set(fields)):
            raise ValueError(f"{path}: missing headers {sorted(missing)} or duplicate headers")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: empty or malformed CSV")
    return rows


def unique_ids(values, source):
    seen = set()
    for value in values:
        if not value.strip() or value in seen:
            raise ValueError(f"{source}: blank or duplicate ID {value!r}")
        seen.add(value)
    return seen


def require_text(mapping, key):
    if not isinstance(mapping, dict):
        raise ValueError(f"Expected a JSON object containing {key}")
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Provide a nonempty {key}")
    return value


def align_model(root, model, ids, regression):
    if "scores_csv" in model:
        if regression or "predictions" in model:
            raise ValueError("Supply one score CSV or one prediction directory for each checkpoint")
        path = root / model["scores_csv"]
        rows = read_csv(path, ("id", "llr"))
        source_ids = [r["id"] for r in rows]
        values = np.asarray([r["llr"] for r in rows], dtype=float)
    else:
        path = root / model["predictions"]
        raw_ids = np.load(path / "ids_merged.npy", allow_pickle=False)
        if raw_ids.ndim != 1 or raw_ids.dtype.kind not in "iuUS":
            raise ValueError(f"{path}: expected a vector of integer or text IDs")
        source_ids = (np.char.decode(raw_ids, "utf-8") if raw_ids.dtype.kind == "S"
                      else raw_ids.astype(str)).tolist()
        filename = "embeddings_merged.npy" if regression else "likelihood_ratios_merged.npy"
        values = np.load(path / filename, mmap_mode="r", allow_pickle=False)
    found = unique_ids(source_ids, path)
    missing = set(ids) - found
    extra = found - set(ids)
    if missing or extra:
        raise ValueError(f"{path}: missing IDs {sorted(missing)[:10]}, extra IDs {sorted(extra)[:10]}")
    if (values.ndim != (2 if regression else 1) or values.shape[0] != len(source_ids)
            or values.size == 0 or values.dtype.kind not in "fiu" or not np.isfinite(values).all()):
        raise ValueError(f"{path}: shape or numeric values are invalid for {len(ids)} IDs")
    position = {value: i for i, value in enumerate(source_ids)}
    return values[[position[value] for value in ids]]


def evaluations(root, config, protocol, ids, rows):
    """Build shared splits exactly once. Each pair is (training rows, evaluation rows)."""
    index = np.arange(len(ids))
    if protocol == "cohort":
        return {"cohort": (None, index)}
    if protocol == "matched_subsamples":
        require_text(config, "matching_criteria")
        members = read_csv(root / config["membership_csv"], ("replicate", "id"))
        positions = {identifier: i for i, identifier in enumerate(ids)}
        groups = {}
        for record in members:
            name, value = record["replicate"], record["id"]
            if not name or name != name.strip() or value not in positions:
                raise ValueError(f"Invalid matched-cohort membership {record}")
            group = groups.setdefault(name, set())
            if value in group:
                raise ValueError(f"Duplicate membership for {value!r} in replicate {name!r}")
            group.add(value)
        return {name: (None, np.array([positions[v] for v in sorted(group)]))
                for name, group in sorted(groups.items())}
    if protocol == "holdout":
        splits = np.array([row["split"] for row in rows])
        if set(splits) - {"train", "val", "test"} or not {"train", "test"} <= set(splits):
            raise ValueError("holdout requires train and test rows; val is optional")
        return {"test": (index[splits == "train"], index[splits == "test"])}
    folds = np.array([row["fold"] for row in rows])
    if any(not label or label != label.strip() for label in folds) or len(set(folds)) < 2:
        raise ValueError("folds requires at least two nonempty fold labels without surrounding whitespace")
    return {name: (index[folds != name], index[folds == name]) for name in sorted(set(folds))}


def regression_metric(metric, features, targets, train, test, forest):
    if len(test) < 2 or np.unique(targets[test]).size < 2:
        raise ValueError("Regression evaluation needs two or more distinct held-out target values")
    estimator = RandomForestRegressor(**forest)
    estimator.fit(features[train], targets[train])
    predictions = estimator.predict(features[test])
    if metric == "r2":
        return float(r2_score(targets[test], predictions))
    if np.unique(predictions).size < 2:
        raise ValueError("Spearman correlation is undefined for constant predictions")
    return float(spearmanr(targets[test], predictions).statistic)


def score_metric(metric, values, labels, test):
    y, scores = labels[test], values[test]
    if set(y) != {0, 1}:
        raise ValueError("Each variant evaluation needs both binary classes (benign=0, positive=1)")
    if metric == "auroc":
        return float(roc_auc_score(y, scores))
    return float(mannwhitneyu(scores[y == 1], scores[y == 0], alternative="two-sided").pvalue)


def run(manifest):
    config = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("The manifest must be a JSON object")
    root = manifest.parent
    dataset = config["dataset"]
    name, version = require_text(dataset, "name"), require_text(dataset, "revision")
    protocol, metric = config["protocol"], config["metric"]
    valid = {"holdout": ("r2", "spearman"), "folds": ("r2", "spearman"),
             "cohort": ("auroc", "mannwhitney_p"), "matched_subsamples": ("auroc", "mannwhitney_p")}
    if protocol not in valid or metric not in valid[protocol]:
        raise ValueError(f"Incompatible protocol and metric: {protocol!r}, {metric!r}")
    regression = protocol in {"holdout", "folds"}
    path = root / dataset["labels"]
    required = ["id", "label"] + (["split"] if protocol == "holdout" else ["fold"] if protocol == "folds" else [])
    rows = sorted(read_csv(path, required), key=lambda row: row["id"])
    ids = [row["id"] for row in rows]
    unique_ids(ids, path)
    if "group_col" in dataset:
        if not regression:
            raise ValueError("group_col applies to regression folds or holdout splits")
        column = require_text(dataset, "group_col")
        assignments = {}
        for row in rows:
            group = row.get(column, "")
            if not group or group != group.strip():
                raise ValueError(f"Missing or whitespace-padded group in {column} for {row['id']!r}")
            assignment = row["fold" if protocol == "folds" else "split"]
            if assignments.setdefault(group, assignment) != assignment:
                raise ValueError(f"Group {group!r} crosses source folds or splits")
    y = np.array([row["label"] for row in rows], dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Labels must be finite")
    if not regression and not set(y) <= {0, 1}:
        raise ValueError("Variant labels must be binary")
    splits = evaluations(root, config, protocol, ids, rows)
    if not isinstance(config["models"], list) or len(config["models"]) < 2:
        raise ValueError("Provide at least two checkpoints to compare")
    forest = {"n_estimators": 100, "max_depth": None, "random_state": 42, "n_jobs": 1}
    overrides = config.get("forest", {})
    if not isinstance(overrides, dict):
        raise ValueError("forest must be a JSON object")
    if set(overrides) - {"n_estimators", "max_depth", "random_state"}:
        raise ValueError("Supported forest options are n_estimators, max_depth, random_state")
    forest.update(overrides)
    if regression and not isinstance(forest["random_state"], int):
        raise ValueError("Supply an integer random_state for reproducible forests")
    report = {"dataset": {"name": name, "revision": version, "label_file": dataset["labels"],
                          "labels_sha256": sha256(path.read_bytes()).hexdigest()},
              "reference": config.get("reference", "independent evaluation"),
              "protocol": protocol, "metric": metric, "n_labeled": len(ids),
              "evaluation_sets": {}, "results": []}
    if "group_col" in dataset:
        report["dataset"]["group_col"] = dataset["group_col"]
    if regression:
        report["random_forest"] = forest
    else:
        report["score_direction"] = "log p(ref) - log p(alt); positive class label = 1"
    if protocol == "matched_subsamples":
        report["matching_criteria"] = config["matching_criteria"]
        report["membership_sha256"] = sha256((root / config["membership_csv"]).read_bytes()).hexdigest()
    for split, (train, test) in splits.items():
        report["evaluation_sets"][split] = {"train_count": 0 if train is None else len(train),
                                             "test_count": len(test), "test_ids": [ids[i] for i in test]}
    checkpoints = set()
    for model in config["models"]:
        identity = {key: require_text(model, key) for key in ("checkpoint", "revision", "runtime_revision")}
        key = tuple(identity.values())
        if key in checkpoints:
            raise ValueError(f"Duplicate checkpoint and runtime revision: {key}")
        checkpoints.add(key)
        values = align_model(root, model, ids, regression)
        scores = {}
        for split, (train, test) in splits.items():
            scores[split] = (regression_metric(metric, values, y, train, test, forest) if regression
                             else score_metric(metric, values, y, test))
        series = list(scores.values())
        report["results"].append({**identity, "by_split": scores, "mean": mean(series),
                                  "median": median(series), "sd": pstdev(series) if len(series) > 1 else None})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON; input paths are relative to this manifest")
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.manifest), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
