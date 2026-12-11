#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in live checks using a configured checkout and locally staged release weights."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def command(args, log):
    with log.open("a", encoding="utf-8") as handle:
        handle.write("\n" + repr([str(a) for a in args]) + "\n")
        handle.flush()
        subprocess.run([str(a) for a in args], stdout=handle, stderr=subprocess.STDOUT, check=True)


def runner(mode, name, dest, flags):
    command([sys.executable, "-m", "src.runner", mode, "--exp_name", name, "--num_nodes", "1",
             "--num_gpus", "1", "--num_workers", "0", "--val_batch_size", "2",
             "--out_dir", dest, *flags], dest.parent / (name + ".log"))


def ids_in(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return [r["id"] for r in csv.DictReader(handle)]


def evaluate(kind, name, model, ckpt, data, dest, context_length=64):
    task, dataset, process = {
        "embedding": ("embedding_prediction", "CodonBertDataset", "codon_sequence"),
        "score": ("mutation_prediction", "MutationDataset", "mutation_pred_mlm"),
        "heldout": ("downstream_prediction", "CodonBertDataset", "codon_sequence"),
    }[kind]
    predictions = dest / "predictions"
    flags = ["--task_type", task, "--dataset_name", dataset, "--process_item", process,
             "--data_path", data, "--model_name", model, "--checkpoint_path", ckpt,
             "--predictions_output_dir", predictions, "--context_length", str(context_length)]
    if kind == "score":
        flags += ["--mask_mutation", "--extract-seq"]
    runner("eval", name, dest, flags)
    actual = np.load(predictions / "ids_merged.npy", allow_pickle=False).astype(str).tolist()
    assert actual == ids_in(data), (kind, actual, ids_in(data))
    return predictions, actual


def inference(key, meta, checkpoint_root, out, skills):
    checkpoint = checkpoint_root / key / meta["filename"]
    sequences = skills / "codonfm-embed/evals/files/sequences_edge_cases.csv"
    variants = skills / "codonfm-score/evals/files/variants.csv"
    name = "embed-" + key
    pred, ids = evaluate("embedding", name, meta["model_name"], checkpoint, sequences, out / name)
    embeddings = np.load(pred / "embeddings_merged.npy", allow_pickle=False)
    assert embeddings.shape == (len(ids), meta["hidden_size"]) and np.isfinite(embeddings).all()
    name = "score-" + key
    pred, score_ids = evaluate("score", name, meta["model_name"], checkpoint, variants, out / name)
    result = subprocess.check_output([sys.executable, skills / "codonfm-score/scripts/score_table.py",
                                      variants, "--predictions", pred], text=True)
    rows = list(csv.DictReader(result.splitlines()))
    assert [row["id"] for row in rows] == score_ids
    return {"checkpoint": meta["repo_id"], "revision": meta["revision"], "shape": list(embeddings.shape),
            "embedding_ids": ids, "scored_ids": score_ids, "llr": [float(row["llr"]) for row in rows]}


def training(meta, checkpoint_root, out, skills, strategy, input_path):
    from src.utils.checkpoints import load_trusted_checkpoint
    from safetensors import safe_open

    skill = skills / "codonfm-finetune"
    prepared = out / "ribonn.csv"
    command([sys.executable, skill / "scripts/prepare_ribonn.py", "--input",
             input_path, "--output", prepared], out / "prepare.log")
    initial = checkpoint_root / "80m" / meta["filename"]
    ckpts = out / "train/checkpoints"
    guard = [sys.executable, skill / "scripts/check_run.py"]
    command([*guard, "init", "--checkpoints-dir", ckpts, "--pretrained-ckpt-path", initial], out / "prepare.log")
    flags = ["--model_name", "encodon_80m", "--dataset_name", "CodonBertDataset", "--process_item", "codon_sequence",
             "--data_path", prepared, "--finetune_strategy", strategy, "--use_downstream_head",
             "--loss_type", "regression", "--train_batch_size", "4", "--lr", "2e-5", "--context_length", "64",
             "--warmup_iterations", "1", "--val_check_interval", "1", "--checkpoint_every_n_train_steps", "1",
             "--checkpoints_dir", ckpts]
    if strategy == "lora":
        flags += ["--lora_r", "16", "--lora_alpha", "32", "--lora_dropout", "0.1"]
    steps = []
    for target in (1, 2):
        if target == 2:
            command([*guard, "resume", "--checkpoints-dir", ckpts], out / "prepare.log")
        runner("finetune", "training", out / "train", [*flags, "--pretrained_ckpt_path", initial, "--max_steps", str(target)])
        restored = load_trusted_checkpoint(ckpts / "last.ckpt")
        steps.append(int(restored["global_step"]))
        assert steps[-1] == target
        # A frozen encoder weight should exactly match the specified initial checkpoint after both fits.
        with safe_open(str(initial), framework="pt", device="cpu") as original:
            key = next(k for k in original.keys() if k.endswith("embeddings.word_embeddings.weight"))
            saved = restored["state_dict"]
            suffix = key.removeprefix("model.")
            matches = [k for k in saved if k == suffix or k.endswith("." + suffix)]
            assert len(matches) == 1 and saved[matches[0]].equal(original.get_tensor(key)), key
            if strategy == "lora" and target == 2:
                assert any(v.count_nonzero().item() for k, v in saved.items() if ".lora_B." in k)
        del restored
    with prepared.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        heldout = [row for row in reader if row["split"] == "test"]
    path = out / "heldout.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(heldout)
    pred, ids = evaluate("heldout", "heldout", "encodon_80m", ckpts / "last.ckpt", path, out / "heldout")
    values = np.load(pred / "predictions_merged.npy", allow_pickle=False)
    assert values.shape[0] == len(ids) == len(heldout) and np.isfinite(values).all()
    return {"strategy": strategy, "input": input_path.name, "global_steps": steps,
            "frozen_weight_verified": key, "heldout_ids": ids, "finite_predictions": len(ids)}


def compare_ribonn(keys, catalog, checkpoint_root, out, skills, runtime_revision):
    """Exercise the CPU benchmark with actual saved embeddings on the historical fixture."""
    skill = skills / "codonfm-finetune"
    fixture = skill / "evals/files/ribonn_smoke.tsv"
    revision = json.loads(fixture.with_suffix(".provenance.json").read_text())["upstream_revision"]
    prepared = out / "ribonn-benchmark.csv"
    command([sys.executable, skill / "scripts/prepare_ribonn.py", "--input", fixture, "--output", prepared],
            out / "prepare-benchmark.log")
    with prepared.open(newline="") as f:
        records = list(csv.DictReader(f))
    labels = out / "labels.csv"
    with labels.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("id", "label", "split"))
        writer.writerows((row["id"], row["value"], row["split"]) for row in records)
    models = []
    for key in keys:
        meta = catalog[key]
        name = "benchmark-" + key
        pred, ids = evaluate("embedding", name, meta["model_name"], checkpoint_root / key / meta["filename"],
                             prepared, out / name, context_length=2048)
        embeddings = np.load(pred / "embeddings_merged.npy", allow_pickle=False)
        assert embeddings.shape == (len(records), meta["hidden_size"]) and np.isfinite(embeddings).all()
        models.append({"checkpoint": meta["repo_id"], "revision": meta["revision"], "runtime_revision": runtime_revision,
                       "predictions": str(pred.relative_to(out))})
    config = {"dataset": {"name": "RiboNN 12-row smoke fixture", "revision": revision, "labels": labels.name},
              "protocol": "holdout", "metric": "r2", "reference": "independent functional test", "models": models}
    manifest = out / "comparison.json"
    manifest.write_text(json.dumps(config, indent=2) + "\n")
    run = subprocess.check_output([sys.executable, skills / "codonfm-benchmark/scripts/benchmark.py", manifest],
                                  text=True)
    report = json.loads(run)
    heldout = sorted(row["id"] for row in records if row["split"] == "test")
    assert report["n_labeled"] == len(records) == 12 and len(heldout) == 2
    assert report["evaluation_sets"]["test"] == {"train_count": 8, "test_count": 2, "test_ids": heldout}
    assert len(report["results"]) == len(models) and all(np.isfinite(x["mean"]) for x in report["results"])
    (out / "benchmark-results.json").write_text(run)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills-dir", type=Path, required=True, help="Source or installed toolkit skill root")
    parser.add_argument("--checkpoint-root", type=Path, required=True, help="One subdirectory per catalog key")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for this run")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--strategy", choices=["head_only_random", "lora"], default="head_only_random")
    parser.add_argument("--finetune-input", type=Path, help="RiboNN-format labeled TSV, defaults to the source skill fixture")
    parser.add_argument("--compare", nargs=2, metavar=("MODEL_A", "MODEL_B"), help="Compare two frozen models on the original RiboNN fixture")
    parser.add_argument("--runtime-revision", help="Exact checkout and any local attention patch for the comparison report")
    args = parser.parse_args()
    if args.compare and (not args.runtime_revision or len(set(args.compare)) != 2):
        parser.error("--compare requires two distinct models and --runtime-revision")
    skills = args.skills_dir.resolve()
    catalog = json.loads((skills / "codonfm-setup/references/checkpoints.json").read_text())
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    keys = list(catalog) if args.models is None else args.models
    report = {}
    for key in keys:
        report[key] = inference(key, catalog[key], args.checkpoint_root.resolve(), out, skills)
        (out / "evidence.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Passed", key, report[key]["shape"], flush=True)
    if args.finetune:
        input_path = args.finetune_input or skills / "codonfm-finetune/evals/files/ribonn_smoke.tsv"
        report["finetune"] = training(catalog["80m"], args.checkpoint_root.resolve(), out, skills,
                                      args.strategy, input_path.resolve())
        print("Passed finetune", report["finetune"], flush=True)
    if args.compare:
        report["benchmark"] = compare_ribonn(args.compare, catalog, args.checkpoint_root.resolve(), out, skills,
                                             args.runtime_revision)
        print("Passed benchmark", args.compare, flush=True)
    (out / "evidence.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
