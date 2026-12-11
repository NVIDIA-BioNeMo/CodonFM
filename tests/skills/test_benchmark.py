# SPDX-License-Identifier: Apache-2.0
"""Regression checks for saved-output comparisons from source or installed skills."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

SKILLS = Path(os.environ.get("CODONFM_SKILL_ROOT", Path(__file__).resolve().parents[2] / "skills"))
SKILL = SKILLS / "codonfm-benchmark"
spec = importlib.util.spec_from_file_location("codonfm_benchmark", SKILL / "scripts/benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(SKILL / "evals/files", self.root, dirs_exist_ok=True)
        self.manifest = self.root / "comparison.json"
        self.config = json.loads(self.manifest.read_text())

    def csv(self, name, headers, rows):
        with (self.root / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(rows)

    def run_manifest(self):
        self.manifest.write_text(json.dumps(self.config))
        return benchmark.run(self.manifest)

    def test_packaged_eval_inputs(self):
        suite = json.loads((SKILL / "evals/evals.json").read_text())
        self.assertEqual(suite["skill_name"], SKILL.name)
        for case in suite["evals"]:
            for path in case["files"]:
                self.assertTrue((SKILL / "evals" / path).is_file(), path)
            if case.get("expected_script"):
                self.assertTrue((SKILL / "scripts" / case["expected_script"]).is_file())

    def test_score_csv_reordering_and_coverage(self):
        report = self.run_manifest()
        self.assertEqual([r["mean"] for r in report["results"]], [1.0, 0.75])
        self.assertEqual(report["evaluation_sets"]["cohort"]["test_count"], 4)
        self.assertTrue(all(r["sd"] is None for r in report["results"]))
        with (self.root / "model_a.csv").open() as handle:
            rows = list(csv.reader(handle))[1:]
        self.csv("model_a.csv", ("id", "llr"), reversed(rows))
        self.assertEqual(self.run_manifest(), report)
        for bad, error in ((rows[:-1], "missing IDs"), (rows + [rows[0]], "duplicate ID"),
                           (rows + [["new", "1"]], "extra IDs"),
                           ([[rows[0][0], "nan"], *rows[1:]], "numeric values")):
            self.csv("model_a.csv", ("id", "llr"), bad)
            with self.assertRaisesRegex(ValueError, error):
                self.run_manifest()

    def test_matched_membership_and_rank_test(self):
        members = [("first", "case-A"), ("first", "control-B"), ("second", "case-A"),
                   ("second", "case-B"), ("second", "control-A"), ("second", "control-B")]
        self.csv("members.csv", ("replicate", "id"), members)
        self.config.update(protocol="matched_subsamples", metric="mannwhitney_p", membership_csv="members.csv",
                           matching_criteria="fixed illustrative membership")
        report = self.run_manifest()
        expected = mannwhitneyu([0.9, 0.8], [0.1, 0.2], alternative="two-sided").pvalue
        self.assertAlmostEqual(report["results"][0]["by_split"]["second"], expected)
        self.assertEqual(report["evaluation_sets"]["first"]["test_ids"], ["case-A", "control-B"])
        self.assertIn("membership_sha256", report)
        for bad, error in ((members + [members[0]], "Duplicate membership"),
                           (members[1:], "both binary classes")):
            self.csv("members.csv", ("replicate", "id"), bad)
            with self.assertRaisesRegex(ValueError, error):
                self.run_manifest()

    def test_folds_and_holdout_use_original_assignments(self):
        ids = ["001", "002", "gène-3", "004", "005", "006", "007", "008", "009"]
        y = np.array([1., 3., 5., 2., 4., 6., 0., 2., 4.])
        folds = np.repeat(["A", "B", "C"], 3)
        splits = np.repeat(["train", "test", "val"], 3)
        features = np.column_stack((y, 3 * y))
        forest = {"n_estimators": 16, "max_depth": 4, "random_state": 17}
        self.csv("labels.csv", ("id", "label", "fold", "split", "group"),
                 zip(ids, y, folds, splits, folds))
        self.config["dataset"]["group_col"] = "group"
        self.config["forest"] = forest
        order = np.array([2, 4, 0, 8, 6, 1, 7, 3, 5])
        for i, model in enumerate(self.config["models"]):
            path = self.root / str(i)
            path.mkdir()
            del model["scores_csv"]
            model["predictions"] = path.name
            np.save(path / "ids_merged.npy", [ids[n].encode("utf-8") for n in order])
            np.save(path / "embeddings_merged.npy", features[order] * (i + 1))
        for protocol, metric in (("folds", "r2"), ("holdout", "spearman")):
            self.config.update(protocol=protocol, metric=metric)
            report = self.run_manifest()
            sets = {name: (folds != name, folds == name) for name in set(folds)} if protocol == "folds" else {
                "test": (splits == "train", splits == "test")}
            for name, (train, test) in sets.items():
                order_ids = sorted(np.flatnonzero(train), key=ids.__getitem__)
                estimator = RandomForestRegressor(**forest, n_jobs=1).fit(features[order_ids], y[order_ids])
                pred = estimator.predict(features[test])
                expected = r2_score(y[test], pred) if metric == "r2" else spearmanr(y[test], pred).statistic
                for model in report["results"]:
                    self.assertAlmostEqual(model["by_split"][name], expected)
                self.assertEqual(report["evaluation_sets"][name]["test_ids"],
                                 sorted(identifier for identifier, kept in zip(ids, test) if kept))
        self.config.update(protocol="folds", metric="r2")
        for problem, groups, error in (([" A", *folds[1:]], list(ids), "whitespace"),
                                       (folds, ["shared"] * len(ids), "crosses source")):
            self.csv("labels.csv", ("id", "label", "fold", "group"), zip(ids, y, problem, groups))
            with self.assertRaisesRegex(ValueError, error):
                self.run_manifest()

    def test_malformed_model_and_duplicate_checkpoint(self):
        model = self.config["models"][0]
        for second, error in ((None, "JSON object"), (model, "Duplicate checkpoint")):
            self.config["models"][1] = second
            with self.assertRaisesRegex(ValueError, error):
                self.run_manifest()


if __name__ == "__main__":
    unittest.main()
