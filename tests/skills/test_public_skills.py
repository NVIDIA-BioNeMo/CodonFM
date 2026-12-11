# SPDX-License-Identifier: Apache-2.0
"""Offline contract tests. CODONFM_SKILL_ROOT can point at the actual installed aggregate."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SKILLS = Path(os.environ.get("CODONFM_SKILL_ROOT", ROOT / "skills")).resolve()


def helper(skill, script):
    path = SKILLS / f"codonfm-{skill}/scripts/{script}.py"
    spec = importlib.util.spec_from_file_location(script, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call(skill, script, *args, ok=True):
    command = [sys.executable, SKILLS / f"codonfm-{skill}/scripts/{script}.py", *map(str, args)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    if (result.returncode == 0) != ok:
        raise AssertionError(f"{command}: {result.returncode}\n{result.stderr}\n{result.stdout[:400]}")
    return result.stdout if ok else result.stderr + result.stdout


class PublicSkillsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def test_packaged_evals_and_manifest_hashes(self):
        current_zips = set()
        for name in ("setup", "embed", "score", "finetune"):
            skill = SKILLS / ("codonfm-" + name)
            dataset = json.loads((skill / "evals/evals.json").read_text())
            self.assertEqual(dataset["skill_name"], skill.name)
            for example in dataset["evals"]:
                for path in example["files"]:
                    self.assertTrue((skill / "evals" / path).is_file(), path)
                if example.get("expected_script"):
                    self.assertTrue((skill / "scripts" / example["expected_script"]).is_file())
            for path in (skill / "evals/files").glob("*.zip"):
                with ZipFile(path) as archive:
                    manifest = json.loads(archive.read("source-manifest.json"))
                    self.assertEqual(set(archive.namelist()), set(manifest["sha256"]) | {"source-manifest.json"})
                    for key, digest in manifest["sha256"].items():
                        self.assertEqual(hashlib.sha256(archive.read(key)).hexdigest(), digest)
                    if path.name == "codonfm_source.zip":
                        self.assertTrue(manifest["revision"].startswith("f8e4c99"))
                        self.assertIn("uv.lock", manifest["sha256"])
                        current_zips.add(hashlib.sha256(path.read_bytes()).digest())
        self.assertEqual(len(current_zips), 1)

    def test_real_checkout_selection_and_custom_columns(self):
        files = SKILLS / "codonfm-embed/evals/files"
        for archive, count in (("codonfm_source_26457c3.zip", 3), ("codonfm_source_v1.1.zip", 4),
                               ("codonfm_source.zip", 4)):
            result = helper("embed", "validate_inputs")
            selection = result.runtime_from_source(files / archive)
            report = result.validate_csv(files / "sequences_edge_cases.csv", selection=selection)
            self.assertEqual(report["selected_rows"], count)
            self.assertEqual(report["test_rows"], 3)
            self.assertEqual(report["rows"][-1]["lost_codons"], 4)
        csv_path = self.tmp / "custom.csv"
        csv_path.write_text("id,cds,measurement\n001,ATG,0\n")
        out = json.loads(call("embed", "validate_inputs", csv_path, "--ref-seq-col", "cds",
                              "--value-col", "measurement", "--source", files / "codonfm_source_v1.1.zip"))
        self.assertEqual((out["selected_rows"], out["rows"][0]["id"]), (1, "001"))
        self.assertIn("legacy", call("embed", "validate_inputs", csv_path, "--ref-seq-col", "cds",
                                    "--value-col", "measurement", "--runtime", "26457c3", ok=False))

    def test_six_checkpoint_identities_and_hash_verification(self):
        resolver = helper("setup", "checkpoint")
        catalog = json.loads(resolver.CATALOG.read_text())
        self.assertEqual(len(catalog), 6)
        self.assertEqual({k: v["hidden_size"] for k, v in catalog.items()},
                         {"80m": 1024, "600m": 2048, "1b": 2048, "1b-cdwt": 2048, "5b": 4096, "5b-cdwt": 4096})
        self.assertEqual(len({v["sha256"] for v in catalog.values()}), 6)
        for key, data in catalog.items():
            self.assertRegex(data["revision"], r"^[0-9a-f]{40}$")
            self.assertEqual(json.loads(call("setup", "checkpoint", key))["repo_id"], data["repo_id"])
        fake = {**catalog["80m"], "size_bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest(),
                "config_sha256": hashlib.sha256(b"{}").hexdigest()}
        (self.tmp / fake["filename"]).write_bytes(b"x")
        (self.tmp / "config.json").write_bytes(b"{}")
        resolver.verify(self.tmp, fake)
        (self.tmp / fake["filename"]).write_bytes(b"y")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            resolver.verify(self.tmp, fake)

    def test_variant_table_and_errors(self):
        input_csv = SKILLS / "codonfm-score/evals/files/variants.csv"
        ids = json.loads(call("score", "score_table", input_csv))["validated_ids"]
        for name, data in {"ids": ids[::-1], "ref_likelihoods": [-1., -3.], "alt_likelihoods": [-3., -1.],
                           "likelihood_ratios": [2., -2.]}.items():
            np.save(self.tmp / f"{name}_merged.npy", data)
        table = list(csv.DictReader(call("score", "score_table", input_csv, "--predictions", self.tmp).splitlines()))
        self.assertEqual([r["id"] for r in table], ids)
        self.assertEqual([float(r["llr"]) for r in table], [-2., 2.])
        np.save(self.tmp / "likelihood_ratios_merged.npy", [-2., 2.])
        self.assertIn("LLR differs", call("score", "score_table", input_csv, "--predictions", self.tmp, ok=False))
        np.save(self.tmp / "ids_merged.npy", [ids[0], ids[0]])
        self.assertIn("Duplicate", call("score", "score_table", input_csv, "--predictions", self.tmp, ok=False))
        broken = self.tmp / "bad.csv"
        broken.write_text("id,ref_seq,ref_codon,alt_codon,codon_position\nx,ATG,ATG,ATA,-1\n")
        self.assertIn("out of range", call("score", "score_table", broken, ok=False))

    def test_guard_selects_correct_resume_or_initial_weights(self):
        guard = helper("finetune", "check_run").resolve
        checkpoint = self.tmp / "a.safetensors"
        missing = self.tmp / "missing.ckpt"
        with self.assertRaisesRegex(ValueError, "missing"):
            guard("init", self.tmp, missing, None, "v2")
        checkpoint.touch()
        self.assertEqual(guard("init", self.tmp, checkpoint, missing, "v2")["path"], str(checkpoint))
        self.assertEqual(guard("init", self.tmp, None, checkpoint, "v1.1")["path"], str(checkpoint))
        with self.assertRaisesRegex(ValueError, "26457c3"):
            guard("init", self.tmp, None, checkpoint, "26457c3")
        with self.assertRaisesRegex(ValueError, "Lightning"):
            guard("resume", self.tmp, checkpoint, None, "v2")
        last = self.tmp / "last.ckpt"
        last.touch()
        legacy = guard("resume", self.tmp, None, missing, "26457c3")
        self.assertEqual(legacy["runner_flags"], ["--pretrained_ckpt_path", str(last)])
        self.assertEqual(guard("resume", self.tmp, None, None, "v1.1")["runner_flags"], [])
        last.unlink()
        last.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            guard("init", self.tmp, checkpoint, None, "v2")
        with self.assertRaisesRegex(ValueError, "sharded"):
            guard("resume", self.tmp, checkpoint, None, "v2")
        (last / ".metadata").touch()
        self.assertEqual(guard("resume", self.tmp, checkpoint, None, "v2")["path"], str(last))

    def test_ribonn_legacy_data_and_source_folds(self):
        files = SKILLS / "codonfm-finetune/evals/files"
        out = self.tmp / "prepared.csv"
        fixtures = [p for p in (files / "ribonn_smoke.tsv", files / "synthetic_te_smoke.tsv") if p.is_file()]
        self.assertEqual(len(fixtures), 1)
        fixture = fixtures[0]
        meta = json.loads(call("finetune", "prepare_ribonn", "--input", fixture, "--output", out))
        self.assertEqual(meta["split_counts"], {"train": 8, "val": 2, "test": 2})
        with fixture.open() as handle:
            source = {r["transcript_id"]: r for r in csv.DictReader(handle, delimiter="\t")}
        with out.open() as handle:
            for row in csv.DictReader(handle):
                original = source[row["id"]]
                self.assertEqual(float(row["value"]), float(original["mean_te"]))
                start, length = int(original["utr5_size"]), int(original["cds_size"])
                self.assertEqual(row["ref_seq"], original["tx_sequence"][start:start + length].replace("U", "T"))
                fold = int(original["fold"])
                self.assertEqual(row["split"], "val" if fold == 8 else "test" if fold == 9 else "train")


if __name__ == "__main__":
    unittest.main()
