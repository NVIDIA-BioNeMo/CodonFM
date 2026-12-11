#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Resolve the actual initial weights or trainer checkpoint before launching CodonFM."""
import argparse
import json
from pathlib import Path


def resolve(intent, directory, pretrained, fallback, runtime):
    last = directory / "last.ckpt"
    if last.exists():
        if intent == "init":
            raise ValueError(f"{last} already exists and would resume this run; choose a fresh checkpoints directory")
        if not last.is_file() and not (runtime == "v2" and (last / ".metadata").is_file()):
            raise ValueError(f"Expected a Lightning checkpoint file or a v2 sharded checkpoint with .metadata at {last}")
        # The original task calls os.path.exists on its pretrained argument even for a local resume.
        flags = ["--pretrained_ckpt_path", str(last.resolve())] if runtime == "26457c3" else []
        return {"action": "resume", "path": str(last.resolve()), "runner_flags": flags}
    if runtime == "26457c3" and fallback and not pretrained:
        raise ValueError("Use --pretrained-ckpt-path on 26457c3")
    initial = pretrained or fallback
    if initial is None or not initial.is_file():
        raise ValueError(f"Requested checkpoint file is missing: {initial}")
    if intent == "resume" and initial.suffix.lower() != ".ckpt":
        raise ValueError("Restoring external trainer state requires a trusted Lightning .ckpt file")
    if initial.suffix.lower() not in {".ckpt", ".safetensors"}:
        raise ValueError("Expected .ckpt or .safetensors initial weights")
    flags = ["--pretrained_ckpt_path", str(initial.resolve())]
    if intent == "resume":
        flags.append("--resume_trainer_state")
    return {"action": intent, "path": str(initial.resolve()), "runner_flags": flags}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intent", choices=["init", "resume"])
    parser.add_argument("--checkpoints-dir", required=True, type=Path)
    parser.add_argument("--pretrained-ckpt-path", type=Path)
    parser.add_argument("--checkpoint-path", type=Path, help="Fallback initial weights on packaged runtimes")
    parser.add_argument("--runtime", choices=["26457c3", "v1.1", "v2"], default="v2")
    args = parser.parse_args()
    try:
        result = resolve(args.intent, args.checkpoints_dir, args.pretrained_ckpt_path,
                         args.checkpoint_path, args.runtime)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
