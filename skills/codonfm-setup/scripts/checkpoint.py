#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Resolve a public checkpoint and optionally verify previously downloaded files."""
import argparse
import hashlib
import json
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "references" / "checkpoints.json"


def verify(directory, model):
    weight = directory / model["filename"]
    if weight.stat().st_size != model["size_bytes"]:
        raise ValueError(f"Weight size differs for {weight}")
    for filename, checksum in [(model["filename"], model["sha256"]),
                               (model["config_filename"], model["config_sha256"])]:
        path = directory / filename
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != checksum:
            raise ValueError(f"SHA-256 differs for {path}")


def main():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", choices=sorted(catalog))
    parser.add_argument("--verify", type=Path, metavar="DIRECTORY")
    args = parser.parse_args()
    model = catalog[args.checkpoint]
    if args.verify:
        try:
            verify(args.verify, model)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
    print(json.dumps({**model, "verified_directory": str(args.verify.resolve()) if args.verify else None}, indent=2))


if __name__ == "__main__":
    main()
