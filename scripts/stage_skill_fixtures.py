#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage deterministic source-only skill fixtures from public Git commits."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
BASELINE = "26457c38a20a34c1eeb4b36b01c6aa879598a2bb"
V11 = "d93501a0171accfc3508917df4cc69b7bf9e80a0"
V2 = "f8e4c9984735f128d2f8a4a1a5519aec8e1896d6"


def build(revision):
    files = ["README.md", "LICENSE", "Dockerfile", "run_dev.sh"]
    files += ["requirements.txt"] if revision == BASELINE else ["pyproject.toml"]
    if revision == V2:
        files += ["uv.lock", "patches/blackwell-sdpa.patch"]
    data = subprocess.check_output(["git", "archive", revision, "--", "src", *files], cwd=ROOT)
    with tarfile.open(fileobj=BytesIO(data), mode="r:") as archive:
        contents = {m.name: archive.extractfile(m).read() for m in archive.getmembers()
                    if m.isfile() and (m.name.endswith(".py") or m.name in files)}
    manifest = {"repository": "https://github.com/NVIDIA-BioNeMo/CodonFM", "revision": revision,
                "sha256": {name: sha256(value).hexdigest() for name, value in sorted(contents.items())}}
    contents["source-manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    result = BytesIO()
    with ZipFile(result, "w") as zf:
        for name, value in sorted(contents.items()):
            info = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, value)
    return result.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare against committed fixtures without writing")
    args = parser.parse_args()
    current = build(V2)
    bundles = {SKILLS / f"codonfm-{name}/evals/files/codonfm_source.zip": current
               for name in ("setup", "embed", "score", "finetune")}
    embed = SKILLS / "codonfm-embed/evals/files"
    bundles[embed / "codonfm_source_26457c3.zip"] = build(BASELINE)
    bundles[embed / "codonfm_source_v1.1.zip"] = build(V11)
    for path, data in bundles.items():
        if args.check:
            if not path.exists() or path.read_bytes() != data:
                parser.exit(1, f"Stale fixture: {path.relative_to(ROOT)}\n")
        else:
            path.write_bytes(data)
    print(f"{len(bundles)} source fixtures {'verified' if args.check else 'staged'}")


if __name__ == "__main__":
    main()
