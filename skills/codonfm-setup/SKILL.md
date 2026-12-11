---
name: codonfm-setup
description: Set up a public CodonFM checkout or resolve and verify an EnCodon checkpoint from 80M to 5B, including CDWT. Use for CodonFM installation, mounts, GPU checks, downloads and release compatibility.
license: Apache-2.0
metadata:
  author: "NVIDIA BioNeMo <bionemofeedback@nvidia.com>"
---

# Set up public EnCodon

Use the user's CodonFM checkout or supplied source snapshot. Report the checkout revision, checkpoint repository and weight revision independently. A Hub name ending in `-v1` identifies model weights. A checkout at `f8e4c99` is a v2 runtime. Use 80M for an unspecified small demonstration. Honor a requested size or existing local weights.

| Checkout | Environment | Checkpoints |
| --- | --- | --- |
| `26457c3` | `requirements.txt`, original NGC 24.10 launcher | 80M, 600M, 1B, 1B-CDWT |
| `v1.1` (`d93501a`) | `pyproject.toml`, NGC 26.09 | Same four |
| `v2.0` and `f8e4c99` | `pyproject.toml`, Linux/Python 3.12 `uv.lock`, NGC 26.09 | All six, including 5B and 5B-CDWT |

Inspect `src/config.py` (`MODEL_ARCHITECTURES`), `Dockerfile` and `run_dev.sh` in the selected source when it differs. Decodon, 10B and specialized missense aggregation are outside these public releases. For an installation guide, source inspection and commands suffice. For a working environment, run the checks. For a download alone, resolve and verify the files.

## Resolve or download a checkpoint

Set `SKILL_DIR` to the installed directory containing this skill. The [pinned catalog](references/checkpoints.json) lists the original EnCodon files, commits, SHA-256 hashes and widths for all six checkpoints. The separate Transformer Engine recipe uses its own weights. Both 5B variants use `--model_name encodon_5b` and have a hidden size of 4096.

```bash
python "$SKILL_DIR/scripts/checkpoint.py" 5b-cdwt
```

Use the reported repository, revision and exact file names. For example, in an environment with the Hugging Face `hf` CLI, the following downloads only the original 80M weights and configuration to a user-selected directory.

```bash
hf download nvidia/NV-CodonFM-Encodon-80M-v1 NV-CodonFM-Encodon-80M-v1.safetensors config.json \
  --revision 399ca9fe17b57941a7bebc6788033919b417413c --local-dir "$CHECKPOINT_DIR"
python "$SKILL_DIR/scripts/checkpoint.py" 80m --verify "$CHECKPOINT_DIR"
```

Keep each variant in its own directory with its sibling `config.json`. Verification streams both files and checks pinned hashes. Reuse a verified copy. Report the absolute paths and revision. A checkpoint-only request ends with verification.

## Container on v2

Use a compatible NVIDIA driver, Docker with GPU support, and writable directories owned by the host user. In the CodonFM checkout select a fresh path or inspect the existing named container first. The launcher stops and removes a running `codon-fm-dev-container`. A stopped container with the same name conflicts. Preserve an existing container until its owner agrees to replacement.

```bash
mkdir -p "$CODONFM_DATA_DIR" "$CODONFM_CHECKPOINT_DIR"
docker ps -a --filter 'name=^/codon-fm-dev-container$'
bash run_dev.sh --data-dir "$CODONFM_DATA_DIR" --checkpoints-dir "$CODONFM_CHECKPOINT_DIR"
```

Pass both absolute directories. The v2 launcher mounts the repository at `/workspace`, data at `/data` and weights at `/data/checkpoints`. It uses isolated networking and IPC, publishes port 8888 and allocates 16 GiB shared memory. The container runs as the caller's UID/GID. Check inside it:

```bash
test -w /data && test -w /data/checkpoints
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
codon-fm --help
```

On Grace Blackwell/aarch64 the pinned xFormers wheel is unavailable. Use v2's `patches/blackwell-sdpa.patch` in a dedicated checkout before building (`git apply --check patches/blackwell-sdpa.patch`, then `git apply patches/blackwell-sdpa.patch`). Record the patch in runtime provenance. The patch switches attention to PyTorch SDPA. The original launcher at `26457c3` joins host networking/IPC and mounts SSH read-only. Inspect that launcher when reproducing the legacy run. [Upstream setup and Blackwell notes](https://github.com/NVIDIA-BioNeMo/CodonFM/blob/f8e4c9984735f128d2f8a4a1a5519aec8e1896d6/README.md)

## Direct host

For stock v2 on a compatible Linux x86-64 CUDA host, the lock targets Python 3.12. From the checkout:

```bash
uv sync --locked --python 3.12
. .venv/bin/activate
export MPLCONFIGDIR="$CODONFM_CACHE_DIR/matplotlib"
mkdir -p "$MPLCONFIGDIR"
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
codon-fm --help
```

Use a writable `CODONFM_CACHE_DIR` and explicit host paths. The documented Grace Blackwell route builds the patched container. On `v1.1` install the project from `pyproject.toml` in a compatible environment. On `26457c3` use its original `python3.11 -m venv .venv`, activate it and run `python -m pip install -r requirements.txt`. Report successful checks separately from any requested model execution. A dry run only constructs configuration.
