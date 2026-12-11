# CodonFM skill verification

The [December 11, 2026 validation record](validation.json) identifies the tested skill commits, model revisions, runtime patch and package fingerprints. It records the actual prediction IDs, shapes, scores, training steps and held-out benchmark outputs.

## Offline checks

Use a full Git checkout with the three public runtime revisions available to regenerate or verify the frozen source archives. On Linux x86-64 with Python 3.12, the project lock supplies all test dependencies.

```bash
uv sync --locked --python 3.12
uv run --locked python scripts/stage_skill_fixtures.py --check
uv run --locked python -m pytest -q tests skills/codonfm-embed/tests
```

Point `CODONFM_SKILL_ROOT` at the directory containing the installed `codonfm-*` skills to test a packaged copy. The same contracts run against the toolkit aggregate and the plugin distribution with its authored translation-efficiency fixture.

```bash
CODONFM_SKILL_ROOT="$INSTALLED_SKILLS" python -m unittest discover -s tests/skills -q
```

## Live checks

Use a configured CodonFM checkout and one subdirectory per [checkpoint catalog key](../../skills/codonfm-setup/references/checkpoints.json) under `MODEL_CACHE`. Verify each subdirectory with the setup helper. Choose new output directories for each invocation.

```bash
python tests/skills/run_gpu_smoke.py --skills-dir "$INSTALLED_SKILLS" \
  --checkpoint-root "$MODEL_CACHE" --output "$GPU_OUTPUT" --finetune

python tests/skills/run_gpu_smoke.py --skills-dir "$INSTALLED_SKILLS" \
  --checkpoint-root "$MODEL_CACHE" --output "$COMPARISON_OUTPUT" --models \
  --compare 1b 5b --runtime-revision "$RUNTIME_REVISION"
```

The first command checks embeddings and masked scores for every checkpoint and resumes an 80M head-only fit on the retained RiboNN sample. The second uses 2,048-token frozen embeddings, eight training rows and two held-out rows. These counts support a functional check of model comparison. For the unsigned plugin's synthetic fixture, select `--models --finetune --strategy lora --finetune-input "$TSV"`.

The locked x86 test run passed 271 tests and skipped three. The updated suite on a single GB300 passed 272 tests and skipped the two distributed-sampler cases. Both cases passed separately on two local Gloo ranks. On the GB300, both 5B variants produced 4,096-wide embeddings. The 80M head-only and LoRA fits each resumed from step 1 to step 2, preserved the pretrained token embeddings and returned finite held-out predictions. The original, v1.1 and v2 runtime loaders selected three, four and four rows on the same edge-case CSV.

Before the attention tests were updated, the upstream suite on the official Blackwell patch recorded 213 passes, two skips, three failures and 37 setup errors. The updated tests check tensor layouts on each backend, use real SDPA for model-level forwards and cover the mask-length behavior of each implementation.
