---
name: codonfm-embed
description: Validate a CodonFM sequence CSV, extract ID-aligned EnCodon CLS embeddings, or choose an 80M through 5B checkpoint for a measured downstream property.
license: Apache-2.0
metadata:
  author: "NVIDIA BioNeMo <bionemofeedback@nvidia.com>"
---

# Extract EnCodon embeddings

Resolve the input file, checkout and checkpoint independently. For a checkpoint recommendation use [the benchmark reference](references/checkpoint-selection.md). For a source compatibility question inspect the supplied `src/config.py` and `src/inference/encodon.py`. For a source ZIP read individual members in place. For execution use a configured public checkout and a compatible GPU. Only use a trusted Lightning `.ckpt` or a `.safetensors` file with its sibling `config.json`.

## Validate the requested input

Set `SKILL_DIR` to this installed skill directory. Use the helper in [scripts/validate_inputs.py](scripts/validate_inputs.py) with the actual checkout or supplied ZIP. It reads CSV and Python source without importing the ML runtime.

```bash
python "$SKILL_DIR/scripts/validate_inputs.py" "$CODONFM_DATA_PATH" \
  --source "$CODONFM_SOURCE" --context-length 2048
```

For standalone validation choose `--runtime 26457c3`, `--runtime v1.1` or `--runtime v2`. Without a selector it inspects a checkout in the working directory, otherwise it defaults to v2. Exit 0 is clean, 1 reports row findings and 2 signals an unreadable input or invalid schema.

| Runtime | Rows selected for prediction |
| --- | --- |
| `26457c3` | Exact `split=test`, with columns `id,ref_seq,value,split` |
| `v1.1` and v2 including `f8e4c99` | All supplied rows, including blank splits. `split` is optional. `id`, sequence and value columns are required. |

On packaged runtimes pass custom sequence and target columns to the checker with `--ref-seq-col` and `--value-col` and to the runner with `--ref_seq_col` and `--value_col`. For a held-out extraction, supply a CSV containing just the desired rows. A checkpoint size or weight suffix never determines split selection.

Report `selected_rows`, excluded and truncated rows, malformed sequences/labels and repeated IDs using row numbers. `test_rows` counts literal test labels. At context 2048 the first 2046 codons fit between CLS and SEP. Use finite numerical values, including a placeholder such as 0.0 for genuinely unlabeled extraction. Preserve measured labels and flag duplicate IDs before a downstream join.

## Run and verify

For preparation, deliver the validated counts, complete command, expected filenames and any missing resources. For extraction, run the requested checkpoint in its compatible environment. Use an empty predictions directory for each run. From the runtime checkout:

```bash
python -m src.runner eval \
  --task_type embedding_prediction --process_item codon_sequence --dataset_name CodonBertDataset \
  --exp_name embed_extract --model_name "$CODONFM_MODEL_NAME" \
  --checkpoint_path "$CODONFM_CHECKPOINT_PATH" --data_path "$CODONFM_DATA_PATH" \
  --context_length 2048 --num_gpus 1 --num_nodes 1 --num_workers 0 --val_batch_size 2 \
  --out_dir "$CODONFM_RUN_DIR" --predictions_output_dir "$CODONFM_RUN_DIR/predictions"
```

V2 also installs `codon-fm`. Load `embeddings_merged.npy` and `ids_merged.npy` with NumPy (`allow_pickle=False`). Verify finite embeddings and one ID per vector. For one GPU, verify input row order against the selected CSV rows. Keep observed duplicate IDs visible. Across distributed ranks inspect sampler padding before joining. The output is a frozen final-layer CLS vector. Expected widths are 1024 for 80M, 2048 for 600M and both 1B variants, and 4096 for both 5B variants. Record the actual runtime revision, weight revision, selected IDs and preprocessing when exporting observations.
