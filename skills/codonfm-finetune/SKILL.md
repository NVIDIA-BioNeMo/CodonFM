---
name: codonfm-finetune
description: Prepare, initialize, resume and evaluate public EnCodon fine-tuning on labeled coding sequences or variants. Use for CodonFM regression or classification.
license: Apache-2.0
metadata:
  author: "NVIDIA BioNeMo <bionemofeedback@nvidia.com>"
---

# Fine-tune EnCodon on measured labels

Resolve the requested dataset, target, checkpoints and runtime. Preserve supplied labels, source versions and split assignments. For input preparation, validate the data and give the requested command. For training, verify GPU access and the initial weights, then check the actual checkpoint, step and metrics. Record each revision independently. The 80M checkpoint is a small smoke-test choice. Public v2's `encodon_5b` accepts both standard and CDWT 5B initial weights. The original 80M, 600M and 1B architectures (including CDWT-1B weights) work on older checkouts too.

## Initial weights and resume

Set `SKILL_DIR` to the installed skill directory, `CHECKPOINTS_DIR` to the run's checkpoint output, and `CODONFM_CHECKPOINT_PATH` to the intended weights. Use the [preflight](scripts/check_run.py) before a requested training run. The runner can start from scratch when a supplied weights file is missing.

```bash
python "$SKILL_DIR/scripts/check_run.py" init --checkpoints-dir "$CHECKPOINTS_DIR" \
  --pretrained-ckpt-path "$CODONFM_CHECKPOINT_PATH"
```

For fresh initialization use `--pretrained_ckpt_path` and a fresh checkpoint directory. On packaged runtimes `--checkpoint_path` supplies a fallback when the pretrained flag is omitted. Use the explicit pretrained flag on `26457c3`. For continuing a run, call `check_run.py resume --checkpoints-dir "$CHECKPOINTS_DIR"`. A local `last.ckpt` takes precedence, including v2 sharded Lightning directories. For `26457c3`, use the returned `--pretrained_ckpt_path` even for a local resume because that release checks the argument as a filesystem path. For external trainer state, give the helper the trusted full `.ckpt` and use its returned `--resume_trainer_state` flag. Safetensors carry weights. Treat full Lightning checkpoints as trusted serialized files.

## Prepare inputs

For sequence regression/classification use `CodonBertDataset` with `id,ref_seq,value,split` and actual `train` and `val` rows. V1.1 and v2 wire `--ref_seq_col` and `--value_col` through the sequence loader. Validate finite regression labels or integer class indices in the target range, IDs and split leakage. Preserve source groups. Report cropping beyond the context limit. For a supplied labeled variant CSV use the mutation recipe below.

For a demonstration, [prepare_ribonn.py](scripts/prepare_ribonn.py) accepts the public tab-separated RiboNN file, or can fetch its pinned source when a download is requested. It slices `tx_sequence` using `utr5_size` and `cds_size`, preserves `mean_te`, and maps folds 0–7/8/9 to train/val/test for a small demonstration. Its default cap is eight per split. The adjacent metadata file records provenance, selections and exclusions. [Original RiboNN embedding benchmark notebook](https://github.com/NVIDIA-BioNeMo/CodonFM/blob/f8e4c9984735f128d2f8a4a1a5519aec8e1896d6/notebooks/4-EnCodon-Downstream-Task-riboNN.ipynb)

```bash
python "$SKILL_DIR/scripts/prepare_ribonn.py" --input "$RIBONN_DATA_PATH" --output "$CODONFM_DATA_PATH"
```

## Train and evaluate

Choose LoRA, head-only (`head_only_random` or `head_only_pretrained`) or `full` to suit the task. For a small regression run from a public checkout:

```bash
python -m src.runner finetune --exp_name property_finetune \
  --model_name "$CODONFM_MODEL_NAME" --pretrained_ckpt_path "$CODONFM_CHECKPOINT_PATH" \
  --data_path "$CODONFM_DATA_PATH" --process_item codon_sequence --dataset_name CodonBertDataset \
  --finetune_strategy lora --lora_r 16 --lora_alpha 32 --lora_dropout 0.1 \
  --loss_type regression --use_downstream_head --lr 2e-5 --max_steps 10 \
  --warmup_iterations 1 --val_check_interval 1 --checkpoint_every_n_train_steps 1 \
  --train_batch_size 4 --val_batch_size 2 --num_nodes 1 --num_gpus 1 --num_workers 0 \
  --out_dir "$CODONFM_RUN_DIR" --checkpoints_dir "$CHECKPOINTS_DIR"
```

For short smoke runs, validating every training batch makes `val/loss` available to the checkpoint and early-stopping callbacks even when the run ends in the middle of an epoch. For classification pass `--loss_type classification --num_classes N`. For generic labeled variants choose `--dataset_name MutationDataset --process_item mutation_pred_mlm --label_col LABEL --extract-seq --mask_mutation` and three split ratios yielding actual train and validation rows. Validate the reference triplet against the zero-based CDS position. This loader reuses neighboring `train_idx.npy`, `val_idx.npy` and `test_idx.npy`. Use indices with known CSV provenance or a fresh data directory. The specialized Decodon and aggregated missense workflows require a different implementation.

Use CSV metrics under the run output or opt in to W&B with `--enable_wandb --project_name ... --entity ...`. An initialization check or `--dryrun` only validates the applicable preparation step. For resumed runs check Lightning's restored state and the new global step. For a held-out sequence evaluation, export the intended IDs and labeled rows to `HELDOUT_CSV` first. Packaged prediction reads every row supplied. The legacy checkout requires those rows marked `test`.

```bash
python -m src.runner eval --exp_name property_holdout \
  --model_name "$CODONFM_MODEL_NAME" --checkpoint_path "$CHECKPOINTS_DIR/last.ckpt" \
  --task_type downstream_prediction --dataset_name CodonBertDataset --process_item codon_sequence \
  --data_path "$HELDOUT_CSV" --num_nodes 1 --num_gpus 1 --num_workers 0 \
  --out_dir "$CODONFM_RUN_DIR/holdout" --predictions_output_dir "$CODONFM_RUN_DIR/holdout/predictions"
```

Supply a trusted full checkpoint with a compatible trained head for this inference example. Verify the finite `predictions_merged.npy` against `ids_merged.npy` and the held-out labels. Keep each prediction directory fresh.
