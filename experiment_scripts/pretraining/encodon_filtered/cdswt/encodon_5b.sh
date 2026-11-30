#!/bin/bash
set -ex

: "${WANDB_PROJECT:?Set WANDB_PROJECT to your WandB project name}"
: "${WANDB_ENTITY:?Set WANDB_ENTITY to your WandB entity name}"

# - hyperparameters
learning_rate=1e-5
num_nodes=64
num_gpus=8
train_batch_size=2
val_batch_size=2
gradient_accumulation_steps=1
effective_batch_size=$((train_batch_size * num_gpus * num_nodes * gradient_accumulation_steps))
num_workers=12

exp_name="encodon_5b_cdswt_${learning_rate}_${effective_batch_size}_nopathogen"

# - run
python -m src.runner pretrain \
    --exp_name "$exp_name" \
    --model_name encodon_5b \
    --data_path /data/ncbi/processed_unfiltered/ \
    --process_item mlm_memmap \
    --dataset_name CodonMemmapDataset \
    --lr $learning_rate \
    --num_gpus $num_gpus \
    --num_nodes $num_nodes \
    --train_batch_size $train_batch_size \
    --val_batch_size $val_batch_size \
    --num_workers $num_workers \
    --gradient_accumulation_steps $gradient_accumulation_steps \
    --bf16 \
    --codon_weights_file /data/ncbi/codon_counts_nopathogen.json \
    --enable_fsdp \
    --sharded_state_dict \
    --split_name_prefix nopathogen \
    --taxid_exclusion_file /data/ncbi/taxids_to_remove.json \
    --checkpoints_dir /results/checkpoints/${exp_name} \
    --enable_wandb \
    --project_name "$WANDB_PROJECT" \
    --entity "$WANDB_ENTITY"
