---
name: codonfm-score
description: Validate and score supplied coding variants with public EnCodon masked-codon inference, or audit CodonFM scoring compatibility. Use for established CodonFM or EnCodon requests.
license: Apache-2.0
metadata:
  author: "NVIDIA BioNeMo <bionemofeedback@nvidia.com>"
---

# Score variants with EnCodon

For a generic variant-scoring request, establish the intended analysis and inputs first. For a compatibility review inspect the supplied checkout or read its ZIP members in place. Check both `src/runner.py` process choices and `src/inference/task_types.py` task names, then inspect `src/config.py` and the applicable inference and dataset code. Report only inspected behavior. The public mutation workflow is masked reference/alternate codon scoring. The public releases lack the specialized `missense_prediction`, `missense_inference` and synonymous-codon aggregation workflow.

For execution use the requested public checkpoint. V2 supports `encodon_80m`, `encodon_600m`, `encodon_1b` and `encodon_5b`. Use the same architecture flag for random-mask and CDWT weights of the same size. Releases through v1.1 support the first three sizes. Use a trusted Lightning checkpoint or a safetensors file with sibling `config.json`. Use 80M for a small demonstration. Report the model revision.

## Preflight

Use the user's CSV with unique `id`, a full in-frame `ref_seq`, `ref_codon`, `alt_codon` and zero-based `codon_position`. The reference triplet must match the sequence at that position. The [helper](scripts/score_table.py) checks the rows using Python's standard library. Set `SKILL_DIR` to the installed skill directory.

```bash
python "$SKILL_DIR/scripts/score_table.py" "$CODONFM_DATA_PATH"
```

Use `--ref-seq-col` for another sequence column and pass the corresponding `--ref_seq_col` to the runner. Keep valid supplied IDs, label provenance and order. For a preparation request report each row's verdict and the command. A dry run only constructs the runtime configuration.

## Run and export

From the checkout in the configured ML environment, use fresh output and prediction directories. `--extract-seq` constructs a window from the full reference CDS and `--mask_mutation` masks the scored position.

```bash
python -m src.runner eval \
  --task_type mutation_prediction --process_item mutation_pred_mlm --dataset_name MutationDataset \
  --extract-seq --mask_mutation --exp_name variant_scoring --model_name "$CODONFM_MODEL_NAME" \
  --checkpoint_path "$CODONFM_CHECKPOINT_PATH" --data_path "$CODONFM_DATA_PATH" \
  --num_nodes 1 --num_gpus 1 --num_workers 0 --val_batch_size 2 \
  --out_dir "$CODONFM_RUN_DIR" --predictions_output_dir "$CODONFM_RUN_DIR/predictions"
```

The prediction writer produces `ids_merged.npy`, `ref_likelihoods_merged.npy`, `alt_likelihoods_merged.npy` and `likelihood_ratios_merged.npy`. After execution, validate and export one row per ID using NumPy:

```bash
python "$SKILL_DIR/scripts/score_table.py" "$CODONFM_DATA_PATH" \
  --predictions "$CODONFM_RUN_DIR/predictions"
```

The CSV is printed in input order with `id,ref_logp,alt_logp,llr`. LLR = log p(ref) − log p(alt). Positive values favor the reference in the masked context. The helper checks IDs, shapes, finite values and the saved sign convention. For research comparisons, 5B-CDWT led the matched ClinVar synonymous-variant benchmark in Figure 4. A per-variant score represents model preference. [Release benchmark](https://developer.nvidia.com/blog/boost-protein-expression-and-predict-variant-effects-with-codonfm-5b/)
