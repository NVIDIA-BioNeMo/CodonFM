# Comparison manifest

All input paths are relative to the JSON manifest. Use absolute paths if outputs live elsewhere. The helper writes JSON to stdout. The bundled `evals/files/comparison.json` is a runnable independent comparison. Set `SKILL_DIR` to the installed directory containing `SKILL.md`.

```json
{
  "dataset": {"name": "measured properties", "revision": "dataset-release-or-digest", "labels": "labels.csv"},
  "protocol": "folds",
  "metric": "r2",
  "forest": {"n_estimators": 1000, "max_depth": 5, "random_state": 42},
  "models": [
    {"checkpoint": "1B", "revision": "first-weight-commit", "runtime_revision": "code-commit", "predictions": "1b/predictions"},
    {"checkpoint": "5B", "revision": "second-weight-commit", "runtime_revision": "code-commit", "predictions": "5b/predictions"}
  ]
}
```

| Protocol | Label or membership columns | Calculation |
| --- | --- | --- |
| `folds` | `id,label,fold` | Train on all other source folds for each held-out fold. Fit a separate random forest per checkpoint and fold. Choose `r2` or `spearman`. |
| `holdout` | `id,label,split` | Fit on `train` and evaluate only `test`. Optional `val` rows stay outside the fit. Choose the same regression metric for both checkpoints. |
| `cohort` | `id,label` | Binary 0/1 labels and one score per ID. Choose `auroc` or `mannwhitney_p`. |
| `matched_subsamples` | `id,label` plus `membership_csv` with `replicate,id` | Supply the actual matched ID assignments and a nonempty `matching_criteria` description. Both classes must occur in each replicate. Reuse of a record across replicates is allowed. |

Set the optional dataset field `group_col` to the column containing a gene, family or other source group to reject leakage across folds or hold-out splits. Use exact fold labels without surrounding whitespace.

For regression each prediction directory contains `ids_merged.npy` and a finite two-dimensional `embeddings_merged.npy`. For variants it contains `ids_merged.npy` and a vector `likelihood_ratios_merged.npy`. Alternatively each variant model may specify `scores_csv` for an `id,llr` CSV. IDs in each model must match the labeled population. Positive-class scores use the saved reference-minus-alternate convention. Forest defaults for an independent comparison are 100 trees, unlimited depth, seed 42 and a single CPU worker. Report the actual settings. Baselines are comparable only with the same evaluation protocol.

The original preprint's Figure 5 reports mean ten-fold R² for translation efficiency and Spearman correlation for mRFP expression. Figure 4 reports uncorrected Mann–Whitney p-values across 50 matched ClinVar subsamples. Controls were matched by reference and alternate codons, gene position, gene-level loss-of-function intolerance and local mutation rate. Use the original matching assignments or versioned notebook outputs to attempt that protocol. The helper evaluates supplied membership and exposes each replicate. [2025 preprint](https://research.nvidia.com/labs/dbr/assets/data/manuscripts/nv-codonfm-preprint.pdf#page=10)

The December 2026 release reports AUROC for matched synonymous variants (Figure 4) and Spearman correlation on both RiboNN and mRFP embeddings (Figure 6). Use an optional `reference` string to name the intended comparison. Distinguish the release figures from metrics measured on your own data. The release also links the original 80M, 600M and 1B models. [5B release](https://developer.nvidia.com/blog/boost-protein-expression-and-predict-variant-effects-with-codonfm-5b/)

## Reuse a historical dataset

Keep the measured target, source revision, original grouping and split assignments when comparing a new checkpoint. The v2 checkout retains the original task notebooks.

| Dataset | Inputs to carry forward |
| --- | --- |
| RiboNN translation efficiency | Preserve transcript IDs, measured `mean_te` and the supplied folds for the ten-fold comparison. The 12-row fine-tuning fixture uses a separate 8/2/2 split for a functional check. [RiboNN notebook](https://github.com/NVIDIA-BioNeMo/CodonFM/blob/f8e4c9984735f128d2f8a4a1a5519aec8e1896d6/notebooks/4-EnCodon-Downstream-Task-riboNN.ipynb) |
| mRFP expression and mRNA stability | Retain the measured endpoint, original train/validation/test IDs and any regressor tuning used in the comparison. The helper accepts fixed forest settings. [mRFP notebook](https://github.com/NVIDIA-BioNeMo/CodonFM/blob/f8e4c9984735f128d2f8a4a1a5519aec8e1896d6/notebooks/5-EnCodon-Downstream-Task-mRFP-expression.ipynb), [stability notebook](https://github.com/NVIDIA-BioNeMo/CodonFM/blob/f8e4c9984735f128d2f8a4a1a5519aec8e1896d6/notebooks/6-EnCodon-Downstream-Task-mRNA-stability.ipynb) |
| ClinVar synonymous variants | Retain case/control labels, reference build and original membership for each matched comparison. [ClinVar notebook](https://github.com/NVIDIA-BioNeMo/CodonFM/blob/f8e4c9984735f128d2f8a4a1a5519aec8e1896d6/notebooks/3-Zero-Shot-Mutation-Variant-Clinvar-Synonymous.ipynb) |
| Other original variant cohorts | The mutation input notebook and linked cancer hotspot, DDD/ASD and ClinVar missense notebooks document their cohort definitions. The helper can compare supplied per-ID scores when the endpoint and scoring convention match. [Versioned notebook index](https://github.com/NVIDIA-BioNeMo/CodonFM/tree/f8e4c9984735f128d2f8a4a1a5519aec8e1896d6/notebooks) |
