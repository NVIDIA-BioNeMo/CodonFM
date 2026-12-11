---
name: codonfm-benchmark
description: Compare saved EnCodon embeddings or variant scores across checkpoint revisions on identical labeled records, source folds or matched control cohorts using a CPU.
license: Apache-2.0
metadata:
  author: "NVIDIA BioNeMo <bionemofeedback@nvidia.com>"
---

# Compare saved EnCodon outputs

Use this skill when a user wants to compare at least two checkpoints on measured data. It consumes saved outputs on CPU. The [manifest reference](references/manifest.md) gives the supported file layouts, named protocols, and published metrics. Obtain the existing weights revision, runtime revision, label version, split or matched membership file, and intended endpoint. Report missing inputs for a preparation-only request.

1. Keep IDs as strings. Verify duplicate and missing IDs, the supplied source folds, shared test records, label direction and any family/group leakage relevant to the dataset. Hold-out extraction on v2 uses an explicitly selected CSV. Use the full labeled population for the stored embedding arrays, including training rows when fitting the forest.
2. Prepare the JSON manifest following the versioned dataset and models in the reference. Select the metric from the requested experiment. A positive LLR is a higher model preference for the reference; binary variant comparisons use benign=0 and the positive class=1.
3. Run the helper in an environment with NumPy, SciPy and scikit-learn. The bundled fixture demonstrates ID alignment on illustrative scores. A model run or GPU download is unnecessary.

```bash
python "$SKILL_DIR/scripts/benchmark.py" "$MANIFEST"
```

4. Report the checkpoint, checkpoint revision, runtime revision, dataset revision, evaluated sample counts, metric, per-fold or per-subsample values and spread. Summarize the resulting JSON as a table. A single held-out set has one measurement. Missing and duplicate IDs or undefined metrics require correcting the inputs before comparing models. Identify a comparison on a new cohort as an independent evaluation. A claim of replication requires the matching data, split, settings and metric.
