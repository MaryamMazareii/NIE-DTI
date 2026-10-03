# Where the model stands

840 runs, validation protocol `inherit`. Comparing `full_tuned` against `full`.

## Protocol: full

### Cold start (measured: test entity unseen in training)

| dataset | split | balance | measured | prior | AUROC base | AUROC ours | dAUROC | p | AUPRC base | AUPRC ours | dAUPRC | p | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yamanishi | cold drug | balanced | cold | 0.078 | 0.695 +/- 0.041 | 0.713 +/- 0.036 | +0.018 tie | 0.335 | 0.361 +/- 0.031 | 0.408 +/- 0.037 | +0.046 WIN | 0.003 | 10 |

### Warm start (includes the mislabelled cold-start folders)

No paired cells yet.

### Tally

| section | metric | wins | ties | losses | cells with a positive delta |
|---|---|---|---|---|---|
| cold start | AUROC | 0 | 1 | 0 | 1/1 |
| cold start | AUPRC | 1 | 0 | 0 | 1/1 |
| warm start | AUROC | 0 | 0 | 0 | 0/0 |
| warm start | AUPRC | 0 | 0 | 0 | 0/0 |

A win is delta > 0 with paired-t p < 0.05; a loss is delta < 0 at the same threshold. Wilcoxon p is in the tables above and in tables/significance_full.csv - it cannot go below 0.05 on five replicates, so it is not the gate here.
