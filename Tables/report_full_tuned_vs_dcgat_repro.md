# Where the model stands

880 runs, validation protocol `inherit`. Comparing `full_tuned` against `dcgat_repro`.

## Protocol: full

### Cold start (measured: test entity unseen in training)

| dataset | split | balance | measured | prior | AUROC base | AUROC ours | dAUROC | p | AUPRC base | AUPRC ours | dAUPRC | p | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bindingdb | cold drug | balanced | cold | 0.500 | 0.876 +/- 0.030 | 0.886 +/- 0.027 | +0.011 WIN | 0.010 | 0.879 +/- 0.037 | 0.894 +/- 0.027 | +0.015 tie | 0.079 | 5 |
| bindingdb | cold drug | unbalanced | cold | 0.168 | 0.897 +/- 0.024 | 0.871 +/- 0.017 | -0.026 loss | 0.001 | 0.758 +/- 0.068 | 0.716 +/- 0.047 | -0.042 loss | 0.042 | 5 |
| bindingdb | cold target | balanced | cold | 0.500 | 0.826 +/- 0.048 | 0.828 +/- 0.049 | +0.002 tie | 0.795 | 0.792 +/- 0.038 | 0.793 +/- 0.038 | +0.001 tie | 0.906 | 5 |
| bindingdb | cold target | unbalanced | cold | 0.138 | 0.815 +/- 0.041 | 0.821 +/- 0.033 | +0.006 tie | 0.414 | 0.416 +/- 0.064 | 0.413 +/- 0.060 | -0.003 tie | 0.817 | 5 |
| drugbank | cold drug | balanced | cold | 0.500 | 0.867 +/- 0.017 | 0.877 +/- 0.035 | +0.010 tie | 0.369 | 0.872 +/- 0.015 | 0.889 +/- 0.027 | +0.017 tie | 0.116 | 5 |
| drugbank | cold drug | unbalanced | cold | 0.091 | 0.869 +/- 0.023 | 0.890 +/- 0.026 | +0.022 WIN | 0.013 | 0.607 +/- 0.030 | 0.654 +/- 0.054 | +0.047 tie | 0.071 | 5 |
| drugbank | cold target | balanced | cold | 0.500 | 0.926 +/- 0.008 | 0.931 +/- 0.006 | +0.005 tie | 0.419 | 0.930 +/- 0.011 | 0.935 +/- 0.006 | +0.006 tie | 0.358 | 5 |
| drugbank | cold target | unbalanced | cold | 0.091 | 0.945 +/- 0.004 | 0.943 +/- 0.005 | -0.003 tie | 0.311 | 0.810 +/- 0.026 | 0.797 +/- 0.024 | -0.013 tie | 0.240 | 5 |
| yamanishi | cold drug | balanced | cold | 0.092 | 0.762 +/- 0.079 | 0.790 +/- 0.090 | +0.028 WIN | 0.047 | 0.405 +/- 0.118 | 0.445 +/- 0.136 | +0.040 WIN | 0.029 | 10 |

### Warm start (includes the mislabelled cold-start folders)

No paired cells yet.

### Tally

| section | metric | wins | ties | losses | cells with a positive delta |
|---|---|---|---|---|---|
| cold start | AUROC | 3 | 5 | 1 | 7/9 |
| cold start | AUPRC | 1 | 7 | 1 | 6/9 |
| warm start | AUROC | 0 | 0 | 0 | 0/0 |
| warm start | AUPRC | 0 | 0 | 0 | 0/0 |

A win is delta > 0 with paired-t p < 0.05; a loss is delta < 0 at the same threshold. Wilcoxon p is in the tables above and in tables/significance_full.csv - it cannot go below 0.05 on five replicates, so it is not the gate here.

## Protocol: balanced

### Cold start (measured: test entity unseen in training)

| dataset | split | balance | measured | prior | AUROC base | AUROC ours | dAUROC | p | AUPRC base | AUPRC ours | dAUPRC | p | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bindingdb | cold drug | balanced | cold | 0.500 | 0.876 +/- 0.030 | 0.886 +/- 0.027 | +0.011 WIN | 0.010 | 0.879 +/- 0.037 | 0.894 +/- 0.027 | +0.015 tie | 0.079 | 5 |
| bindingdb | cold drug | unbalanced | cold | 0.500 | 0.898 +/- 0.023 | 0.872 +/- 0.017 | -0.026 loss | 0.001 | 0.913 +/- 0.021 | 0.891 +/- 0.013 | -0.022 loss | 0.004 | 5 |
| bindingdb | cold target | balanced | cold | 0.500 | 0.826 +/- 0.048 | 0.828 +/- 0.049 | +0.002 tie | 0.795 | 0.792 +/- 0.038 | 0.793 +/- 0.038 | +0.001 tie | 0.906 | 5 |
| bindingdb | cold target | unbalanced | cold | 0.500 | 0.816 +/- 0.040 | 0.822 +/- 0.032 | +0.006 tie | 0.417 | 0.796 +/- 0.043 | 0.795 +/- 0.047 | -0.001 tie | 0.911 | 5 |
| drugbank | cold drug | balanced | cold | 0.500 | 0.867 +/- 0.017 | 0.877 +/- 0.035 | +0.010 tie | 0.369 | 0.872 +/- 0.015 | 0.889 +/- 0.027 | +0.017 tie | 0.116 | 5 |
| drugbank | cold drug | unbalanced | cold | 0.500 | 0.869 +/- 0.023 | 0.891 +/- 0.025 | +0.022 WIN | 0.011 | 0.887 +/- 0.017 | 0.905 +/- 0.023 | +0.018 WIN | 0.026 | 5 |
| drugbank | cold target | balanced | cold | 0.500 | 0.926 +/- 0.008 | 0.931 +/- 0.006 | +0.005 tie | 0.419 | 0.930 +/- 0.011 | 0.935 +/- 0.006 | +0.006 tie | 0.358 | 5 |
| drugbank | cold target | unbalanced | cold | 0.500 | 0.945 +/- 0.004 | 0.943 +/- 0.005 | -0.003 tie | 0.327 | 0.955 +/- 0.005 | 0.952 +/- 0.005 | -0.003 tie | 0.288 | 5 |
| yamanishi | cold drug | balanced | cold | 0.500 | 0.762 +/- 0.078 | 0.790 +/- 0.089 | +0.029 WIN | 0.046 | 0.791 +/- 0.072 | 0.813 +/- 0.076 | +0.023 WIN | 0.042 | 10 |

### Warm start (includes the mislabelled cold-start folders)

No paired cells yet.

### Tally

| section | metric | wins | ties | losses | cells with a positive delta |
|---|---|---|---|---|---|
| cold start | AUROC | 3 | 5 | 1 | 7/9 |
| cold start | AUPRC | 2 | 6 | 1 | 6/9 |
| warm start | AUROC | 0 | 0 | 0 | 0/0 |
| warm start | AUPRC | 0 | 0 | 0 | 0/0 |

A win is delta > 0 with paired-t p < 0.05; a loss is delta < 0 at the same threshold. Wilcoxon p is in the tables above and in tables/significance_balanced.csv - it cannot go below 0.05 on five replicates, so it is not the gate here.
