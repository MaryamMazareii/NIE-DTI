# Where the model stands

880 runs, validation protocol `inherit`. Comparing `full` against `dcgat_repro`.

## Protocol: full

### Cold start (measured: test entity unseen in training)

| dataset | split | balance | measured | prior | AUROC base | AUROC ours | dAUROC | p | AUPRC base | AUPRC ours | dAUPRC | p | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bindingdb | cold drug | balanced | cold | 0.500 | 0.876 +/- 0.030 | 0.879 +/- 0.017 | +0.004 tie | 0.789 | 0.879 +/- 0.037 | 0.885 +/- 0.016 | +0.006 tie | 0.719 | 5 |
| bindingdb | cold drug | unbalanced | cold | 0.168 | 0.897 +/- 0.024 | 0.889 +/- 0.021 | -0.009 tie | 0.090 | 0.758 +/- 0.068 | 0.746 +/- 0.061 | -0.012 tie | 0.389 | 5 |
| bindingdb | cold target | balanced | cold | 0.500 | 0.826 +/- 0.048 | 0.810 +/- 0.052 | -0.016 tie | 0.444 | 0.792 +/- 0.038 | 0.778 +/- 0.039 | -0.014 tie | 0.470 | 5 |
| bindingdb | cold target | unbalanced | cold | 0.138 | 0.815 +/- 0.041 | 0.826 +/- 0.043 | +0.011 tie | 0.319 | 0.416 +/- 0.064 | 0.438 +/- 0.077 | +0.022 tie | 0.434 | 5 |
| drugbank | cold drug | balanced | cold | 0.500 | 0.867 +/- 0.017 | 0.872 +/- 0.029 | +0.006 tie | 0.517 | 0.872 +/- 0.015 | 0.881 +/- 0.024 | +0.009 tie | 0.316 | 5 |
| drugbank | cold drug | unbalanced | cold | 0.091 | 0.869 +/- 0.023 | 0.879 +/- 0.033 | +0.010 tie | 0.326 | 0.607 +/- 0.030 | 0.637 +/- 0.067 | +0.030 tie | 0.292 | 5 |
| drugbank | cold target | balanced | cold | 0.500 | 0.926 +/- 0.008 | 0.929 +/- 0.006 | +0.003 tie | 0.286 | 0.930 +/- 0.011 | 0.935 +/- 0.007 | +0.005 tie | 0.109 | 5 |
| drugbank | cold target | unbalanced | cold | 0.091 | 0.945 +/- 0.004 | 0.941 +/- 0.007 | -0.004 tie | 0.070 | 0.810 +/- 0.026 | 0.800 +/- 0.036 | -0.010 tie | 0.135 | 5 |
| yamanishi | cold drug | balanced | cold | 0.092 | 0.762 +/- 0.079 | 0.767 +/- 0.088 | +0.005 tie | 0.644 | 0.405 +/- 0.118 | 0.422 +/- 0.114 | +0.018 tie | 0.231 | 10 |

### Warm start (includes the mislabelled cold-start folders)

| dataset | split | balance | measured | prior | AUROC base | AUROC ours | dAUROC | p | AUPRC base | AUPRC ours | dAUPRC | p | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bindingdb | random | balanced | warm | 0.500 | 0.942 +/- 0.010 | 0.943 +/- 0.008 | +0.001 tie | 0.326 | 0.938 +/- 0.012 | 0.939 +/- 0.010 | +0.001 tie | 0.588 | 5 |
| bindingdb | random | unbalanced | warm | 0.172 | 0.956 +/- 0.003 | 0.954 +/- 0.005 | -0.003 tie | 0.440 | 0.875 +/- 0.008 | 0.874 +/- 0.018 | -0.001 tie | 0.912 | 5 |
| drugbank | random | balanced | warm | 0.500 | 0.943 +/- 0.005 | 0.947 +/- 0.004 | +0.003 tie | 0.207 | 0.943 +/- 0.005 | 0.951 +/- 0.006 | +0.007 WIN | 0.033 | 5 |
| drugbank | random | unbalanced | warm | 0.091 | 0.958 +/- 0.004 | 0.961 +/- 0.006 | +0.003 tie | 0.082 | 0.842 +/- 0.017 | 0.853 +/- 0.025 | +0.011 tie | 0.209 | 5 |
| yamanishi | random | balanced | warm | 0.475 | 0.961 +/- 0.008 | 0.951 +/- 0.028 | -0.010 tie | 0.304 | 0.948 +/- 0.014 | 0.943 +/- 0.028 | -0.005 tie | 0.609 | 10 |
| yamanishi | random | unbalanced | warm | 0.084 | 0.982 +/- 0.005 | 0.975 +/- 0.005 | -0.007 loss | 0.025 | 0.912 +/- 0.028 | 0.885 +/- 0.016 | -0.027 tie | 0.050 | 10 |
| yamanishi | cold target | balanced | MISLABELLED-warm | 0.080 | 0.905 +/- 0.030 | 0.910 +/- 0.024 | +0.005 tie | 0.433 | 0.700 +/- 0.097 | 0.675 +/- 0.098 | -0.024 tie | 0.355 | 10 |
| luo | random | balanced | warm | 0.555 | 0.906 +/- 0.038 | 0.911 +/- 0.024 | +0.005 tie | 0.743 | 0.921 +/- 0.026 | 0.919 +/- 0.024 | -0.001 tie | 0.922 | 10 |
| luo | random | unbalanced | warm | 0.110 | 0.960 +/- 0.015 | 0.942 +/- 0.015 | -0.019 loss | 0.001 | 0.860 +/- 0.053 | 0.794 +/- 0.035 | -0.066 loss | 0.002 | 10 |
| luo | cold drug | balanced | MISLABELLED-warm | 0.100 | 0.735 +/- 0.052 | 0.692 +/- 0.058 | -0.043 loss | 0.004 | 0.352 +/- 0.069 | 0.275 +/- 0.083 | -0.077 loss | 0.001 | 10 |
| luo | cold target | balanced | MISLABELLED-warm | 0.103 | 0.804 +/- 0.123 | 0.761 +/- 0.137 | -0.043 loss | 0.013 | 0.531 +/- 0.218 | 0.462 +/- 0.235 | -0.069 loss | 0.023 | 10 |

### Tally

| section | metric | wins | ties | losses | cells with a positive delta |
|---|---|---|---|---|---|
| cold start | AUROC | 0 | 9 | 0 | 6/9 |
| cold start | AUPRC | 0 | 9 | 0 | 6/9 |
| warm start | AUROC | 0 | 7 | 4 | 5/11 |
| warm start | AUPRC | 1 | 7 | 3 | 3/11 |

A win is delta > 0 with paired-t p < 0.05; a loss is delta < 0 at the same threshold. Wilcoxon p is in the tables above and in tables/significance_full.csv - it cannot go below 0.05 on five replicates, so it is not the gate here.

## Protocol: balanced

### Cold start (measured: test entity unseen in training)

| dataset | split | balance | measured | prior | AUROC base | AUROC ours | dAUROC | p | AUPRC base | AUPRC ours | dAUPRC | p | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bindingdb | cold drug | balanced | cold | 0.500 | 0.876 +/- 0.030 | 0.879 +/- 0.017 | +0.004 tie | 0.789 | 0.879 +/- 0.037 | 0.885 +/- 0.016 | +0.006 tie | 0.719 | 5 |
| bindingdb | cold drug | unbalanced | cold | 0.500 | 0.898 +/- 0.023 | 0.889 +/- 0.021 | -0.009 tie | 0.085 | 0.913 +/- 0.021 | 0.906 +/- 0.017 | -0.006 tie | 0.200 | 5 |
| bindingdb | cold target | balanced | cold | 0.500 | 0.826 +/- 0.048 | 0.810 +/- 0.052 | -0.016 tie | 0.444 | 0.792 +/- 0.038 | 0.778 +/- 0.039 | -0.014 tie | 0.470 | 5 |
| bindingdb | cold target | unbalanced | cold | 0.500 | 0.816 +/- 0.040 | 0.827 +/- 0.042 | +0.011 tie | 0.311 | 0.796 +/- 0.043 | 0.807 +/- 0.055 | +0.011 tie | 0.397 | 5 |
| drugbank | cold drug | balanced | cold | 0.500 | 0.867 +/- 0.017 | 0.872 +/- 0.029 | +0.006 tie | 0.517 | 0.872 +/- 0.015 | 0.881 +/- 0.024 | +0.009 tie | 0.316 | 5 |
| drugbank | cold drug | unbalanced | cold | 0.500 | 0.869 +/- 0.023 | 0.879 +/- 0.033 | +0.010 tie | 0.332 | 0.887 +/- 0.017 | 0.897 +/- 0.027 | +0.010 tie | 0.269 | 5 |
| drugbank | cold target | balanced | cold | 0.500 | 0.926 +/- 0.008 | 0.929 +/- 0.006 | +0.003 tie | 0.286 | 0.930 +/- 0.011 | 0.935 +/- 0.007 | +0.005 tie | 0.109 | 5 |
| drugbank | cold target | unbalanced | cold | 0.500 | 0.945 +/- 0.004 | 0.941 +/- 0.007 | -0.004 tie | 0.070 | 0.955 +/- 0.005 | 0.952 +/- 0.008 | -0.003 tie | 0.075 | 5 |
| yamanishi | cold drug | balanced | cold | 0.500 | 0.762 +/- 0.078 | 0.767 +/- 0.087 | +0.005 tie | 0.627 | 0.791 +/- 0.072 | 0.797 +/- 0.070 | +0.006 tie | 0.427 | 10 |

### Warm start (includes the mislabelled cold-start folders)

| dataset | split | balance | measured | prior | AUROC base | AUROC ours | dAUROC | p | AUPRC base | AUPRC ours | dAUPRC | p | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bindingdb | random | balanced | warm | 0.500 | 0.942 +/- 0.010 | 0.943 +/- 0.008 | +0.001 tie | 0.326 | 0.938 +/- 0.012 | 0.939 +/- 0.010 | +0.001 tie | 0.588 | 5 |
| bindingdb | random | unbalanced | warm | 0.500 | 0.956 +/- 0.003 | 0.953 +/- 0.005 | -0.003 tie | 0.435 | 0.960 +/- 0.003 | 0.959 +/- 0.005 | -0.001 tie | 0.721 | 5 |
| drugbank | random | balanced | warm | 0.500 | 0.943 +/- 0.005 | 0.947 +/- 0.004 | +0.003 tie | 0.207 | 0.943 +/- 0.005 | 0.951 +/- 0.006 | +0.007 WIN | 0.033 | 5 |
| drugbank | random | unbalanced | warm | 0.500 | 0.958 +/- 0.004 | 0.961 +/- 0.006 | +0.003 tie | 0.093 | 0.965 +/- 0.003 | 0.967 +/- 0.006 | +0.002 tie | 0.195 | 5 |
| yamanishi | random | balanced | warm | 0.500 | 0.961 +/- 0.007 | 0.951 +/- 0.028 | -0.010 tie | 0.305 | 0.953 +/- 0.013 | 0.948 +/- 0.026 | -0.005 tie | 0.601 | 10 |
| yamanishi | random | unbalanced | warm | 0.500 | 0.982 +/- 0.005 | 0.975 +/- 0.005 | -0.006 loss | 0.027 | 0.985 +/- 0.005 | 0.979 +/- 0.004 | -0.006 loss | 0.029 | 10 |
| yamanishi | cold target | balanced | MISLABELLED-warm | 0.500 | 0.904 +/- 0.031 | 0.910 +/- 0.025 | +0.005 tie | 0.367 | 0.923 +/- 0.025 | 0.922 +/- 0.022 | -0.001 tie | 0.846 | 10 |
| luo | random | balanced | warm | 0.500 | 0.906 +/- 0.039 | 0.911 +/- 0.025 | +0.005 tie | 0.737 | 0.905 +/- 0.032 | 0.904 +/- 0.026 | -0.001 tie | 0.937 | 10 |
| luo | random | unbalanced | warm | 0.500 | 0.961 +/- 0.016 | 0.942 +/- 0.016 | -0.019 loss | 0.001 | 0.967 +/- 0.014 | 0.950 +/- 0.013 | -0.017 loss | 0.002 | 10 |
| luo | cold drug | balanced | MISLABELLED-warm | 0.500 | 0.735 +/- 0.052 | 0.693 +/- 0.056 | -0.042 loss | 0.005 | 0.766 +/- 0.046 | 0.713 +/- 0.054 | -0.053 loss | 0.000 | 10 |
| luo | cold target | balanced | MISLABELLED-warm | 0.500 | 0.804 +/- 0.122 | 0.762 +/- 0.137 | -0.042 loss | 0.016 | 0.832 +/- 0.114 | 0.792 +/- 0.125 | -0.040 loss | 0.026 | 10 |

### Tally

| section | metric | wins | ties | losses | cells with a positive delta |
|---|---|---|---|---|---|
| cold start | AUROC | 0 | 9 | 0 | 6/9 |
| cold start | AUPRC | 0 | 9 | 0 | 6/9 |
| warm start | AUROC | 0 | 7 | 4 | 5/11 |
| warm start | AUPRC | 1 | 6 | 4 | 3/11 |

A win is delta > 0 with paired-t p < 0.05; a loss is delta < 0 at the same threshold. Wilcoxon p is in the tables above and in tables/significance_balanced.csv - it cannot go below 0.05 on five replicates, so it is not the gate here.
