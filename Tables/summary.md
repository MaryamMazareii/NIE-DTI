# Results summary

AUPRC, mean +/- std over seeds. Prior stated per row because
AUPRC is not comparable across different class balances.

`setting` is the split as **measured**, not as its directory is
named: three of the shipped cold-start fold sets hold out no
unseen entity (`python diag_splits.py`). Rows marked
MISLABELLED-warm are warm-start results and must never be
reported as cold start.

## Protocol: full

| dataset | split | setting | unseen | balance | prior | DCGAT (repro) | ours | delta |
|---|---|---|---|---|---|---|---|---|
| bindingdb | random | warm | 48% | balanced | 0.500 | 0.938 +/- 0.012 | 0.939 +/- 0.010 | +0.001 |
| bindingdb | random | warm | 33% | unbalanced | 0.172 | 0.875 +/- 0.008 | 0.874 +/- 0.018 | -0.001 |
| bindingdb | cold_drug | cold | 100% | balanced | 0.500 | 0.879 +/- 0.037 | 0.885 +/- 0.016 | +0.006 |
| bindingdb | cold_drug | cold | 100% | unbalanced | 0.168 | 0.758 +/- 0.068 | 0.746 +/- 0.061 | -0.012 |
| bindingdb | cold_target | cold | 100% | balanced | 0.500 | 0.792 +/- 0.038 | 0.778 +/- 0.039 | -0.014 |
| bindingdb | cold_target | cold | 100% | unbalanced | 0.138 | 0.416 +/- 0.064 | 0.438 +/- 0.077 | +0.022 |
| drugbank | random | warm | 1% | balanced | 0.500 | 0.943 +/- 0.005 | 0.951 +/- 0.006 | +0.007 |
| drugbank | random | warm | 0% | unbalanced | 0.091 | 0.842 +/- 0.017 | 0.853 +/- 0.025 | +0.011 |
| drugbank | cold_drug | cold | 100% | balanced | 0.500 | 0.872 +/- 0.015 | 0.881 +/- 0.024 | +0.009 |
| drugbank | cold_drug | cold | 100% | unbalanced | 0.091 | 0.607 +/- 0.030 | 0.637 +/- 0.067 | +0.030 |
| drugbank | cold_target | cold | 100% | balanced | 0.500 | 0.930 +/- 0.011 | 0.935 +/- 0.007 | +0.005 |
| drugbank | cold_target | cold | 100% | unbalanced | 0.091 | 0.810 +/- 0.026 | 0.800 +/- 0.036 | -0.010 |
| yamanishi | random | warm | 0% | balanced | 0.475 | 0.948 +/- 0.014 | 0.943 +/- 0.028 | -0.005 |
| yamanishi | random | warm | 0% | unbalanced | 0.084 | 0.912 +/- 0.028 | 0.885 +/- 0.016 | -0.027 |
| yamanishi | cold_drug | cold | 100% | balanced | 0.092 | 0.405 +/- 0.118 | 0.422 +/- 0.114 | +0.018 |
| yamanishi | cold_target | MISLABELLED-warm | 0% | balanced | 0.080 | 0.700 +/- 0.097 | 0.675 +/- 0.098 | -0.024 |
| luo | random | warm | 1% | balanced | 0.555 | 0.921 +/- 0.026 | 0.919 +/- 0.024 | -0.001 |
| luo | random | warm | 0% | unbalanced | 0.110 | 0.860 +/- 0.053 | 0.794 +/- 0.035 | -0.066 |
| luo | cold_drug | MISLABELLED-warm | 0% | balanced | 0.100 | 0.352 +/- 0.069 | 0.275 +/- 0.083 | -0.077 |
| luo | cold_target | MISLABELLED-warm | 0% | balanced | 0.103 | 0.531 +/- 0.218 | 0.462 +/- 0.235 | -0.069 |

> **Warning.** Rows marked `MISLABELLED-warm` come from directories named for cold start whose test entities all appear in training. They are warm-start results. Reproducing DCGAT's published figures on them is evidence for the split finding, not a cold-start comparison.

## Protocol: balanced

| dataset | split | setting | unseen | balance | prior | DCGAT (repro) | ours | delta |
|---|---|---|---|---|---|---|---|---|
| bindingdb | random | warm | 48% | balanced | 0.500 | 0.938 +/- 0.012 | 0.939 +/- 0.010 | +0.001 |
| bindingdb | random | warm | 33% | unbalanced | 0.500 | 0.960 +/- 0.003 | 0.959 +/- 0.005 | -0.001 |
| bindingdb | cold_drug | cold | 100% | balanced | 0.500 | 0.879 +/- 0.037 | 0.885 +/- 0.016 | +0.006 |
| bindingdb | cold_drug | cold | 100% | unbalanced | 0.500 | 0.913 +/- 0.021 | 0.906 +/- 0.017 | -0.006 |
| bindingdb | cold_target | cold | 100% | balanced | 0.500 | 0.792 +/- 0.038 | 0.778 +/- 0.039 | -0.014 |
| bindingdb | cold_target | cold | 100% | unbalanced | 0.500 | 0.796 +/- 0.043 | 0.807 +/- 0.055 | +0.011 |
| drugbank | random | warm | 1% | balanced | 0.500 | 0.943 +/- 0.005 | 0.951 +/- 0.006 | +0.007 |
| drugbank | random | warm | 0% | unbalanced | 0.500 | 0.965 +/- 0.003 | 0.967 +/- 0.006 | +0.002 |
| drugbank | cold_drug | cold | 100% | balanced | 0.500 | 0.872 +/- 0.015 | 0.881 +/- 0.024 | +0.009 |
| drugbank | cold_drug | cold | 100% | unbalanced | 0.500 | 0.887 +/- 0.017 | 0.897 +/- 0.027 | +0.010 |
| drugbank | cold_target | cold | 100% | balanced | 0.500 | 0.930 +/- 0.011 | 0.935 +/- 0.007 | +0.005 |
| drugbank | cold_target | cold | 100% | unbalanced | 0.500 | 0.955 +/- 0.005 | 0.952 +/- 0.008 | -0.003 |
| yamanishi | random | warm | 0% | balanced | 0.500 | 0.953 +/- 0.013 | 0.948 +/- 0.026 | -0.005 |
| yamanishi | random | warm | 0% | unbalanced | 0.500 | 0.985 +/- 0.005 | 0.979 +/- 0.004 | -0.006 |
| yamanishi | cold_drug | cold | 100% | balanced | 0.500 | 0.791 +/- 0.072 | 0.797 +/- 0.070 | +0.006 |
| yamanishi | cold_target | MISLABELLED-warm | 0% | balanced | 0.500 | 0.923 +/- 0.025 | 0.922 +/- 0.022 | -0.001 |
| luo | random | warm | 1% | balanced | 0.500 | 0.905 +/- 0.032 | 0.904 +/- 0.026 | -0.001 |
| luo | random | warm | 0% | unbalanced | 0.500 | 0.967 +/- 0.014 | 0.950 +/- 0.013 | -0.017 |
| luo | cold_drug | MISLABELLED-warm | 0% | balanced | 0.500 | 0.766 +/- 0.046 | 0.713 +/- 0.054 | -0.053 |
| luo | cold_target | MISLABELLED-warm | 0% | balanced | 0.500 | 0.832 +/- 0.114 | 0.792 +/- 0.125 | -0.040 |

> **Warning.** Rows marked `MISLABELLED-warm` come from directories named for cold start whose test entities all appear in training. They are warm-start results. Reproducing DCGAT's published figures on them is evidence for the split finding, not a cold-start comparison.
