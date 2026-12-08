# Results

Macro-F1, mean of 5 seeds ± standard deviation across seeds. Dummy floor 0.218.

## randomforest

| arm | random | protein clustered | scaffold clustered | reaction T=0.4 | reaction T=0.6 |
|---|---|---|---|---|---|
| A protein | 0.590 ±0.022 | 0.397 ±0.026 | 0.542 ±0.030 | 0.471 ±0.044 | 0.536 ±0.044 |
| B reaction | 0.975 ±0.004 | 0.963 ±0.011 | 0.968 ±0.011 | 0.967 ±0.011 | 0.955 ±0.012 |
| C both | 0.969 ±0.007 | 0.950 ±0.010 | 0.966 ±0.011 | 0.959 ±0.023 | 0.946 ±0.015 |
| B' no cofactors | 0.911 ±0.006 | 0.874 ±0.015 | 0.873 ±0.030 | 0.827 ±0.024 | 0.832 ±0.033 |

## logreg

| arm | random | protein clustered | scaffold clustered | reaction T=0.4 | reaction T=0.6 |
|---|---|---|---|---|---|
| A protein | 0.521 ±0.025 | 0.407 ±0.017 | 0.503 ±0.010 | 0.447 ±0.026 | 0.470 ±0.019 |
| B reaction | 0.953 ±0.010 | 0.923 ±0.007 | 0.931 ±0.009 | 0.914 ±0.010 | 0.921 ±0.019 |
| C both | 0.953 ±0.004 | 0.916 ±0.014 | 0.936 ±0.007 | 0.910 ±0.009 | 0.913 ±0.010 |
| B' no cofactors | 0.810 ±0.018 | 0.739 ±0.025 | 0.707 ±0.018 | 0.654 ±0.025 | 0.672 ±0.030 |

## BLAST top-hit baseline

Nearest-neighbour: each test protein takes the class of its best BLAST hit against a database built from training rows only. Queries with no hit fall back to the most frequent training class.

| scheme | macro-F1 | no-hit rate | median identity of top hit |
|---|---|---|---|
| random | 0.852 ±0.009 | 14.6% | 43% |
| protein clustered | 0.750 ±0.018 | 25.3% | 29% |
| scaffold clustered | 0.818 ±0.017 | 20.1% | 38% |
| reaction T=0.4 | 0.716 ±0.060 | 26.8% | 35% |
| reaction T=0.6 | 0.784 ±0.024 | 21.7% | 37% |

## Degradation from the random split

Change in macro-F1 relative to the random split (randomforest). Negative means the harder split hurt.

| arm | protein clustered | scaffold clustered | reaction T=0.4 | reaction T=0.6 |
|---|---|---|---|---|
| A protein | -0.193 | -0.048 | -0.119 | -0.054 |
| B reaction | -0.012 | -0.007 | -0.009 | -0.021 |
| C both | -0.020 | -0.004 | -0.011 | -0.024 |
| B' no cofactors | -0.037 | -0.039 | -0.084 | -0.079 |

## Per-class metrics

randomforest, mean of 5 seeds.

### arm A protein

| scheme | class | precision | recall | F1 | support |
|---|---|---|---|---|---|
| random | EC 1 | 0.666 | 0.822 | 0.736 | 327 |
| random | EC 2 | 0.644 | 0.631 | 0.637 | 248 |
| random | EC 3 | 0.749 | 0.271 | 0.397 | 113 |
| protein clustered | EC 1 | 0.566 | 0.666 | 0.611 | 316 |
| protein clustered | EC 2 | 0.461 | 0.522 | 0.489 | 228 |
| protein clustered | EC 3 | 0.281 | 0.054 | 0.090 | 104 |
| scaffold clustered | EC 1 | 0.671 | 0.761 | 0.713 | 275 |
| scaffold clustered | EC 2 | 0.534 | 0.615 | 0.570 | 174 |
| scaffold clustered | EC 3 | 0.707 | 0.229 | 0.343 | 93 |
| reaction T=0.4 | EC 1 | 0.592 | 0.759 | 0.654 | 321 |
| reaction T=0.4 | EC 2 | 0.505 | 0.531 | 0.501 | 248 |
| reaction T=0.4 | EC 3 | 0.643 | 0.167 | 0.259 | 133 |
| reaction T=0.6 | EC 1 | 0.660 | 0.793 | 0.718 | 319 |
| reaction T=0.6 | EC 2 | 0.575 | 0.602 | 0.584 | 221 |
| reaction T=0.6 | EC 3 | 0.683 | 0.203 | 0.306 | 107 |

### arm B reaction

| scheme | class | precision | recall | F1 | support |
|---|---|---|---|---|---|
| random | EC 1 | 0.987 | 0.980 | 0.983 | 327 |
| random | EC 2 | 0.968 | 0.980 | 0.974 | 248 |
| random | EC 3 | 0.972 | 0.966 | 0.969 | 113 |
| protein clustered | EC 1 | 0.982 | 0.970 | 0.976 | 316 |
| protein clustered | EC 2 | 0.961 | 0.958 | 0.960 | 228 |
| protein clustered | EC 3 | 0.935 | 0.976 | 0.955 | 104 |
| scaffold clustered | EC 1 | 0.985 | 0.968 | 0.977 | 275 |
| scaffold clustered | EC 2 | 0.962 | 0.961 | 0.961 | 174 |
| scaffold clustered | EC 3 | 0.943 | 0.992 | 0.967 | 93 |
| reaction T=0.4 | EC 1 | 0.978 | 0.971 | 0.974 | 321 |
| reaction T=0.4 | EC 2 | 0.959 | 0.970 | 0.964 | 248 |
| reaction T=0.4 | EC 3 | 0.970 | 0.954 | 0.961 | 133 |
| reaction T=0.6 | EC 1 | 0.979 | 0.974 | 0.976 | 319 |
| reaction T=0.6 | EC 2 | 0.945 | 0.950 | 0.947 | 221 |
| reaction T=0.6 | EC 3 | 0.935 | 0.946 | 0.940 | 107 |

### arm C both

| scheme | class | precision | recall | F1 | support |
|---|---|---|---|---|---|
| random | EC 1 | 0.983 | 0.977 | 0.980 | 327 |
| random | EC 2 | 0.959 | 0.973 | 0.966 | 248 |
| random | EC 3 | 0.971 | 0.954 | 0.962 | 113 |
| protein clustered | EC 1 | 0.979 | 0.957 | 0.968 | 316 |
| protein clustered | EC 2 | 0.932 | 0.958 | 0.945 | 228 |
| protein clustered | EC 3 | 0.935 | 0.941 | 0.938 | 104 |
| scaffold clustered | EC 1 | 0.986 | 0.967 | 0.976 | 275 |
| scaffold clustered | EC 2 | 0.956 | 0.966 | 0.961 | 174 |
| scaffold clustered | EC 3 | 0.944 | 0.977 | 0.960 | 93 |
| reaction T=0.4 | EC 1 | 0.979 | 0.968 | 0.973 | 321 |
| reaction T=0.4 | EC 2 | 0.948 | 0.972 | 0.959 | 248 |
| reaction T=0.4 | EC 3 | 0.961 | 0.931 | 0.944 | 133 |
| reaction T=0.6 | EC 1 | 0.981 | 0.968 | 0.974 | 319 |
| reaction T=0.6 | EC 2 | 0.927 | 0.951 | 0.939 | 221 |
| reaction T=0.6 | EC 3 | 0.932 | 0.918 | 0.924 | 107 |

### arm B' no cofactors

| scheme | class | precision | recall | F1 | support |
|---|---|---|---|---|---|
| random | EC 1 | 0.927 | 0.957 | 0.942 | 327 |
| random | EC 2 | 0.939 | 0.919 | 0.929 | 248 |
| random | EC 3 | 0.886 | 0.842 | 0.863 | 113 |
| protein clustered | EC 1 | 0.909 | 0.932 | 0.921 | 316 |
| protein clustered | EC 2 | 0.907 | 0.879 | 0.893 | 228 |
| protein clustered | EC 3 | 0.818 | 0.803 | 0.809 | 104 |
| scaffold clustered | EC 1 | 0.911 | 0.936 | 0.923 | 275 |
| scaffold clustered | EC 2 | 0.912 | 0.871 | 0.890 | 174 |
| scaffold clustered | EC 3 | 0.810 | 0.814 | 0.805 | 93 |
| reaction T=0.4 | EC 1 | 0.895 | 0.879 | 0.886 | 321 |
| reaction T=0.4 | EC 2 | 0.830 | 0.850 | 0.837 | 248 |
| reaction T=0.4 | EC 3 | 0.779 | 0.747 | 0.757 | 133 |
| reaction T=0.6 | EC 1 | 0.910 | 0.912 | 0.910 | 319 |
| reaction T=0.6 | EC 2 | 0.817 | 0.876 | 0.845 | 221 |
| reaction T=0.6 | EC 3 | 0.818 | 0.682 | 0.740 | 107 |

