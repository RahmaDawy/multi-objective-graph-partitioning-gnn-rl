# Imbalance tolerance sweep (k=4, w_bal=0.5)

Test graphs are the same as in the main experiment. Lower is better for both columns.

| eps | Method | Cut ratio | Imbalance | Seeds | All feasible |
|---|---|---|---|---|---|
| 0.00 | GNN+RL (proposed) | 0.628 ± 0.006 | 0.005 ± 0.000 | 5 | True |
| 0.00 | Greedy + refinement | 0.532 ± 0.000 | 0.005 ± 0.000 | 5 | True |
| 0.00 | Random balanced | 0.752 ± 0.004 | 0.005 ± 0.000 | 5 | True |
| 0.05 | GNN+RL (proposed) | 0.617 ± 0.005 | 0.068 ± 0.000 | 5 | True |
| 0.05 | Greedy + refinement | 0.324 ± 0.000 | 0.039 ± 0.000 | 5 | True |
| 0.05 | Random balanced | 0.750 ± 0.007 | 0.066 ± 0.002 | 5 | True |
| 0.10 | GNN+RL (proposed) | 0.598 ± 0.014 | 0.120 ± 0.000 | 5 | True |
| 0.10 | Greedy + refinement | 0.303 ± 0.000 | 0.067 ± 0.000 | 5 | True |
| 0.10 | Random balanced | 0.751 ± 0.005 | 0.108 ± 0.006 | 5 | True |
| 0.20 | GNN+RL (proposed) | 0.581 ± 0.002 | 0.210 ± 0.000 | 5 | True |
| 0.20 | Greedy + refinement | 0.354 ± 0.000 | 0.157 ± 0.000 | 5 | True |
| 0.20 | Random balanced | 0.749 ± 0.004 | 0.156 ± 0.013 | 5 | True |
