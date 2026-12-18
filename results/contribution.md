# Contribution study (k=4, eps=0.05, w_bal=0.5)

Cut ratio on the held-out test graphs; lower is better. RL rows: mean ± std across seeds. Heuristics are deterministic (single value). Seeds = number of runs found.

Sequential fill places nodes in order and fills each partition to the cap before the next. It is the trivial policy an untrained agent falls back to, so a learned policy should beat it clearly before it can be said to have learned anything.

## A. Representation vs optimisation

| Method | Seeds | synthetic_100 | synthetic_200 | synthetic_300 | karate | les_miserables | davis_women | snap_email_eu_core | All groups |
|---|---|---|---|---|---|---|---|---|---|
| GNN+RL (reference, main experiment) | 5 | 0.615 ± 0.005 | 0.634 ± 0.009 | 0.596 ± 0.000 | 0.577 ± 0.032 | 0.558 ± 0.016 | 0.775 ± 0.000 | 0.578 ± 0.000 | 0.619 ± 0.005 |
| + neighbour fractions | 5 | 0.612 ± 0.009 | 0.637 ± 0.005 | 0.597 ± 0.005 | 0.603 ± 0.000 | 0.553 ± 0.032 | 0.793 ± 0.036 | 0.590 ± 0.012 | 0.626 ± 0.009 |
| + imitation warm start, then RL | 5 | 0.560 ± 0.033 | 0.604 ± 0.026 | 0.547 ± 0.022 | 0.600 ± 0.013 | 0.518 ± 0.033 | 0.735 ± 0.035 | 0.571 ± 0.007 | 0.591 ± 0.016 |
| + both, then RL | 5 | 0.563 ± 0.052 | 0.594 ± 0.039 | 0.539 ± 0.059 | 0.590 ± 0.028 | 0.516 ± 0.035 | 0.760 ± 0.031 | 0.575 ± 0.005 | 0.591 ± 0.033 |
| Imitation only (no RL) | 5 | 0.567 ± 0.034 | 0.605 ± 0.026 | 0.557 ± 0.027 | 0.600 ± 0.013 | 0.517 ± 0.033 | 0.735 ± 0.035 | 0.570 ± 0.007 | 0.593 ± 0.017 |
| Imitation only + neighbour fractions (no RL) | 5 | 0.559 ± 0.057 | 0.589 ± 0.050 | 0.541 ± 0.074 | 0.587 ± 0.031 | 0.506 ± 0.030 | 0.739 ± 0.045 | 0.575 ± 0.003 | 0.585 ± 0.037 |
| Sequential fill (BFS order, no learning) | 1 | 0.619 | 0.638 | 0.596 | 0.603 | 0.551 | 0.775 | 0.578 | 0.623 |
| Greedy (BFS order) | 1 | 0.489 | 0.564 | 0.502 | 0.615 | 0.461 | 0.742 | 0.562 | 0.562 |
| Greedy + refinement | 1 | 0.310 | 0.318 | 0.215 | 0.603 | 0.327 | 0.483 | 0.527 | 0.398 |

Imbalance (mean over groups; 0 = perfectly balanced):

| Method | Imbalance |
|---|---|
| GNN+RL (reference, main experiment) | 0.074 ± 0.000 |
| + neighbour fractions | 0.074 ± 0.000 |
| + imitation warm start, then RL | 0.074 ± 0.000 |
| + both, then RL | 0.074 ± 0.000 |
| Imitation only (no RL) | 0.074 ± 0.000 |
| Imitation only + neighbour fractions (no RL) | 0.074 ± 0.000 |
| Sequential fill (BFS order, no learning) | 0.074 |
| Greedy (BFS order) | 0.074 |
| Greedy + refinement | 0.058 |

- `gnn_bc`: imitation accuracy on training graphs 0.832 (mean over 5 seeds). In 4 of 5 seeds the validation set preferred the imitation-only policy over any RL checkpoint.
- `gnn_nbr_bc`: imitation accuracy on training graphs 0.836 (mean over 5 seeds). In 2 of 5 seeds the validation set preferred the imitation-only policy over any RL checkpoint.

## B. Node order

| Method | Seeds | synthetic_100 | synthetic_200 | synthetic_300 | karate | les_miserables | davis_women | snap_email_eu_core | All groups |
|---|---|---|---|---|---|---|---|---|---|
| GNN+RL, bfs order | 5 | 0.615 ± 0.005 | 0.634 ± 0.009 | 0.596 ± 0.000 | 0.577 ± 0.032 | 0.558 ± 0.016 | 0.775 ± 0.000 | 0.578 ± 0.000 | 0.619 ± 0.005 |
| Sequential fill, bfs order | 1 | 0.619 | 0.638 | 0.596 | 0.603 | 0.551 | 0.775 | 0.578 | 0.623 |
| Greedy, bfs order | 1 | 0.489 | 0.564 | 0.502 | 0.615 | 0.461 | 0.742 | 0.562 | 0.562 |
| GNN+RL, degree order | 5 | 0.729 ± 0.003 | 0.732 ± 0.003 | 0.733 ± 0.001 | 0.656 ± 0.005 | 0.443 ± 0.017 | 0.715 ± 0.009 | 0.495 ± 0.003 | 0.643 ± 0.002 |
| Sequential fill, degree order | 1 | 0.730 | 0.730 | 0.734 | 0.654 | 0.433 | 0.719 | 0.493 | 0.642 |
| Greedy, degree order | 1 | 0.321 | 0.370 | 0.375 | 0.538 | 0.362 | 0.573 | 0.460 | 0.428 |
| GNN+RL, random order | 5 | 0.731 ± 0.013 | 0.752 ± 0.003 | 0.748 ± 0.003 | 0.790 ± 0.019 | 0.754 ± 0.015 | 0.771 ± 0.006 | 0.751 ± 0.002 | 0.757 ± 0.008 |
| Sequential fill, random order | 1 | 0.746 | 0.756 | 0.752 | 0.821 | 0.740 | 0.775 | 0.752 | 0.763 |
| Greedy, random order | 1 | 0.488 | 0.417 | 0.327 | 0.603 | 0.260 | 0.573 | 0.553 | 0.460 |

Random order uses a new order in each training episode and a fixed order (seed 0) for test, for both GNN+RL and greedy.
