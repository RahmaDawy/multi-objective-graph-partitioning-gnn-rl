# Agreement with the hidden groups (synthetic test graphs, k=4, eps=0.05)

Adjusted Rand Index (ARI): 1 = identical to the planted groups, 0 = chance level. Higher is better. RL rows: mean ± std across seeds (saved best checkpoints). Real graphs are not included: they have no known 4-way answer.


## Baselines

| Method | synthetic_100 | synthetic_200 | synthetic_300 | All synthetic |
|---|---|---|---|---|
| Random balanced | 0.010 ± 0.005 | -0.002 ± 0.003 | -0.001 ± 0.001 | 0.002 ± 0.002 |
| Sequential fill (no learning) | 0.147 | 0.166 | 0.246 | 0.186 |
| Greedy (BFS order) | 0.266 | 0.225 | 0.372 | 0.288 |
| Greedy + refinement | 0.652 | 0.687 | 0.897 | 0.746 |
| GNN, unsupervised (no RL) | 0.305 ± 0.130 | 0.180 ± 0.158 | 0.048 ± 0.018 | 0.178 ± 0.029 |

## Main

| Method | synthetic_100 | synthetic_200 | synthetic_300 | All synthetic |
|---|---|---|---|---|
| GNN+RL (proposed) | 0.152 ± 0.008 | 0.172 ± 0.013 | 0.246 ± 0.001 | 0.190 ± 0.007 |
| GAT+RL (alternative encoder) | 0.147 ± 0.000 | 0.166 ± 0.000 | 0.246 ± 0.000 | 0.186 ± 0.000 |
| GNN+PPO (alternative RL algorithm) | 0.147 ± 0.002 | 0.165 ± 0.004 | 0.245 ± 0.006 | 0.186 ± 0.003 |
| RL, MLP (no GNN) | 0.145 ± 0.005 | 0.161 ± 0.009 | 0.242 ± 0.007 | 0.183 ± 0.007 |
| GNN+RL, no context (ablation) | 0.150 ± 0.009 | 0.166 ± 0.002 | 0.246 ± 0.000 | 0.187 ± 0.004 |

## Contribution

| Method | synthetic_100 | synthetic_200 | synthetic_300 | All synthetic |
|---|---|---|---|---|
| + neighbour fractions | 0.159 ± 0.015 | 0.172 ± 0.010 | 0.247 ± 0.008 | 0.193 ± 0.009 |
| + imitation warm start, then RL | 0.219 ± 0.048 | 0.212 ± 0.034 | 0.322 ± 0.030 | 0.251 ± 0.035 |
| + both, then RL | 0.223 ± 0.073 | 0.232 ± 0.057 | 0.340 ± 0.098 | 0.265 ± 0.073 |
| GNN+RL, degree order | -0.000 ± 0.000 | 0.008 ± 0.002 | 0.008 ± 0.001 | 0.005 ± 0.001 |
| GNN+RL, random order | 0.042 ± 0.014 | -0.002 ± 0.000 | 0.000 ± 0.002 | 0.013 ± 0.005 |
