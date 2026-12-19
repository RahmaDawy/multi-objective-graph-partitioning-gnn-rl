# Agreement with the hidden groups (synthetic test graphs, k=2, eps=0.05)

Adjusted Rand Index (ARI): 1 = identical to the planted groups, 0 = chance level. Higher is better. RL rows: mean ± std across seeds (saved best checkpoints). Real graphs are not included: they have no known 4-way answer.


## Baselines

| Method | synthetic_100 | synthetic_200 | synthetic_300 | All synthetic |
|---|---|---|---|---|
| Random balanced | -0.001 ± 0.001 | -0.000 ± 0.003 | 0.000 ± 0.003 | -0.000 ± 0.001 |
| Sequential fill (no learning) | 0.713 | 0.257 | 0.517 | 0.496 |
| Greedy (BFS order) | 0.713 | 0.257 | 0.517 | 0.496 |
| Greedy + refinement | 1.000 | 1.000 | 1.000 | 1.000 |
| GNN, unsupervised (no RL) | 0.244 ± 0.266 | 0.081 ± 0.147 | 0.024 ± 0.040 | 0.116 ± 0.145 |

## Main

| Method | synthetic_100 | synthetic_200 | synthetic_300 | All synthetic |
|---|---|---|---|---|
| GNN+RL (proposed) | 0.713 ± 0.000 | 0.257 ± 0.000 | 0.517 ± 0.000 | 0.496 ± 0.000 |
| GNN+PPO (alternative RL algorithm) | 0.821 ± 0.133 | 0.530 ± 0.335 | 0.705 ± 0.230 | 0.686 ± 0.233 |
| RL, MLP (no GNN) | 0.713 ± 0.000 | 0.257 ± 0.000 | 0.517 ± 0.000 | 0.496 ± 0.000 |
