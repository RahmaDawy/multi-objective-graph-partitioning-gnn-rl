# Results (k=2, eps=0.05, reward weight w_bal=0.5 for RL)

Lower is better for both objectives. Values are mean ± std across seeds (for the deterministic greedy baselines the std is 0).

## Cut ratio (fraction of edges cut)

| Method | synthetic_100 | synthetic_200 | synthetic_300 | karate | les_miserables | davis_women | snap_email_eu_core |
|---|---|---|---|---|---|---|---|
| Random balanced | 0.501 ± 0.010 | 0.503 ± 0.003 | 0.499 ± 0.001 | 0.500 ± 0.041 | 0.520 ± 0.027 | 0.490 ± 0.030 | 0.502 ± 0.003 |
| Sequential fill (no learning) | 0.168 ± 0.000 | 0.371 ± 0.000 | 0.269 ± 0.000 | 0.231 ± 0.000 | 0.343 ± 0.000 | 0.528 ± 0.000 | 0.259 ± 0.000 |
| Greedy (BFS order) | 0.168 ± 0.000 | 0.371 ± 0.000 | 0.269 ± 0.000 | 0.231 ± 0.000 | 0.343 ± 0.000 | 0.528 ± 0.000 | 0.259 ± 0.000 |
| Greedy + refinement | 0.063 ± 0.000 | 0.060 ± 0.000 | 0.065 ± 0.000 | 0.128 ± 0.000 | 0.299 ± 0.000 | 0.326 ± 0.000 | 0.258 ± 0.000 |
| GNN, unsupervised (no RL) | 0.370 ± 0.099 | 0.457 ± 0.061 | 0.483 ± 0.021 | 0.264 ± 0.054 | 0.176 ± 0.018 | 0.429 ± 0.102 | 0.308 ± 0.063 |
| RL, MLP (no GNN) | 0.168 ± 0.000 | 0.371 ± 0.000 | 0.269 ± 0.000 | 0.231 ± 0.000 | 0.343 ± 0.000 | 0.528 ± 0.000 | 0.259 ± 0.000 |
| GNN+PPO (alternative RL algorithm) | 0.129 ± 0.048 | 0.258 ± 0.139 | 0.190 ± 0.097 | 0.231 ± 0.000 | 0.305 ± 0.046 | 0.472 ± 0.112 | 0.258 ± 0.002 |
| GNN+RL (proposed) | 0.168 ± 0.000 | 0.371 ± 0.000 | 0.269 ± 0.000 | 0.231 ± 0.000 | 0.343 ± 0.000 | 0.528 ± 0.000 | 0.258 ± 0.001 |

## Imbalance (0 = perfectly balanced)

| Method | synthetic_100 | synthetic_200 | synthetic_300 | karate | les_miserables | davis_women | snap_email_eu_core |
|---|---|---|---|---|---|---|---|
| Random balanced | 0.046 ± 0.005 | 0.031 ± 0.010 | 0.041 ± 0.009 | 0.059 ± 0.000 | 0.049 ± 0.021 | 0.062 ± 0.000 | 0.025 ± 0.021 |
| Sequential fill (no learning) | 0.060 ± 0.000 | 0.050 ± 0.000 | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.065 ± 0.000 | 0.062 ± 0.000 | 0.051 ± 0.000 |
| Greedy (BFS order) | 0.060 ± 0.000 | 0.050 ± 0.000 | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.065 ± 0.000 | 0.062 ± 0.000 | 0.051 ± 0.000 |
| Greedy + refinement | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.059 ± 0.000 | 0.065 ± 0.000 | 0.062 ± 0.000 | 0.051 ± 0.000 |
| GNN, unsupervised (no RL) | 0.046 ± 0.008 | 0.036 ± 0.008 | 0.032 ± 0.011 | 0.047 ± 0.024 | 0.065 ± 0.000 | 0.037 ± 0.031 | 0.049 ± 0.002 |
| RL, MLP (no GNN) | 0.060 ± 0.000 | 0.050 ± 0.000 | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.065 ± 0.000 | 0.062 ± 0.000 | 0.051 ± 0.000 |
| GNN+PPO (alternative RL algorithm) | 0.039 ± 0.025 | 0.040 ± 0.012 | 0.035 ± 0.023 | 0.059 ± 0.000 | 0.065 ± 0.000 | 0.062 ± 0.000 | 0.051 ± 0.000 |
| GNN+RL (proposed) | 0.060 ± 0.000 | 0.050 ± 0.000 | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.065 ± 0.000 | 0.062 ± 0.000 | 0.051 ± 0.000 |

## Reward-weight sensitivity (proposed GNN+RL)

Larger w_bal penalises imbalance more during training. Cut and imbalance are reported separately; the Pareto view is in tradeoff.png.

| w_bal | synthetic_100 | synthetic_200 | synthetic_300 | karate | les_miserables | davis_women | snap_email_eu_core |
|---|---|---|---|---|---|---|---|
| 0.5 | cut 0.168 / imb 0.060 | cut 0.371 / imb 0.050 | cut 0.269 / imb 0.053 | cut 0.231 / imb 0.059 | cut 0.343 / imb 0.065 | cut 0.528 / imb 0.062 | cut 0.258 / imb 0.051 |

## Pareto-optimal points per test group (minimise cut and imbalance)

- synthetic_100: Greedy + refinement
- synthetic_200: Greedy + refinement
- synthetic_300: Greedy + refinement
- karate: Greedy + refinement; GNN, unsupervised (no RL)
- les_miserables: Random balanced; GNN, unsupervised (no RL)
- davis_women: Greedy + refinement; GNN, unsupervised (no RL)
- snap_email_eu_core: Random balanced; GNN, unsupervised (no RL); GNN+PPO (alternative RL algorithm)

## Feasibility

Every method enforces the same load cap. Fraction of seeds with all test graphs feasible: Random balanced=1, Sequential fill (no learning)=1, Greedy (BFS order)=1, Greedy + refinement=1, GNN, unsupervised (no RL)=1, RL, MLP (no GNN)=1, GNN+PPO (alternative RL algorithm)=1, GNN+RL (proposed)=1.

## Runtime

Baselines: total seconds across all seeds, all test graphs - random=0.4, fill=0.5, greedy=0.7, greedy_refine=1.5, gnn_dmon=500.6.
RL and GNN-trained variants: training seconds per run (mean) - gnn_ppo=1568, gnn=820, mlp=554.
