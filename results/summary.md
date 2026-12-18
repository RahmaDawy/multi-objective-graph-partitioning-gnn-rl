# Results (k=4, eps=0.05, reward weight w_bal=0.5 for RL)

Lower is better for both objectives. Values are mean ± std across seeds (for the deterministic greedy baselines the std is 0).

## Cut ratio (fraction of edges cut)

| Method | synthetic_100 | synthetic_200 | synthetic_300 | karate | les_miserables | davis_women | snap_email_eu_core |
|---|---|---|---|---|---|---|---|
| Random balanced | 0.742 ± 0.009 | 0.751 ± 0.003 | 0.753 ± 0.002 | 0.774 ± 0.068 | 0.743 ± 0.041 | 0.748 ± 0.044 | 0.750 ± 0.003 |
| Greedy (BFS order) | 0.489 ± 0.000 | 0.564 ± 0.000 | 0.502 ± 0.000 | 0.615 ± 0.000 | 0.461 ± 0.000 | 0.742 ± 0.000 | 0.562 ± 0.000 |
| Greedy + refinement | 0.310 ± 0.000 | 0.318 ± 0.000 | 0.215 ± 0.000 | 0.603 ± 0.000 | 0.327 ± 0.000 | 0.483 ± 0.000 | 0.527 ± 0.000 |
| GNN, unsupervised (no RL) | 0.518 ± 0.076 | 0.621 ± 0.089 | 0.701 ± 0.012 | 0.551 ± 0.093 | 0.352 ± 0.002 | 0.694 ± 0.094 | 0.518 ± 0.076 |
| RL, MLP (no GNN) | 0.617 ± 0.002 | 0.640 ± 0.004 | 0.598 ± 0.004 | 0.628 ± 0.040 | 0.550 ± 0.034 | 0.780 ± 0.022 | 0.583 ± 0.006 |
| GNN+RL, no context (ablation) | 0.614 ± 0.009 | 0.637 ± 0.002 | 0.596 ± 0.000 | 0.600 ± 0.040 | 0.550 ± 0.016 | 0.780 ± 0.009 | 0.578 ± 0.011 |
| GAT+RL (alternative encoder) | 0.619 ± 0.000 | 0.638 ± 0.000 | 0.596 ± 0.000 | 0.603 ± 0.000 | 0.551 ± 0.000 | 0.775 ± 0.000 | 0.578 ± 0.000 |
| GNN+PPO (alternative RL algorithm) | 0.616 ± 0.004 | 0.640 ± 0.003 | 0.597 ± 0.004 | 0.605 ± 0.005 | 0.556 ± 0.009 | 0.778 ± 0.004 | 0.577 ± 0.000 |
| GNN+RL (proposed) | 0.615 ± 0.005 | 0.634 ± 0.009 | 0.596 ± 0.000 | 0.577 ± 0.032 | 0.558 ± 0.016 | 0.775 ± 0.000 | 0.578 ± 0.000 |

## Imbalance (0 = perfectly balanced)

| Method | synthetic_100 | synthetic_200 | synthetic_300 | karate | les_miserables | davis_women | snap_email_eu_core |
|---|---|---|---|---|---|---|---|
| Random balanced | 0.078 ± 0.003 | 0.058 ± 0.002 | 0.050 ± 0.004 | 0.059 ± 0.000 | 0.091 ± 0.000 | 0.125 ± 0.000 | 0.048 ± 0.003 |
| Greedy (BFS order) | 0.080 ± 0.000 | 0.060 ± 0.000 | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.091 ± 0.000 | 0.125 ± 0.000 | 0.051 ± 0.000 |
| Greedy + refinement | 0.048 ± 0.000 | 0.024 ± 0.000 | 0.011 ± 0.000 | 0.059 ± 0.000 | 0.091 ± 0.000 | 0.125 ± 0.000 | 0.051 ± 0.000 |
| GNN, unsupervised (no RL) | 0.080 ± 0.000 | 0.060 ± 0.000 | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.091 ± 0.000 | 0.125 ± 0.000 | 0.050 ± 0.002 |
| RL, MLP (no GNN) | 0.080 ± 0.000 | 0.060 ± 0.000 | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.091 ± 0.000 | 0.125 ± 0.000 | 0.051 ± 0.000 |
| GNN+RL, no context (ablation) | 0.080 ± 0.000 | 0.060 ± 0.000 | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.091 ± 0.000 | 0.125 ± 0.000 | 0.051 ± 0.000 |
| GAT+RL (alternative encoder) | 0.080 ± 0.000 | 0.060 ± 0.000 | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.091 ± 0.000 | 0.125 ± 0.000 | 0.051 ± 0.000 |
| GNN+PPO (alternative RL algorithm) | 0.080 ± 0.000 | 0.060 ± 0.000 | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.091 ± 0.000 | 0.125 ± 0.000 | 0.051 ± 0.000 |
| GNN+RL (proposed) | 0.080 ± 0.000 | 0.060 ± 0.000 | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.091 ± 0.000 | 0.125 ± 0.000 | 0.051 ± 0.000 |

## Reward-weight sensitivity (proposed GNN+RL)

Larger w_bal penalises imbalance more during training. Cut and imbalance are reported separately; the Pareto view is in tradeoff.png.

| w_bal | synthetic_100 | synthetic_200 | synthetic_300 | karate | les_miserables | davis_women | snap_email_eu_core |
|---|---|---|---|---|---|---|---|
| 0.0 | cut 0.618 / imb 0.080 | cut 0.638 / imb 0.060 | cut 0.596 / imb 0.053 | cut 0.605 / imb 0.059 | cut 0.559 / imb 0.091 | cut 0.775 / imb 0.125 | cut 0.579 / imb 0.051 |
| 0.5 | cut 0.615 / imb 0.080 | cut 0.634 / imb 0.060 | cut 0.596 / imb 0.053 | cut 0.577 / imb 0.059 | cut 0.558 / imb 0.091 | cut 0.775 / imb 0.125 | cut 0.578 / imb 0.051 |
| 2.0 | cut 0.605 / imb 0.080 | cut 0.631 / imb 0.060 | cut 0.584 / imb 0.053 | cut 0.610 / imb 0.059 | cut 0.549 / imb 0.091 | cut 0.766 / imb 0.125 | cut 0.579 / imb 0.051 |
| 5.0 | cut 0.612 / imb 0.080 | cut 0.639 / imb 0.060 | cut 0.593 / imb 0.053 | cut 0.597 / imb 0.059 | cut 0.560 / imb 0.091 | cut 0.782 / imb 0.125 | cut 0.579 / imb 0.051 |

## Pareto-optimal points per test group (minimise cut and imbalance)

- synthetic_100: Greedy + refinement
- synthetic_200: Greedy + refinement
- synthetic_300: Greedy + refinement
- karate: GNN, unsupervised (no RL)
- les_miserables: Greedy + refinement
- davis_women: Greedy + refinement
- snap_email_eu_core: Random balanced; GNN, unsupervised (no RL)

## Feasibility

Every method enforces the same load cap. Fraction of seeds with all test graphs feasible: Random balanced=1, Greedy (BFS order)=1, Greedy + refinement=1, GNN, unsupervised (no RL)=1, RL, MLP (no GNN)=1, GNN+RL, no context (ablation)=1, GAT+RL (alternative encoder)=1, GNN+PPO (alternative RL algorithm)=1, GNN+RL (proposed)=1.

## Runtime

Baselines: total seconds across all seeds, all test graphs - random=0.2, greedy=0.4, greedy_refine=0.8, gnn_dmon=219.9.
RL and GNN-trained variants: training seconds per run (mean) - gat=1445, gnn_noctx=365, gnn_ppo=716, gnn=391, mlp=295.
