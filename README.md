# Balanced Graph Partitioning with GNN + Reinforcement Learning

**Can a graph neural network trained with reinforcement learning learn to split a graph into balanced parts better than a simple heuristic?** This project builds the agent, compares it against classical, learned and ablated baselines on synthetic and real graphs, and investigates why it falls short.

Project 3 of the *Graph Neural Networks + Reinforcement Learning* undergraduate research assignment.

**Author:** Rahma Asem Dawi · **Course:** New Trends In AI ·

![Mean cut ratio of every method over the 7 held-out test groups](figures/headline.png)

## Key findings

1. **A simple heuristic wins.** Greedy assignment followed by local refinement cuts **40% of edges** on average, against **about 62%** for every reinforcement-learning agent. It is best on 5 of the 7 test groups; an unsupervised GNN wins the other two.
2. **The RL agents learned a trivial rule.** Every RL variant lands within 0.01 of *sequential fill*, a no-learning rule that fills partition 1, then 2, and so on, in breadth-first order (mean cut ratio 0.623). Training improves the agents from the random level (about 0.75) to exactly that point and no further.
3. **At k = 4, neither the encoder nor the RL algorithm matters.** GraphSAGE, graph attention (GAT), a plain MLP with no graph network, A2C and PPO all end within 0.01 of each other. PPO reaches the plateau about three times faster.
4. **Imitation helps; RL on top does not.** Pre-training the agent to imitate greedy lowers its cut ratio to 0.593. Further RL training adds nothing, and the validation set preferred the imitation-only model in 4 of 5 seeds.
5. **The gap is about learning, not information.** Giving the agent exactly the information greedy uses did not help (0.626 against 0.619).
6. **With two groups, PPO can escape the trivial rule.** At k = 2, A2C and the MLP agent again learn only the fill rule, but PPO escapes it in 2 of 5 seeds. The best seed nearly matches greedy + refinement on synthetic graphs and beats it on three real networks, the only case in the project where RL beats the best heuristic.

The conclusion is a negative result, reported as such: with 4 groups and this training budget, the GNN + RL agent does not learn more than the order in which nodes are placed. With 2 groups, PPO sometimes learns a genuinely structure-aware policy, which supports the diagnosis that the obstacle is optimisation.

## Contents

- [Problem](#problem)
- [Results](#results)
- [Research contribution: why does RL lose?](#research-contribution-why-does-rl-lose)
- [Quick start](#quick-start)
- [Reproducing every result](#reproducing-every-result)
- [Repository structure](#repository-structure)
- [Method details](#method-details)
- [Data](#data)
- [Hyperparameters](#hyperparameters)
- [Limitations](#limitations)
- [References](#references)
- [Attribution](#attribution)

## Problem

Split the nodes of a graph into **k = 4 groups** (a second experiment uses k = 2) so that:

- as few edges as possible connect different groups (**cut ratio**, lower is better), and
- the groups have nearly equal size (**imbalance**, lower is better). A hard limit allows each group at most 5% more than an equal share.

This models problems such as spreading work across 4 machines so that machines communicate as little as possible. The agent places nodes **one at a time**: at each step, a graph neural network reads the graph and the groups chosen so far, and the policy picks a group for the next node. Full groups are masked out, so every partition it produces respects the size limit.

## Results

All numbers are on **held-out test graphs** that were never used for training or model selection. Learned methods are averaged over **5 random seeds**. Full tables with standard deviations are in [`results/summary.md`](results/summary.md).

### Main comparison

| Method | Type | Cut ratio, all 7 groups | Synthetic graphs | Real graphs | Imbalance |
|---|---|---|---|---|---|
| Random balanced | No learning | 0.752 | 0.749 | 0.754 | 0.073 |
| Sequential fill | No learning | 0.623 | 0.618 | 0.627 | 0.074 |
| MLP + RL (no GNN) | RL baseline | 0.628 | 0.618 | 0.635 | 0.074 |
| GNN + RL, no context | Ablation | 0.622 | 0.616 | 0.627 | 0.074 |
| GAT + RL | Alternative GNN | 0.623 | 0.618 | 0.627 | 0.074 |
| GNN + PPO | Alternative RL | 0.624 | 0.618 | 0.629 | 0.074 |
| **GNN + RL (A2C), proposed** | Proposed | 0.619 | 0.615 | 0.622 | 0.074 |
| GNN, unsupervised (no RL) | GNN baseline | 0.565 | 0.614 | 0.529 | 0.074 |
| Greedy | Classical | 0.562 | 0.518 | 0.595 | 0.074 |
| **Greedy + refinement** | Classical | **0.397** | **0.281** | **0.485** | **0.058** |

Synthetic graphs are 15 planted-partition graphs of 100, 200 and 300 nodes. Real graphs are Zachary's Karate Club, Les Misérables, Davis Southern Women, and the SNAP email-Eu-core network (about 1,000 nodes). All methods produced valid partitions on every test graph.

The unsupervised GNN is the strongest learned method on the real graphs, and best of all methods on Karate Club and email-Eu-core.

![Cut ratio for every method on every test group](figures/per_graph_heatmap.png)

### Training

![Training cut ratio over iterations](results/training_curves.png)

All agents start at the random level (about 0.75) and settle at about 0.63, the sequential-fill level. PPO gets there in about 50 iterations, the A2C variants in 150–250. The ablation without the partial assignment (green) never improves during training: it cannot see which groups are filling up.

Training time per run on one CPU core: MLP 5 minutes, GNN (A2C) 6.5 minutes, GNN (PPO) 12 minutes, GAT 24 minutes.

### Sensitivity to the reward weight

The reward combines the cut with an imbalance penalty weighted by `w_bal`. The proposed agent was trained with `w_bal` = 0, 0.5, 2 and 5, five seeds each.

| `w_bal` | 0.0 | 0.5 | 2.0 | 5.0 |
|---|---|---|---|---|
| Cut ratio, all groups | 0.624 | 0.619 | 0.618 | 0.623 |
| Imbalance, all groups | 0.074 | 0.074 | 0.074 | 0.074 |

The weight has **no measurable effect**. The hard size limit already decides balance: the agent fills each group up to the limit whatever the weight. A weighted reward can hide trade-offs, which is why this check matters; here it shows that the trade-off is set by the constraint, not the reward.

### Sensitivity to the size limit

| Tolerance `eps` | GNN + RL cut | GNN + RL imbalance | Greedy + refinement cut | Greedy + refinement imbalance |
|---|---|---|---|---|
| 0.00 | 0.628 | 0.005 | 0.532 | 0.005 |
| 0.05 | 0.617 | 0.068 | 0.324 | 0.039 |
| 0.10 | 0.598 | 0.120 | 0.303 | 0.067 |
| 0.20 | 0.581 | 0.210 | 0.354 | 0.157 |

A looser limit lets the agent cut slightly fewer edges at the cost of more imbalance. Greedy + refinement cuts fewer edges at every tolerance, with equal or lower imbalance. (Means over all 19 test graphs, each weighted equally, so the 15 synthetic graphs dominate; this is why the 0.05 row differs slightly from the main table, which averages the 7 groups. See [`results/eps_sweep.md`](results/eps_sweep.md).)

### Agreement with the hidden groups

The synthetic graphs are generated with 4 hidden groups, so for them a correct answer exists. The Adjusted Rand Index (ARI) measures how closely each method's partition matches those groups: 1 = identical, 0 = no better than chance. It does not apply to the real graphs, which have no known 4-way answer.

| Method | ARI, synthetic test graphs |
|---|---|
| Random balanced | 0.002 |
| Sequential fill (no learning) | 0.186 |
| MLP + RL (no GNN) | 0.183 |
| GNN + RL, no context | 0.187 |
| GAT + RL | 0.186 |
| GNN + PPO | 0.186 |
| GNN + RL (A2C), proposed | 0.190 |
| GNN, unsupervised (no RL) | 0.178 |
| + imitation of greedy, then RL | 0.251 |
| + greedy's information and imitation, then RL | 0.265 |
| Greedy | 0.288 |
| **Greedy + refinement** | **0.746** |

The ranking matches the cut ratio. Every RL agent recovers the hidden groups exactly as well as sequential fill, imitation lifts the agent part of the way towards greedy, and greedy + refinement recovers them far better than anything else (0.897 on the 300-node graphs). With degree or random node order, the RL agents score about 0, confirming that their partitions follow the node order rather than the graph's structure. Means over 5 seeds for learned methods; full table with standard deviations: [`results/ari.md`](results/ari.md).

### Two-way partitioning (k = 2)

To check whether the findings depend on the number of groups, the proposed agent (A2C), the MLP agent and the PPO agent were also trained to split the graphs into **2 groups**, 5 seeds each, on graphs generated with 2 hidden groups. Results are in [`results/k2/summary.md`](results/k2/summary.md) and [`results/k2/ari.md`](results/k2/ari.md).

| Method | Cut ratio, all 7 groups | Synthetic graphs | Real graphs | ARI, synthetic |
|---|---|---|---|---|
| Random balanced | 0.502 | 0.501 | 0.503 | 0.000 |
| Sequential fill (= greedy at k = 2) | 0.310 | 0.269 | 0.340 | 0.496 |
| MLP + RL (no GNN) | 0.310 | 0.269 | 0.340 | 0.496 |
| GNN + RL (A2C), proposed | 0.310 | 0.269 | 0.340 | 0.496 |
| GNN + PPO, mean of 5 seeds | 0.263 ± 0.059 | 0.192 | 0.316 | 0.686 ± 0.233 |
| GNN + PPO, best seed (seed 1) | 0.173 | 0.077 | 0.245 | not computed per seed |
| GNN, unsupervised (no RL) | 0.355 | 0.437 | 0.294 | 0.116 |
| **Greedy + refinement** | **0.171** | **0.063** | 0.253 | **1.000** |

![Two-way partitioning: the PPO seeds that escaped the fill rule](figures/k2_comparison.png)

- **At k = 2, greedy and sequential fill give identical results on every test graph** (their partitions were compared node by node on the 18 synthetic and small real graphs): in breadth-first order, a new node's placed neighbours are almost all in the first group, so greedy keeps choosing it until it is full.
- **A2C and the MLP agent again learn exactly the fill rule** in every seed. Their best checkpoint is the first one validated (update 25); nothing better appears later.
- **PPO escapes the fill rule in 2 of 5 seeds.** Their training cut ratio drops from about 0.31 to 0.12–0.15 around updates 200 and 310, and validation selects late checkpoints (updates 350 and 300). The other 3 PPO seeds stay at the fill level.
- **The best PPO seed nearly matches greedy + refinement on synthetic graphs (0.077 against 0.063) and beats it on three real networks**: Les Misérables (0.248 against 0.299), Davis Southern Women (0.247 against 0.326) and email-Eu-core (0.253 against 0.258). This is the only case in the project where an RL agent beats the best heuristic on any test graph.
- Two of five seeds is a small, high-variance result, but it supports the diagnosis below: with the same encoder and the same state, the agent *can* learn a structure-aware policy when the decision is simpler and the optimiser explores enough. The obstacle is optimisation, not representation.

## Research contribution: why does RL lose?

A GNN with an actor-critic agent is a standard combination, so this project does not claim a new method. Its contribution is a **controlled diagnostic study** of why the agent loses to greedy, with three hypotheses:

- **H1, representation:** the agent cannot easily see what greedy sees (how many neighbours are already in each group).
- **H2, optimisation:** the agent can see enough, but learning from reward alone is too hard in this budget.
- **H3, node order:** much of each method's result comes from the order in which nodes are placed.

To separate them, the study adds a diagnostic baseline (sequential fill), gives the agent greedy's information directly, pre-trains it to imitate greedy, and changes the node order.

![Contribution study results](results/contribution.png)

| Variant | Cut ratio, all groups |
|---|---|
| GNN + RL (reference) | 0.619 |
| + greedy's information in the state | 0.626 |
| + imitation of greedy, then RL | 0.591 |
| + both, then RL | 0.591 |
| Imitation only, no RL | 0.593 |
| Imitation only, with greedy's information | 0.585 |
| Sequential fill (no learning) | 0.623 |
| Greedy | 0.562 |

| Node order | GNN + RL | Sequential fill | Greedy |
|---|---|---|---|
| Breadth-first (default) | 0.619 | 0.623 | 0.562 |
| Highest degree first | 0.643 | 0.642 | 0.428 |
| Random | 0.757 | 0.763 | 0.460 |

**Outcomes:**

- **H1 rejected.** Adding greedy's information alone does not help.
- **H2 partly supported.** Imitation improves the agent, but the gain comes from imitation, not RL. The imitating agent agrees with greedy's choice 83% of the time, yet still trails greedy, because small mistakes accumulate as nodes are placed.
- **H3 supported.** Under every node order the RL agent matches sequential fill almost exactly, so its result is set by the order. Greedy, which actually uses the graph, improves with degree order (0.428).

Full tables: [`results/contribution.md`](results/contribution.md).

## Quick start

Requires Python 3.10 or newer (results were produced with 3.11). CPU only; no GPU needed. `requirements.txt` pins the exact library versions used, which are needed to regenerate the same synthetic graphs.

```bash
git clone https://github.com/RahmaDawy/multi-objective-graph-partitioning-gnn-rl.git
cd graph-rl-partitioning
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/download_data.py            # SNAP email-Eu-core test graph, under 1 MB
```

Train one agent for a few iterations to check the setup (about 1 minute):

```bash
python src/train.py --config config.json --variant gnn --iters 5 --val_every 5 --val_graphs 2 --out test_run
```

The `results/` folder already contains every reported number, figure, log and trained model, so nothing needs to be rerun to inspect them.

## Reproducing every result

```bash
python run_all.py --jobs 4             # any system, including Windows PowerShell
bash run_all.sh                        # macOS / Linux alternative (JOBS=4 bash run_all.sh)
python src/ari_report.py               # agreement with the hidden groups (a few minutes)
python src/make_figures.py             # the two main README figures in figures/
python src/make_k2_figure.py           # the k = 2 figure
```

`run_all.py` trains 95 agents (5 seeds each), runs every baseline, and writes all tables and plots to `results/`:

| Experiment | Agents |
|---|---|
| Main comparison: GNN + RL, GNN + PPO, GAT + RL, MLP + RL, no-context ablation | 25 |
| Reward-weight sensitivity, `w_bal` = 0, 2, 5 | 15 |
| Size-limit sensitivity, `eps` = 0, 0.10, 0.20 | 15 |
| Contribution study: 5 variants | 25 |
| Two-way partitioning (k = 2): GNN + RL, MLP + RL, GNN + PPO | 15 |

Expect roughly 1.5–2.5 hours with 4–6 parallel jobs on a laptop with 16 GB of RAM. Each job uses 1–2 GB; with 8 GB of RAM use `--jobs 2`. If the run stops, the same command resumes and skips finished agents; `--fresh` reruns everything. `--part main`, `--part contribution` or `--part k2` runs one part; `k2` is the two-way (k = 2) experiment, 15 agents, written to `results/k2/`.

Train a single configuration:

```bash
python src/train.py --config config.json --variant gnn --seed 0 --out results
```

Variants: `gnn`, `gnn_ppo`, `gat`, `mlp`, `gnn_noctx`, `gnn_nbr`, `gnn_bc`, `gnn_nbr_bc`, `gnn_order_degree`, `gnn_order_random`. Any value in `config.json` can be overridden on the command line, for example `--k 2 --eps 0.1 --w_bal 2.0 --iters 800`.

## Repository structure

```
graph-rl-partitioning/
├── README.md
├── requirements.txt          package requirements
├── environment.txt           exact versions used for development
├── config.json               all hyperparameters (read by train.py)
├── run_all.py                runs every experiment, any OS, resumable
├── run_all.sh                same, for macOS / Linux
├── figures/                  README figures (src/make_figures.py)
├── data/                     every graph used, as edge lists (src/prepare_data.py)
│   └── raw/                  SNAP download goes here (not committed)
├── results/                  all outputs: tables, plots, logs, trained models
│   ├── summary.md            main results, sensitivity, Pareto, runtime
│   ├── eps_sweep.md          size-limit sensitivity
│   ├── contribution.md       contribution study
│   ├── *.png                 plots
│   ├── <variant>_seed<s>.json   per-run training log and test metrics
│   ├── <variant>_seed<s>.pt     trained model (best validation checkpoint)
│   ├── sweep_wbal_*/  sweep_eps_*/  contribution/   runs of each study
│   ├── k2/                   two-way (k = 2) experiment: tables, plots, runs
└── src/
    ├── graphs.py             graph generation and loading, node orders, splits
    ├── env.py                partitioning environment, reward, metrics
    ├── model.py              GraphSAGE, GAT and MLP encoders; actor-critic heads
    ├── train.py              A2C and PPO training, imitation warm start, evaluation
    ├── baselines.py          random, sequential fill, greedy, greedy + refinement
    ├── gnn_baseline.py       unsupervised GNN partitioner (no RL)
    ├── evaluate.py           baselines, seed aggregation, main tables and plots
    ├── eps_sweep_report.py   size-limit sensitivity table
    ├── contribution_report.py   contribution study tables and plot
    ├── ari_report.py         agreement with the hidden groups (Adjusted Rand Index)
    ├── make_figures.py       README figures
    ├── make_k2_figure.py     k = 2 README figure
    ├── download_data.py      downloads the SNAP test graph
    └── prepare_data.py       exports every graph to data/
```

## Method details

### Environment

| Item | Definition |
|---|---|
| Graph | Undirected, unweighted, connected (largest component); static during an episode |
| Order | Each node is placed once, in breadth-first order from the highest-degree node |
| State, per node | Normalised degree and clustering coefficient; its group if already placed; whether it is placed; whether it is the current node; the fill level of each group; episode progress |
| Action | One of the `k` groups for the current node |
| Constraint | Each group holds at most ⌈(1 + eps) · n / k⌉ nodes, enforced by masking full groups, so no penalty for invalid actions is needed |
| Reward | Each step: −(edges newly cut) / (number of edges). At the end: −`w_bal` · imbalance, with imbalance = (largest group · k / n) − 1 |
| Discount | 1 (short, finite episodes) |
| Episode end | When every node is placed |

### Agent

- **Encoder:** two GraphSAGE-style layers with 64 units and mean aggregation over neighbours. Alternatives: a two-layer, two-head graph attention network (GAT), or an MLP that ignores neighbours.
- **Heads:** the actor scores the 4 groups from the current node's embedding; the critic estimates the value from the current node and the mean of all nodes.
- **Training:** advantage actor-critic (A2C) with generalised advantage estimation, or PPO with clipping 0.2 and 4 passes per batch. 8 episodes per update, 400 updates.
- **Model selection:** scored on 10 validation graphs every 25 updates; the best checkpoint is kept and tested.

### Baselines

| Baseline | What it does |
|---|---|
| Random balanced | Random groups within the size limit |
| Sequential fill | Fills group 1, then 2, and so on, in breadth-first order; no learning |
| Greedy | Puts each node in the open group holding most of its already-placed neighbours |
| Greedy + refinement | Greedy, then moves nodes to a group with more of their neighbours while space allows |
| GNN, unsupervised | GraphSAGE trained on each test graph to maximise modularity (DMoN-style), then rounded to groups within the size limit |

## Data

| Split | Graphs | Used for |
|---|---|---|
| Training | 200 synthetic planted-partition graphs, 60–120 nodes | Learning |
| Validation | 10 synthetic graphs, different seed | Choosing the checkpoint |
| Test, synthetic | 5 graphs each of 100, 200 and 300 nodes, different seed | Reported results; larger than training |
| Test, real | Karate Club (34 nodes), Les Misérables (77), Davis Southern Women (32) | Reported results |
| Test, real (SNAP) | email-Eu-core, whole network (about 1,000 nodes) | Reported results; 10 times larger than training |

Test graphs are never used for training, tuning or model selection. Synthetic graphs come from `networkx.random_partition_graph` with fixed seeds, so the code regenerates them exactly, provided the library versions in `requirements.txt` are used: other NetworkX or NumPy versions generate different random graphs from the same seeds. The three small real graphs are bundled with NetworkX.

**Sources:**

- email-Eu-core: SNAP, https://snap.stanford.edu/data/email-Eu-core.html. E-mail network of a European research institution. Made undirected, self-loops removed, largest component kept. Cite Leskovec, Kleinberg & Faloutsos (2007) and Yin, Benson, Leskovec & Gleich (2017). The file is not committed; `src/download_data.py` fetches it.
- Karate Club: Zachary (1977). Les Misérables: Knuth (1993). Davis Southern Women: Davis, Gardner & Gardner (1941). All via NetworkX (BSD-3 licence).

The SNAP page states no licence but asks users to cite the datasets. The terms of the three small original datasets were not checked.

## Hyperparameters

All settings are in `config.json`.

| Parameter | Value |
|---|---|
| Groups `k` | 4 (two-way experiment: 2) |
| Size tolerance `eps` | 0.05 (sensitivity: 0, 0.10, 0.20) |
| Reward weights `w_cut`, `w_bal` | 1.0, 0.5 (sensitivity: `w_bal` = 0, 2, 5) |
| Encoder | 2 layers, 64 units (GAT: 2 heads) |
| Optimiser | Adam, learning rate 3e-4, gradient clipping 0.5 |
| Batch and updates | 8 episodes per update, 400 updates |
| Advantage | GAE, λ = 0.95, normalised per batch |
| Loss | policy gradient + 0.5 · value loss − 0.01 · entropy |
| PPO | clip 0.2, 4 passes per batch |
| Imitation warm start | 100 updates, learning rate 1e-3 |
| Validation | every 25 updates, 10 graphs |
| Unsupervised GNN | 1,000 steps, learning rate 1e-2, collapse weight 1.0 |
| Seeds | 0–4 |

The RL settings were fixed before the final runs, using the training cut ratio of one pilot run. The unsupervised GNN's step count was chosen on the validation graphs. The test set was not used for any choice.

**Environment used for the reported results:** Windows laptop, 20 logical processors, 16 GB RAM, CPU only; Python 3.11.9, PyTorch 2.16.0, NetworkX 3.6.1, NumPy 2.4.6, Matplotlib 3.11.2 (pinned in `requirements.txt`, listed in `environment.txt`). The NetworkX and NumPy versions matter: they determine the random synthetic graphs, and an independent rerun of the no-learning baselines with these versions reproduced the reported numbers exactly.

## Limitations

- **Short training.** 400 updates (3,200 episodes) per agent. Longer training, curriculum learning or a different action design could change the ranking; they were not tested.
- **Weak baselines by industry standards.** Multilevel partitioners such as METIS or KaHIP are much stronger than greedy + refinement and were not included.
- **Few real graphs.** Four real networks, each a single instance; results on them are indicative.
- **Small two-way study.** At k = 2 only three agents were trained, without ablations, and PPO's success depends strongly on the seed (2 of 5). More seeds and longer training would be needed to say how often PPO escapes the fill rule.
- **Fixed node order.** The agent decides groups but not the order of nodes, which the contribution study shows dominates its result.
- **Hard size limit.** Because balance is enforced by the mask, the reward weight has no effect; a soft constraint would be needed to study a real trade-off.
- **The unsupervised GNN optimises on each test graph directly.** This is standard for that kind of method but gives it access to the test graph's structure.
- **No new method is claimed.** The contribution is the diagnostic study and the experimental protocol.

## References

Verify bibliographic details before citing.

- Hamilton, Ying & Leskovec (2017). *Inductive Representation Learning on Large Graphs.* (GraphSAGE)
- Veličković et al. (2018). *Graph Attention Networks.* (GAT)
- Mnih et al. (2016). *Asynchronous Methods for Deep Reinforcement Learning.* (A2C)
- Schulman et al. (2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* (GAE)
- Schulman et al. (2017). *Proximal Policy Optimization Algorithms.* (PPO)
- Tsitsulin, Palowitch, Perozzi & Müller (2023). *Graph Clustering with Graph Neural Networks.* (DMoN)
- Kernighan & Lin (1970). *An Efficient Heuristic Procedure for Partitioning Graphs.*
- Karypis & Kumar (1998). *A Fast and High Quality Multilevel Scheme for Partitioning Irregular Graphs.* (METIS; not used)
- Hubert & Arabie (1985). *Comparing Partitions.* (Adjusted Rand Index)
- Leskovec, Kleinberg & Faloutsos (2007); Yin, Benson, Leskovec & Gleich (2017). (email-Eu-core)
- Zachary (1977); Knuth (1993); Davis, Gardner & Gardner (1941). (small real graphs)

## Attribution

The code is original and uses PyTorch, NumPy, NetworkX and Matplotlib. No pretrained models are used.

AI assistance: the code, this README and the figures were drafted with Claude (Anthropic). The experiments were run by the author on their own machine, and every reported number comes from the files in `results/`; none were edited by hand.
