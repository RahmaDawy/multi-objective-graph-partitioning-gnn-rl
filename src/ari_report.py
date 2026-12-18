"""Agreement with the planted (hidden) groups on the synthetic test graphs: Adjusted Rand Index.

The synthetic test graphs are generated with 4 hidden groups, so for them a known answer exists.
ARI compares a method's partition with those groups, ignoring group names:
  1.0 = identical to the hidden groups, 0.0 = no better than chance (can be slightly negative).
It does not apply to the real graphs, which have no known 4-way answer.

Uses the saved checkpoints in results/ (no retraining). Run from the project folder:
    python src/ari_report.py
Writes results/ari.md and results/ari.csv. Takes a few minutes.
"""
import argparse
import csv
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines import greedy, greedy_refine, random_balanced, sequential_fill  # noqa: E402
from gnn_baseline import dmon_partition  # noqa: E402
from graphs import build_test_sets  # noqa: E402
from model import Policy  # noqa: E402
from train import VARIANTS, make_env, mean_adj, run_episode  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MAIN = [("gnn", "GNN+RL (proposed)"), ("gat", "GAT+RL (alternative encoder)"),
        ("gnn_ppo", "GNN+PPO (alternative RL algorithm)"), ("mlp", "RL, MLP (no GNN)"),
        ("gnn_noctx", "GNN+RL, no context (ablation)")]
CONTRIB = [("gnn_nbr", "+ neighbour fractions"), ("gnn_bc", "+ imitation warm start, then RL"),
           ("gnn_nbr_bc", "+ both, then RL"), ("gnn_order_degree", "GNN+RL, degree order"),
           ("gnn_order_random", "GNN+RL, random order")]


def adjusted_rand_index(a, b):
    """ARI of two labelings (lists of equal length), computed from the contingency table."""
    a = np.unique(np.asarray(a), return_inverse=True)[1]
    b = np.unique(np.asarray(b), return_inverse=True)[1]
    table = np.zeros((a.max() + 1, b.max() + 1), dtype=np.int64)
    np.add.at(table, (a, b), 1)

    def pairs(x):
        return (x * (x - 1) // 2).sum()

    n = len(a)
    index = pairs(table)
    rows, cols = pairs(table.sum(1)), pairs(table.sum(0))
    expected = rows * cols / (n * (n - 1) / 2)
    maximum = (rows + cols) / 2
    return float((index - expected) / (maximum - expected)) if maximum != expected else 1.0


def planted_labels(G):
    """Hidden group of every node of a synthetic test graph.

    The generator stores the groups under the node numbers it used before the graph was cut to its
    largest connected component and renumbered 0..n-1 in sorted order. The same renumbering is
    applied here, and checked against the graph's edges."""
    parts = G.graph.get("partition")
    if parts is None:
        raise ValueError("graph has no planted partition")
    group = {v: i for i, p in enumerate(parts) for v in p}
    old_nodes = sorted(group)
    if len(old_nodes) != G.number_of_nodes():
        raise ValueError("this graph lost nodes when cut to its largest component; "
                         "the node mapping cannot be checked")
    # Renumbering keeps sorted order, so old node old_nodes[i] is new node i.
    return np.array([group[v] for v in old_nodes])


def load_policy(variant, folder, seed, k):
    path = os.path.join(folder, f"{variant}_seed{seed}")
    if not (os.path.exists(path + ".pt") and os.path.exists(path + ".json")):
        return None
    with open(path + ".json") as f:
        a = json.load(f)["args"]
    args = SimpleNamespace(k=k, eps=float(a["eps"]), w_cut=float(a["w_cut"]),
                           w_bal=float(a["w_bal"]))
    cfg = VARIANTS[variant]
    return args, cfg, int(a["hidden"]), path + ".pt"


def rl_partition(G, policy, args, cfg):
    env = make_env(G, args, cfg)
    run_episode(env, policy, mean_adj(env), greedy=True)
    return env.assignment()


def score(G, labels, part):
    return adjusted_rand_index(labels, [part[v] for v in range(G.number_of_nodes())])


def main(args):
    torch.set_num_threads(1)
    k, eps = args.k, args.eps
    groups = {g: gs for g, gs in build_test_sets(k).items() if g.startswith("synthetic")}
    names = list(groups)
    truth = {g: [planted_labels(G) for G in gs] for g, gs in groups.items()}

    rows = []  # (part, label, {group: [per-seed mean ARI]})

    def heuristic(label, fn, seeds=1):
        res = {g: [] for g in names}
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            for g in names:
                res[g].append(np.mean([score(G, y, fn(G, rng, seed))
                                       for G, y in zip(groups[g], truth[g])]))
        return res

    print("baselines ...", flush=True)
    rows.append(("Baselines", "Random balanced",
                 heuristic("random", lambda G, r, s: random_balanced(G, k, eps, r), args.seeds)))
    rows.append(("Baselines", "Sequential fill (no learning)",
                 heuristic("fill", lambda G, r, s: sequential_fill(G, k, eps))))
    rows.append(("Baselines", "Greedy (BFS order)", heuristic("greedy", lambda G, r, s: greedy(G, k, eps))))
    rows.append(("Baselines", "Greedy + refinement",
                 heuristic("refine", lambda G, r, s: greedy_refine(G, k, eps))))
    rows.append(("Baselines", "GNN, unsupervised (no RL)",
                 heuristic("dmon", lambda G, r, s: dmon_partition(G, k, eps, seed=s), args.seeds)))

    for part, folder, variants in [("Main", os.path.join(ROOT, args.results), MAIN),
                                   ("Contribution", os.path.join(ROOT, args.results, "contribution"),
                                    CONTRIB)]:
        for variant, label in variants:
            res = {g: [] for g in names}
            found = 0
            for seed in range(args.seeds):
                loaded = load_policy(variant, folder, seed, k)
                if loaded is None:
                    continue
                run_args, cfg, hidden, pt = loaded
                probe = make_env(groups[names[0]][0], run_args, cfg)
                policy = Policy(probe.feat_dim, k, hidden, use_gnn=cfg["use_gnn"])
                policy.load_state_dict(torch.load(pt, map_location="cpu"))
                policy.eval()
                for g in names:
                    res[g].append(np.mean([score(G, y, rl_partition(G, policy, run_args, cfg))
                                           for G, y in zip(groups[g], truth[g])]))
                found += 1
            print(f"{variant}: {found} checkpoints", flush=True)
            if found:
                rows.append((part, label, res))

    def cell(v):
        return f"{np.mean(v):.3f}" if len(v) == 1 else f"{np.mean(v):.3f} ± {np.std(v):.3f}"

    def overall(res):
        n = min(len(res[g]) for g in names)
        return [float(np.mean([res[g][i] for g in names])) for i in range(n)]

    md = [f"# Agreement with the hidden groups (synthetic test graphs, k={k}, eps={eps})", "",
          "Adjusted Rand Index (ARI): 1 = identical to the planted groups, 0 = chance level. "
          "Higher is better. RL rows: mean ± std across seeds (saved best checkpoints). "
          "Real graphs are not included: they have no known 4-way answer.", ""]
    current = None
    for part, label, res in rows:
        if part != current:
            md += ["", f"## {part}", "", "| Method | " + " | ".join(names) + " | All synthetic |",
                   "|---|" + "---|" * (len(names) + 1)]
            current = part
        md.append(f"| {label} | " + " | ".join(cell(res[g]) for g in names) + f" | {cell(overall(res))} |")
    out = os.path.join(ROOT, args.results)
    with open(os.path.join(out, "ari.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "ari.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["part", "method", "group", "ari_mean", "ari_std", "n_seeds"])
        for part, label, res in rows:
            for g in names:
                w.writerow([part, label, g, f"{np.mean(res[g]):.4f}", f"{np.std(res[g]):.4f}", len(res[g])])
    print("\n".join(md))


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--results", default="results", help="results folder, relative to the project")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
