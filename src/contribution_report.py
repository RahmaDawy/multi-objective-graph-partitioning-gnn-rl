"""Contribution study report: why does GNN+RL lose to the greedy heuristic?

Part A (representation vs optimisation):
  GNN+RL (reference, from the main experiment) vs + neighbour fractions, + imitation warm start,
  and both; the imitation-only policies (before RL); greedy and greedy + refinement.
Part B (node order):
  GNN+RL and greedy with BFS (reference), degree and random node orders.

Reads results/gnn_seed*.json and results/contribution/*.json.
Writes results/contribution.md, results/contribution.csv and results/contribution.png.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

from baselines import greedy, greedy_refine, sequential_fill
from env import evaluate_partition
from graphs import build_test_sets, node_order


def load_runs(pattern):
    runs = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def rl_rows(runs, key="test"):
    """{group: [per-seed mean cut ratio]}, {group: [per-seed mean imbalance]}"""
    cut, imb = {}, {}
    for r in runs:
        test = r[key] if key == "test" else (r.get("imitation_only") or {}).get("test")
        if not test:
            continue
        for g, rows in test.items():
            cut.setdefault(g, []).append(np.mean([x["cut_ratio"] for x in rows]))
            imb.setdefault(g, []).append(np.mean([x["imbalance"] for x in rows]))
    return cut, imb


def heuristic_rows(fn, groups, k, eps):
    cut, imb = {}, {}
    for g, graphs in groups.items():
        rows = [evaluate_partition(G, fn(G), k, eps) for G in graphs]
        cut[g] = [np.mean([x["cut_ratio"] for x in rows])]
        imb[g] = [np.mean([x["imbalance"] for x in rows])]
    return cut, imb


def cell(vals):
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"


def overall(cut, groups):
    """Mean over test groups, per seed, then mean and std across seeds."""
    if not all(g in cut for g in groups):
        return []
    n = min(len(cut[g]) for g in groups)
    return [float(np.mean([cut[g][i] for g in groups])) for i in range(n)]


def main(args):
    k, eps = args.k, args.eps
    groups = build_test_sets(k)
    names = list(groups)
    cdir = os.path.join(args.results, "contribution")

    def runs(variant, folder):
        return load_runs(os.path.join(folder, f"{variant}_seed*.json"))

    ref = runs("gnn", args.results)
    rows_a = [
        ("GNN+RL (reference, main experiment)", rl_rows(ref), len(ref)),
        ("+ neighbour fractions", rl_rows(runs("gnn_nbr", cdir)), len(runs("gnn_nbr", cdir))),
        ("+ imitation warm start, then RL", rl_rows(runs("gnn_bc", cdir)), len(runs("gnn_bc", cdir))),
        ("+ both, then RL", rl_rows(runs("gnn_nbr_bc", cdir)), len(runs("gnn_nbr_bc", cdir))),
        ("Imitation only (no RL)", rl_rows(runs("gnn_bc", cdir), "bc"), len(runs("gnn_bc", cdir))),
        ("Imitation only + neighbour fractions (no RL)", rl_rows(runs("gnn_nbr_bc", cdir), "bc"),
         len(runs("gnn_nbr_bc", cdir))),
        ("Sequential fill (BFS order, no learning)",
         heuristic_rows(lambda G: sequential_fill(G, k, eps), groups, k, eps), 1),
        ("Greedy (BFS order)", heuristic_rows(lambda G: greedy(G, k, eps), groups, k, eps), 1),
        ("Greedy + refinement", heuristic_rows(lambda G: greedy_refine(G, k, eps), groups, k, eps), 1),
    ]

    rows_b = []
    for order, variant in [("bfs", "gnn"), ("degree", "gnn_order_degree"), ("random", "gnn_order_random")]:
        rr = ref if order == "bfs" else runs(variant, cdir)
        rows_b.append((f"GNN+RL, {order} order", rl_rows(rr), len(rr)))
        rows_b.append((f"Sequential fill, {order} order",
                       heuristic_rows(lambda G, o=order: sequential_fill(G, k, eps, order=node_order(G, o, 0)),
                                      groups, k, eps), 1))
        rows_b.append((f"Greedy, {order} order",
                       heuristic_rows(lambda G, o=order: greedy(G, k, eps, order=node_order(G, o, 0)),
                                      groups, k, eps), 1))

    # Imitation details
    notes = []
    for variant in ["gnn_bc", "gnn_nbr_bc"]:
        rr = runs(variant, cdir)
        if rr:
            acc = [r["imitation_only"]["train_accuracy"] for r in rr if r.get("imitation_only")]
            kept = sum(1 for r in rr if r.get("best_iter") == -1)
            notes.append(f"- `{variant}`: imitation accuracy on training graphs {np.mean(acc):.3f} "
                         f"(mean over {len(acc)} seeds). In {kept} of {len(rr)} seeds the validation "
                         f"set preferred the imitation-only policy over any RL checkpoint.")

    md = [f"# Contribution study (k={k}, eps={eps}, w_bal=0.5)", "",
          "Cut ratio on the held-out test graphs; lower is better. RL rows: mean ± std across seeds. "
          "Heuristics are deterministic (single value). Seeds = number of runs found.", "",
          "Sequential fill places nodes in order and fills each partition to the cap before the next. "
          "It is the trivial policy an untrained agent falls back to, so a learned policy should beat it "
          "clearly before it can be said to have learned anything.", "",
          "## A. Representation vs optimisation", "",
          "| Method | Seeds | " + " | ".join(names) + " | All groups |",
          "|---|---|" + "---|" * (len(names) + 1)]
    for label, (cut, _), n in rows_a:
        md.append(f"| {label} | {n} | " + " | ".join(cell(cut.get(g, [])) for g in names)
                  + f" | {cell(overall(cut, names))} |")
    md += ["", "Imbalance (mean over groups; 0 = perfectly balanced):", "",
           "| Method | Imbalance |", "|---|---|"]
    for label, (_, imb), _ in rows_a:
        md.append(f"| {label} | {cell(overall(imb, names))} |")
    md += [""] + (notes or ["- No imitation runs found."])
    md += ["", "## B. Node order", "",
           "| Method | Seeds | " + " | ".join(names) + " | All groups |",
           "|---|---|" + "---|" * (len(names) + 1)]
    for label, (cut, _), n in rows_b:
        md.append(f"| {label} | {n} | " + " | ".join(cell(cut.get(g, [])) for g in names)
                  + f" | {cell(overall(cut, names))} |")
    md += ["", "Random order uses a new order in each training episode and a fixed order (seed 0) "
           "for test, for both GNN+RL and greedy."]
    if not ref:
        md += ["", "Note: the reference GNN+RL runs (results/gnn_seed*.json) were not found. "
               "Run the main experiment for the reference rows."]

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "contribution.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(args.out, "contribution.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["part", "method", "seeds", "group", "cut_ratio_mean", "cut_ratio_std"])
        for part, rows in [("A", rows_a), ("B", rows_b)]:
            for label, (cut, _), n in rows:
                for g in names:
                    v = cut.get(g, [])
                    if v:
                        w.writerow([part, label, n, g, f"{np.mean(v):.4f}", f"{np.std(v):.4f}"])
    print("\n".join(md))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for ax, rows, title in [(axes[0], rows_a, "A. Representation vs optimisation"),
                                (axes[1], rows_b, "B. Node order")]:
            labels, means, errs = [], [], []
            for label, (cut, _), _ in rows:
                o = overall(cut, names)
                if o:
                    labels.append(label); means.append(np.mean(o)); errs.append(np.std(o))
            y = np.arange(len(labels))
            ax.barh(y, means, xerr=errs,
                    color=["C7" if ("Greedy" in l or "Sequential" in l) else "C0" for l in labels])
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel("Mean cut ratio over test groups (lower is better)")
            ax.set_title(title)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "contribution.png"), dpi=130)
    except ImportError:
        print("matplotlib not installed; skipping plot")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
