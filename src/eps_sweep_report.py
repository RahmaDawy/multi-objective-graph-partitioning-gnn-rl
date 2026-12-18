"""Sensitivity to the imbalance tolerance eps (w_bal = 0.5).

For each eps, summarises the proposed GNN+RL runs (5 seeds) and two baselines computed on the
same test graphs with the same cap: random balanced and greedy + refinement.
Writes results/eps_sweep.md and results/eps_sweep.csv.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

from baselines import greedy_refine, random_balanced
from env import evaluate_partition
from graphs import build_test_sets


def summarise(by_seed):
    """Mean over graphs within each seed, then mean and std across seeds."""
    seeds = sorted(by_seed)
    out = {}
    for metric in ["cut_ratio", "imbalance"]:
        vals = [np.mean([r[metric] for r in by_seed[s]]) for s in seeds]
        out[metric] = (float(np.mean(vals)), float(np.std(vals)))
    out["feasible"] = all(r["feasible"] for s in seeds for r in by_seed[s])
    out["n_seeds"] = len(seeds)
    return out


def load_rl(results):
    """Returns {eps: {seed: rows}} for the proposed GNN+RL at w_bal = 0.5."""
    runs = {}
    paths = glob.glob(os.path.join(results, "gnn_seed*.json"))
    paths += glob.glob(os.path.join(results, "sweep_eps_*", "gnn_seed*.json"))
    for path in sorted(paths):
        with open(path) as f:
            r = json.load(f)
        if abs(float(r["args"]["w_bal"]) - 0.5) > 1e-9:
            continue
        eps = float(r["args"]["eps"])
        rows = [row for group in r["test"].values() for row in group]
        runs.setdefault(eps, {})[r["seed"]] = rows
    return runs


def baseline(k, eps, seeds, which):
    groups = build_test_sets(k)
    by_seed = {}
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        rows = []
        for graphs in groups.values():
            for G in graphs:
                p = random_balanced(G, k, eps, rng) if which == "random" else greedy_refine(G, k, eps)
                rows.append(evaluate_partition(G, p, k, eps))
        by_seed[seed] = rows
    return summarise(by_seed)


def fmt(s):
    return f"{s['cut_ratio'][0]:.3f} ± {s['cut_ratio'][1]:.3f}", f"{s['imbalance'][0]:.3f} ± {s['imbalance'][1]:.3f}"


def main(args):
    os.makedirs(args.out, exist_ok=True)
    runs = load_rl(args.results)
    rows_md = []
    rows_csv = []
    for eps in sorted(runs):
        rl = summarise(runs[eps])
        rr = baseline(args.k, eps, args.seeds, "greedy_refine")
        rnd = baseline(args.k, eps, args.seeds, "random")
        rows_md.append((eps, rl, rr, rnd))
        for name, s in [("GNN+RL (proposed)", rl), ("Greedy + refinement", rr), ("Random balanced", rnd)]:
            rows_csv.append([eps, name, f"{s['cut_ratio'][0]:.4f}", f"{s['cut_ratio'][1]:.4f}",
                             f"{s['imbalance'][0]:.4f}", f"{s['imbalance'][1]:.4f}",
                             s["n_seeds"], s["feasible"]])

    with open(os.path.join(args.out, "eps_sweep.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eps", "method", "cut_ratio_mean", "cut_ratio_std", "imbalance_mean",
                    "imbalance_std", "n_seeds", "all_feasible"])
        w.writerows(rows_csv)

    md = [f"# Imbalance tolerance sweep (k={args.k}, w_bal=0.5)", "",
          "Test graphs are the same as in the main experiment. Lower is better for both columns.", "",
          "| eps | Method | Cut ratio | Imbalance | Seeds | All feasible |",
          "|---|---|---|---|---|---|"]
    for eps, rl, rr, rnd in rows_md:
        for name, s in [("GNN+RL (proposed)", rl), ("Greedy + refinement", rr), ("Random balanced", rnd)]:
            c, i = fmt(s)
            md.append(f"| {eps:.2f} | {name} | {c} | {i} | {s['n_seeds']} | {s['feasible']} |")
    with open(os.path.join(args.out, "eps_sweep.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
