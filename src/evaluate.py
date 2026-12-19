"""Run the non-learned baselines on the test graphs, aggregate all methods, and write tables and plots.

Outputs (in --out, default ../results):
  summary.md, summary.csv         main results and reward-weight sensitivity tables
  cut_ratio.png                   bar chart of cut ratio by method and test group
  tradeoff.png                    cut ratio vs imbalance (Pareto view), one panel per test group
  training_curves.png             training cut ratio and validation objective over iterations
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

from baselines import greedy, greedy_refine, random_balanced, sequential_fill
from env import evaluate_partition
from gnn_baseline import dmon_partition
from graphs import build_test_sets

MAIN_WBAL = 0.5  # reward weight used for the main comparison
METHOD_ORDER = ["random", "fill", "greedy", "greedy_refine", "gnn_dmon", "mlp", "gnn_noctx", "gat", "gnn_ppo", "gnn"]
NAMES = {
    "random": "Random balanced",
    "fill": "Sequential fill (no learning)",
    "greedy": "Greedy (BFS order)",
    "greedy_refine": "Greedy + refinement",
    "gnn_dmon": "GNN, unsupervised (no RL)",
    "mlp": "RL, MLP (no GNN)",
    "gnn_noctx": "GNN+RL, no context (ablation)",
    "gat": "GAT+RL (alternative encoder)",
    "gnn_ppo": "GNN+PPO (alternative RL algorithm)",
    "gnn": "GNN+RL (proposed)",
}
COLORS = {"random": "gray", "fill": "C5", "greedy": "C7", "greedy_refine": "C8", "gnn_dmon": "C9",
          "mlp": "C1", "gnn_noctx": "C2", "gat": "C3", "gnn_ppo": "C4", "gnn": "C0"}


def run_baselines(k, eps, seeds):
    """Returns {method: {group: {seed: [per-graph metric dicts]}}} and wall-clock seconds."""
    groups = build_test_sets(k)
    methods = ["random", "fill", "greedy", "greedy_refine", "gnn_dmon"]
    out = {m: {g: {} for g in groups} for m in methods}
    secs = {m: 0.0 for m in methods}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for g, graphs in groups.items():
            rows = {m: [] for m in methods}
            for G in graphs:
                t0 = time.time(); p = random_balanced(G, k, eps, rng); secs["random"] += time.time() - t0
                rows["random"].append(evaluate_partition(G, p, k, eps))
                t0 = time.time(); p = sequential_fill(G, k, eps); secs["fill"] += time.time() - t0
                rows["fill"].append(evaluate_partition(G, p, k, eps))
                t0 = time.time(); p = greedy(G, k, eps); secs["greedy"] += time.time() - t0
                rows["greedy"].append(evaluate_partition(G, p, k, eps))
                t0 = time.time(); p = greedy_refine(G, k, eps); secs["greedy_refine"] += time.time() - t0
                rows["greedy_refine"].append(evaluate_partition(G, p, k, eps))
                t0 = time.time(); p = dmon_partition(G, k, eps, seed=seed); secs["gnn_dmon"] += time.time() - t0
                rows["gnn_dmon"].append(evaluate_partition(G, p, k, eps))
            for m in methods:
                out[m][g][seed] = rows[m]
    return out, secs


def collect(paths):
    """Returns {(variant, w_bal): {group: {seed: rows}}} and {variant: [train seconds]}."""
    runs, times = {}, {}
    for path in paths:
        with open(path) as f:
            r = json.load(f)
        key = (r["variant"], float(r["args"]["w_bal"]))
        for g, rows in r["test"].items():
            runs.setdefault(key, {}).setdefault(g, {})[r["seed"]] = rows
        times.setdefault(r["variant"], []).append(r["train_time_s"])
    return runs, times


def summarise(by_seed):
    """Mean over graphs within each seed, then mean and std across seeds."""
    stats = {}
    seeds = sorted(by_seed)
    for metric in ["cut_ratio", "imbalance"]:
        seed_means = [np.mean([row[metric] for row in by_seed[s]]) for s in seeds]
        stats[metric] = (float(np.mean(seed_means)), float(np.std(seed_means)))
    stats["feasible"] = all(all(r["feasible"] for r in by_seed[s]) for s in seeds)
    stats["n_seeds"] = len(seeds)
    return stats


def pareto_flags(points):
    """points: list of (cut, imbalance). Returns True where the point is non-dominated (both minimised)."""
    flags = []
    for i, (c, b) in enumerate(points):
        dominated = any((c2 <= c and b2 <= b) and (c2 < c or b2 < b)
                        for j, (c2, b2) in enumerate(points) if j != i)
        flags.append(not dominated)
    return flags


def main(args):
    os.makedirs(args.out, exist_ok=True)
    groups = list(build_test_sets(args.k).keys())

    base, base_secs = run_baselines(args.k, args.eps, range(args.seeds))
    main_paths = sorted(glob.glob(os.path.join(args.results, "*_seed*.json")))
    sweep_paths = sorted(glob.glob(os.path.join(args.results, "sweep_wbal_*", "*_seed*.json")))
    runs, train_secs = collect(main_paths + sweep_paths)

    # Main table: baselines + RL variants at MAIN_WBAL.
    table = {}
    for m in METHOD_ORDER:
        if m in base:
            by_group = base[m]
        else:
            by_group = runs.get((m, MAIN_WBAL), {})
        if not by_group:
            continue
        table[m] = {g: summarise(by_group[g]) for g in groups}

    # Sensitivity: proposed GNN+RL across reward weights.
    sweep = {}
    for (variant, w), by_group in sorted(runs.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if variant == "gnn":
            sweep[w] = {g: summarise(by_group[g]) for g in groups if g in by_group}

    # CSV
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "group", "cut_ratio_mean", "cut_ratio_std", "imbalance_mean",
                    "imbalance_std", "n_seeds", "all_feasible"])
        for m, d in table.items():
            for g in groups:
                s = d[g]
                w.writerow([m, g, f"{s['cut_ratio'][0]:.4f}", f"{s['cut_ratio'][1]:.4f}",
                            f"{s['imbalance'][0]:.4f}", f"{s['imbalance'][1]:.4f}",
                            s["n_seeds"], s["feasible"]])
        for wv, d in sweep.items():
            for g in groups:
                if g not in d:
                    continue
                s = d[g]
                w.writerow([f"sweep_gnn_wbal_{wv}", g, f"{s['cut_ratio'][0]:.4f}",
                            f"{s['cut_ratio'][1]:.4f}", f"{s['imbalance'][0]:.4f}",
                            f"{s['imbalance'][1]:.4f}", s["n_seeds"], s["feasible"]])

    md = [f"# Results (k={args.k}, eps={args.eps}, reward weight w_bal={MAIN_WBAL} for RL)", "",
          "Lower is better for both objectives. Values are mean ± std across seeds (for the "
          "deterministic greedy baselines the std is 0).", "",
          "## Cut ratio (fraction of edges cut)", "",
          "| Method | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for m, d in table.items():
        md.append(f"| {NAMES[m]} | " + " | ".join(
            f"{d[g]['cut_ratio'][0]:.3f} ± {d[g]['cut_ratio'][1]:.3f}" for g in groups) + " |")
    md += ["", "## Imbalance (0 = perfectly balanced)", "",
           "| Method | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for m, d in table.items():
        md.append(f"| {NAMES[m]} | " + " | ".join(
            f"{d[g]['imbalance'][0]:.3f} ± {d[g]['imbalance'][1]:.3f}" for g in groups) + " |")

    md += ["", "## Reward-weight sensitivity (proposed GNN+RL)", "",
           "Larger w_bal penalises imbalance more during training. Cut and imbalance are reported "
           "separately; the Pareto view is in tradeoff.png.", "",
           "| w_bal | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for wv, d in sweep.items():
        md.append(f"| {wv} | " + " | ".join(
            f"cut {d[g]['cut_ratio'][0]:.3f} / imb {d[g]['imbalance'][0]:.3f}" if g in d else "-"
            for g in groups) + " |")

    # Pareto analysis per group, over all methods and sweep points.
    md += ["", "## Pareto-optimal points per test group (minimise cut and imbalance)", ""]
    for g in groups:
        pts, labels = [], []
        for m, d in table.items():
            pts.append((d[g]["cut_ratio"][0], d[g]["imbalance"][0])); labels.append(NAMES[m])
        for wv, d in sweep.items():
            if g in d:
                pts.append((d[g]["cut_ratio"][0], d[g]["imbalance"][0]))
                labels.append(f"GNN+RL w_bal={wv}")
        flags = pareto_flags(pts)
        front = [l for l, f in zip(labels, flags) if f]
        md.append(f"- {g}: " + "; ".join(front))

    md += ["", "## Feasibility", "",
           "Every method enforces the same load cap. Fraction of seeds with all test graphs feasible: "
           + ", ".join(f"{NAMES[m]}={int(all(table[m][g]['feasible'] for g in groups))}"
                       for m in table) + "."]
    md += ["", "## Runtime", "",
           "Baselines: total seconds across all seeds, all test graphs - "
           + ", ".join(f"{m}={t:.1f}" for m, t in base_secs.items()) + "."]
    if train_secs:
        md.append("RL and GNN-trained variants: training seconds per run (mean) - "
                  + ", ".join(f"{v}={np.mean(t):.0f}" for v, t in train_secs.items()) + ".")
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        methods = list(table)
        x = np.arange(len(groups))
        width = 0.8 / len(methods)
        fig, ax = plt.subplots(figsize=(12, 4.8))
        for i, m in enumerate(methods):
            ax.bar(x + i * width, [table[m][g]["cut_ratio"][0] for g in groups], width,
                   yerr=[table[m][g]["cut_ratio"][1] for g in groups], label=NAMES[m],
                   color=COLORS[m], capsize=2)
        ax.set_xticks(x + width * (len(methods) - 1) / 2)
        ax.set_xticklabels(groups, rotation=15)
        ax.set_ylabel("Cut ratio (lower is better)")
        ax.set_title(f"Balanced {args.k}-way partitioning on held-out test graphs")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "cut_ratio.png"), dpi=130)
        plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
        for ax, g in zip(axes.flat, groups):
            for m in methods:
                s = table[m][g]
                ax.errorbar(s["imbalance"][0], s["cut_ratio"][0], xerr=s["imbalance"][1],
                            yerr=s["cut_ratio"][1], fmt="o", color=COLORS[m], label=NAMES[m], ms=5)
            for wv, d in sweep.items():
                if g in d:
                    ax.plot(d[g]["imbalance"][0], d[g]["cut_ratio"][0], "*", color="C0", ms=11)
                    ax.annotate(f"w={wv}", (d[g]["imbalance"][0], d[g]["cut_ratio"][0]),
                                fontsize=7, xytext=(4, 4), textcoords="offset points")
            ax.set_title(g)
            ax.set_xlabel("Imbalance")
            ax.set_ylabel("Cut ratio")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
        fig.suptitle("Trade-off: cut ratio vs imbalance (stars = GNN+RL reward-weight sweep)")
        fig.tight_layout(rect=(0, 0.08, 1, 0.96))
        fig.savefig(os.path.join(args.out, "tradeoff.png"), dpi=130)
        plt.close(fig)

        if main_paths:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for path in main_paths:
                with open(path) as f:
                    r = json.load(f)
                y = [e["train_cut_ratio"] for e in r["log"]]
                k_ = max(1, len(y) // 30)
                ys = np.convolve(y, np.ones(k_) / k_, mode="valid")
                if r["seed"] == 0:
                    ax.plot(ys, color=COLORS[r["variant"]], alpha=0.8, label=NAMES[r["variant"]])
                else:
                    ax.plot(ys, color=COLORS[r["variant"]], alpha=0.25)
            ax.set_xlabel("Training iteration (smoothed)")
            ax.set_ylabel("Training cut ratio")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, "training_curves.png"), dpi=130)
            plt.close(fig)
    except ImportError:
        print("matplotlib not installed; skipping plots")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--results", default="../results")
    p.add_argument("--out", default="../results")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
