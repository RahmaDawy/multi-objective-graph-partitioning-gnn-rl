"""Two-way partitioning (k = 2) figure: figures/k2_comparison.png.

Reads results/k2/summary.csv and the per-seed PPO result files in results/k2/.
Shows, per test group, sequential fill (identical to greedy at k = 2, and to every A2C and MLP
agent), each PPO seed that ended below the fill level, and greedy + refinement.

    python src/make_k2_figure.py
"""
import csv
import json
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "k2")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)
GROUPS = ["synthetic_100", "synthetic_200", "synthetic_300", "karate", "les_miserables",
          "davis_women", "snap_email_eu_core"]
GLABEL = ["Synthetic\n100", "Synthetic\n200", "Synthetic\n300", "Karate", "Les\nMisérables",
          "Davis\nWomen", "email-Eu-core\n(SNAP)"]

cut = {}
for r in csv.DictReader(open(os.path.join(RES, "summary.csv"))):
    cut.setdefault(r["method"], {})[r["group"]] = float(r["cut_ratio_mean"])

fill = [cut["fill"][g] for g in GROUPS]
refine = [cut["greedy_refine"][g] for g in GROUPS]
fill_mean = st.mean(fill)
escaped = []  # PPO seeds whose mean over the groups is clearly below the fill level
for s in range(5):
    path = os.path.join(RES, f"gnn_ppo_seed{s}.json")
    if not os.path.exists(path):
        continue
    test = json.load(open(path))["test"]
    vals = [st.mean(x["cut_ratio"] for x in test[g]) for g in GROUPS]
    if st.mean(vals) < fill_mean - 0.01:
        escaped.append((s, vals))

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
series = [("Sequential fill = greedy (A2C and MLP agents score the same)", fill, "#b0b0b0")]
blues = ["#1f5fae", "#79aef0"]
for i, (s, vals) in enumerate(escaped):
    series.append((f"GNN + PPO, seed {s}", vals, blues[i % len(blues)]))
series.append(("Greedy + refinement", refine, "#5c6b7a"))

plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT, "ytick.color": TEXT2})
fig, ax = plt.subplots(figsize=(11, 4.4))
x = np.arange(len(GROUPS))
w = 0.8 / len(series)
for i, (label, vals, col) in enumerate(series):
    ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=label, color=col,
           edgecolor="white", linewidth=1.5)
ax.set_xticks(x)
ax.set_xticklabels(GLABEL, fontsize=9)
ax.set_ylabel("Cut ratio (lower is better)")
ax.set_ylim(0, 0.62)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color(GRID)
ax.spines["bottom"].set_color(GRID)
ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
ax.set_title("Two-way partitioning (k = 2): the PPO seeds that escaped the fill rule",
             loc="left", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "k2_comparison.png"), dpi=160)
print("escaped PPO seeds:", [s for s, _ in escaped])
for label, vals, _ in series:
    print(f"{label:55s} mean {st.mean(vals):.3f}  " + " ".join(f"{v:.3f}" for v in vals))
