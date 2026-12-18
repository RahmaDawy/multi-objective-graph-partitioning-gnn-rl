"""Build the README figures (figures/headline.png, figures/per_graph_heatmap.png) from
results/summary.csv and results/contribution.csv.

    python src/make_figures.py
"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)
GROUPS = ["synthetic_100", "synthetic_200", "synthetic_300", "karate", "les_miserables",
          "davis_women", "snap_email_eu_core"]
GLABEL = ["Synthetic\n100", "Synthetic\n200", "Synthetic\n300", "Karate", "Les\nMisérables",
          "Davis\nWomen", "email-Eu-core\n(SNAP)"]

cut = {}
for r in csv.DictReader(open(os.path.join(RES, "summary.csv"))):
    cut.setdefault(r["method"], {})[r["group"]] = float(r["cut_ratio_mean"])
for r in csv.DictReader(open(os.path.join(RES, "contribution.csv"))):
    if r["part"] == "A":
        cut.setdefault("c:" + r["method"], {})[r["group"]] = float(r["cut_ratio_mean"])

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
GREY, BLUE, ORANGE = "#8a8a8a", "#257de0", "#f47230"
rows = [  # key, label, family
    ("random", "Random balanced", GREY),
    ("c:Sequential fill (BFS order, no learning)", "Sequential fill (no learning)", GREY),
    ("gat", "GAT + RL (A2C)", BLUE),
    ("mlp", "MLP + RL (no GNN)", BLUE),
    ("gnn_noctx", "GNN + RL, no context (ablation)", BLUE),
    ("gnn_ppo", "GNN + PPO", BLUE),
    ("gnn", "GNN + RL (A2C), proposed", BLUE),
    ("c:Imitation only (no RL)", "GNN, imitation of greedy (no RL)", ORANGE),
    ("gnn_dmon", "GNN, unsupervised (no RL)", ORANGE),
    ("greedy", "Greedy", GREY),
    ("greedy_refine", "Greedy + refinement", GREY),
]
plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT})

# ---- Figure 1: headline ranking (mean over the 7 test groups)
means = [np.mean([cut[k][g] for g in GROUPS]) for k, _, _ in rows]
fig, ax = plt.subplots(figsize=(8.6, 4.9))
y = np.arange(len(rows))[::-1]
ax.barh(y, means, height=0.72, color=[c for _, _, c in rows], edgecolor="white", linewidth=2)
fill = means[1]
ax.axvline(fill, color=TEXT2, lw=1, ls=(0, (3, 3)), zorder=0)
ax.text(fill + 0.005, len(rows) - 0.45, "sequential-fill level", color=TEXT2, fontsize=8.5, va="bottom")
for yi, m in zip(y, means):
    ax.text(m + 0.008, yi, f"{m:.3f}", va="center", fontsize=9, color=TEXT)
ax.set_yticks(y); ax.set_yticklabels([l for _, l, _ in rows])
ax.set_xlim(0, 0.85)
ax.set_xlabel("Cut ratio: fraction of edges cut, mean over 7 test groups (lower is better)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID); ax.tick_params(axis="y", length=0)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=GREY, label="No learning"), Patch(color=BLUE, label="RL agents"),
                   Patch(color=ORANGE, label="Learned, no RL")],
          loc="lower right", frameon=False, fontsize=9)
ax.set_title("Every RL agent lands at the level of a trivial fill rule; greedy + refinement wins",
             loc="left", fontsize=11, color=TEXT)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "headline.png"), dpi=160); plt.close(fig)

# ---- Figure 2: heatmap, every method x every test group
M = np.array([[cut[k][g] for g in GROUPS] for k, _, _ in rows])
fig, ax = plt.subplots(figsize=(10.2, 5.4))
im = ax.imshow(M, cmap="Blues", vmin=0.2, vmax=0.8, aspect="auto")
for i in range(M.shape[0]):
    best = M[:, :].min(axis=0)
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                color="white" if v > 0.55 else TEXT,
                fontweight="bold" if np.isclose(v, best[j]) else "normal")
ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels(GLABEL, fontsize=8.5)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _, l, _ in rows], fontsize=9)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5, len(GROUPS)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02); cb.set_label("Cut ratio (lower is better)")
cb.outline.set_visible(False)
ax.set_title("Cut ratio on every held-out test group (bold = best in its column; RL rows are means of 5 seeds)",
             loc="left", fontsize=10.5, color=TEXT)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "per_graph_heatmap.png"), dpi=160); plt.close(fig)
for (k, l, _), m in zip(rows, means): print(f"{l:40s} {m:.3f}")
