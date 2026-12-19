"""Cross-platform version of run_all.sh (works in Windows PowerShell, macOS and Linux).

Usage:
    python run_all.py                       # everything: 80 training runs, then all reports
    python run_all.py --jobs 4              # use 4 CPU cores
    python run_all.py --jobs 1              # low memory (8 GB RAM or less)
    python run_all.py --part main           # only the main experiment and sweeps (55 runs)
    python run_all.py --part contribution   # only the contribution study (25 runs)
    python run_all.py --part k2             # only the two-way (k = 2) experiment (15 runs)

Same runs as run_all.sh, then the baselines, tables and plots.

Resuming: runs that already finished (complete result file, same settings) are skipped, so if
the run stops partway, run the same command again to continue. Add --fresh to rerun everything.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
_PRINT_LOCK = threading.Lock()


def say(msg):
    """Print one line at a time, so messages from parallel runs do not mix."""
    with _PRINT_LOCK:
        print(msg, flush=True)


CONTRIBUTION = ["gnn_nbr", "gnn_bc", "gnn_nbr_bc", "gnn_order_degree", "gnn_order_random"]


def build_contribution_jobs(seeds):
    return [(v, seed, "0.5", "0.05", os.path.join("results", "contribution"))
            for seed in range(seeds) for v in CONTRIBUTION]


K2_VARIANTS = ["gnn", "mlp", "gnn_ppo"]


def build_k2_jobs(seeds):
    """Two-way partitioning (k = 2): proposed agent, MLP agent and PPO agent, results/k2."""
    return [(v, seed, "0.5", "0.05", os.path.join("results", "k2"), "2")
            for seed in range(seeds) for v in K2_VARIANTS]


def build_jobs(seeds):
    jobs = []
    for seed in range(seeds):
        for v in ["gnn", "mlp", "gnn_noctx", "gat", "gnn_ppo"]:
            jobs.append((v, seed, "0.5", "0.05", os.path.join("results")))
        for w in ["0.0", "2.0", "5.0"]:
            jobs.append(("gnn", seed, w, "0.05", os.path.join("results", f"sweep_wbal_{w}")))
        for e in ["0.0", "0.10", "0.20"]:
            jobs.append(("gnn", seed, "0.5", e, os.path.join("results", f"sweep_eps_{e}")))
    return jobs


def finished(job, iters):
    """True if this run already finished with the same settings (its result file is complete)."""
    variant, seed, wbal, eps, out = job[:5]
    k = int(job[5]) if len(job) > 5 else 4
    path = os.path.join(out, f"{variant}_seed{seed}.json")
    try:
        with open(path) as f:
            a = json.load(f)["args"]
        return (int(a["iters"]) == iters and abs(float(a["w_bal"]) - float(wbal)) < 1e-9
                and abs(float(a["eps"]) - float(eps)) < 1e-9 and int(a.get("k", 4)) == k)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_one(job, iters, env, fresh=False):
    variant, seed, wbal, eps, out = job[:5]
    k = job[5] if len(job) > 5 else "4"
    tag = f" k {k}" if k != "4" else ""
    if not fresh and finished(job, iters):
        say(f"skipped (already finished): {variant} seed {seed} w_bal {wbal} eps {eps}{tag}")
        return 0
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, f"log_{variant}_seed{seed}.txt")
    cmd = [sys.executable, os.path.join("src", "train.py"), "--config", "config.json",
           "--variant", variant, "--seed", str(seed), "--w_bal", wbal, "--eps", eps,
           "--iters", str(iters), "--out", out, "--k", k]
    with open(log, "w") as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    status = "done" if code == 0 else f"FAILED (see {log})"
    say(f"{status}: {variant} seed {seed} w_bal {wbal} eps {eps}{tag}")
    return code


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=2, help="parallel training runs (at most your CPU cores)")
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--fresh", action="store_true",
                   help="rerun every training run, even ones that already finished")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--part", choices=["all", "main", "contribution", "k2"], default="all")
    p.add_argument("--skip-snap", action="store_true",
                   help="run without the SNAP email-Eu-core test graph (not recommended)")
    args = p.parse_args()

    os.chdir(ROOT)
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from graphs import snap_path
    if snap_path() is None and not args.skip_snap:
        print("The SNAP email-Eu-core test graph is missing.\n"
              "Easiest: run  python src/download_data.py  and then this command again.\n"
              "Or by hand:\n"
              "  1. Download email-Eu-core.txt.gz from https://snap.stanford.edu/data/email-Eu-core.html\n"
              "  2. Put it in the folder data/raw/ (create the folder if needed)\n"
              "  3. Run this command again\n"
              "To run without it anyway, add --skip-snap.")
        sys.exit(1)
    print("SNAP email-Eu-core:", snap_path() or "skipped", flush=True)
    os.makedirs("results", exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    jobs = []
    if args.part in ("all", "main"):
        jobs += build_jobs(args.seeds)
    if args.part in ("all", "contribution"):
        jobs += build_contribution_jobs(args.seeds)
    if args.part in ("all", "k2"):
        jobs += build_k2_jobs(args.seeds)
    print(f"Training runs: {len(jobs)} (iters={args.iters}, seeds={args.seeds}, jobs={args.jobs})", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        codes = list(pool.map(lambda j: run_one(j, args.iters, env, args.fresh), jobs))
    failed = sum(c != 0 for c in codes)
    print(f"Training finished: {len(jobs) - failed} succeeded, {failed} failed.", flush=True)

    if args.part in ("all", "main"):
        subprocess.call([sys.executable, os.path.join("src", "evaluate.py"), "--results", "results",
                         "--out", "results", "--seeds", str(args.seeds)], env=env)
        subprocess.call([sys.executable, os.path.join("src", "eps_sweep_report.py"), "--results",
                         "results", "--out", "results", "--seeds", str(args.seeds)], env=env)
    if args.part in ("all", "contribution"):
        subprocess.call([sys.executable, os.path.join("src", "contribution_report.py"), "--results",
                         "results", "--out", "results"], env=env)
    if args.part in ("all", "k2"):
        k2 = os.path.join("results", "k2")
        subprocess.call([sys.executable, os.path.join("src", "evaluate.py"), "--k", "2", "--results", k2,
                         "--out", k2, "--seeds", str(args.seeds)], env=env)
        subprocess.call([sys.executable, os.path.join("src", "ari_report.py"), "--k", "2",
                         "--results", k2, "--seeds", str(args.seeds)], env=env)
    print("Done. Tables: results/summary.md, results/eps_sweep.md, results/contribution.md, "
          "results/k2/summary.md, results/k2/ari.md. Plots: results/*.png, results/k2/*.png")


if __name__ == "__main__":
    main()
