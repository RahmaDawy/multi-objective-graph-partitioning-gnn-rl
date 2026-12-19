#!/usr/bin/env bash
# Reproduce every number in the README. Run from anywhere: bash run_all.sh
#
# Experiments (each RL run uses 5 seeds):
#   1. Main comparison, w_bal = 0.5, eps = 0.05:
#        GNN+RL (proposed, GraphSAGE + A2C), GAT+RL (alternative encoder),
#        GNN+PPO (alternative RL algorithm),
#        RL with MLP (no GNN), GNN+RL without context (ablation)
#   2. Reward-weight sensitivity (proposed GNN+RL): w_bal = 0.0, 2.0, 5.0
#   3. Imbalance-tolerance sensitivity (proposed GNN+RL): eps = 0.0, 0.10, 0.20
#   4. Baselines (random, greedy, greedy + refinement, unsupervised GNN) and all tables and plots
#   5. Tolerance sweep table (eps_sweep.md), with baselines at each eps
#   6. Contribution study (results/contribution/): neighbour fractions, imitation warm start,
#      both, degree order, random order; then contribution.md
#   Finished runs are skipped, so rerunning continues where it stopped. FRESH=1 reruns everything.
#   To run only one part: PART=main, PART=contribution or PART=k2 (two-way experiment), e.g. PART=k2 bash run_all.sh
#
# Settings come from config.json. Command-line options override them.
# Parallel jobs: JOBS=2 by default. Set JOBS to your number of CPU cores (max useful: cores).
#   e.g. JOBS=4 bash run_all.sh
# Optional arguments: bash run_all.sh [ITERS] [SEEDS]   (defaults: 400 iterations, 5 seeds)
set -uo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
ITERS=${1:-400}
SEEDS=${2:-5}
JOBS=${JOBS:-2}
PART=${PART:-all}
export OMP_NUM_THREADS=1
mkdir -p results
if [ ! -f data/raw/email-Eu-core.txt.gz ] && [ ! -f data/raw/email-Eu-core.txt ] && [ "${SKIP_SNAP:-0}" != "1" ]; then
  echo "The SNAP email-Eu-core test graph is missing."
  echo "  Download email-Eu-core.txt.gz from https://snap.stanford.edu/data/email-Eu-core.html"
  echo "  and put it in data/raw/. To run without it anyway: SKIP_SNAP=1 bash run_all.sh"
  exit 1
fi

jobs=()
for seed in $(seq 0 $((SEEDS - 1))); do
  if [ "$PART" = "all" ] || [ "$PART" = "contribution" ]; then
    for v in gnn_nbr gnn_bc gnn_nbr_bc gnn_order_degree gnn_order_random; do
      jobs+=("$v $seed 0.5 0.05 results/contribution")
    done
  fi
  if [ "$PART" = "all" ] || [ "$PART" = "k2" ]; then
    for v in gnn mlp gnn_ppo; do
      jobs+=("$v $seed 0.5 0.05 results/k2 2")
    done
  fi
  [ "$PART" = "contribution" ] && continue
  [ "$PART" = "k2" ] && continue
  # variant  seed  w_bal  eps  output-dir
  for v in gnn mlp gnn_noctx gat gnn_ppo; do
    jobs+=("$v $seed 0.5 0.05 results")
  done
  for w in 0.0 2.0 5.0; do
    jobs+=("gnn $seed $w 0.05 results/sweep_wbal_$w")
  done
  for e in 0.0 0.10 0.20; do
    jobs+=("gnn $seed 0.5 $e results/sweep_eps_$e")
  done
done

echo "Training runs: ${#jobs[@]} (ITERS=$ITERS, SEEDS=$SEEDS, JOBS=$JOBS)"
printf '%s\n' "${jobs[@]}" | xargs -P "$JOBS" -L 1 bash -c '
  variant=$0; seed=$1; wbal=$2; eps=$3; out=$4; k=${5:-4}
  mkdir -p "$out"
  if [ "${FRESH:-0}" != "1" ] && python3 -c "import json,sys; a=json.load(open(sys.argv[1]))[\"args\"]; sys.exit(0 if (int(a[\"iters\"])==int(sys.argv[2]) and abs(float(a[\"w_bal\"])-float(sys.argv[3]))<1e-9 and abs(float(a[\"eps\"])-float(sys.argv[4]))<1e-9 and int(a.get(\"k\",4))==int(sys.argv[5])) else 1)" "$out/${variant}_seed${seed}.json" "'"$ITERS"'" "$wbal" "$eps" "$k" 2>/dev/null; then
    echo "skipped (already finished): $variant seed $seed w_bal $wbal eps $eps"; exit 0
  fi
  python3 src/train.py --config config.json --variant "$variant" --seed "$seed" \
    --w_bal "$wbal" --eps "$eps" --iters "'"$ITERS"'" --out "$out" --k "$k" \
    > "$out/log_${variant}_seed${seed}.txt" 2>&1 \
    || echo "FAILED: $variant seed $seed w_bal $wbal eps $eps (see $out/log_${variant}_seed${seed}.txt)"
'

if [ "$PART" = "all" ] || [ "$PART" = "main" ]; then
  python3 src/evaluate.py --results results --out results --seeds "$SEEDS"
  python3 src/eps_sweep_report.py --results results --out results --seeds "$SEEDS"
fi
if [ "$PART" = "all" ] || [ "$PART" = "contribution" ]; then
  python3 src/contribution_report.py --results results --out results
fi
if [ "$PART" = "all" ] || [ "$PART" = "k2" ]; then
  python3 src/evaluate.py --k 2 --results results/k2 --out results/k2 --seeds "$SEEDS"
  python3 src/ari_report.py --k 2 --results results/k2 --seeds "$SEEDS"
fi
echo "Done. Tables in results/ and results/k2/. Plots: results/*.png, results/k2/*.png"
