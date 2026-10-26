#!/bin/bash
# 500-episode evaluation of the final policy (last.pt) of every Pong run, plus the required plots.
# One array task per line of pong_configs.txt; run after training has finished:
#   cd <repo root> && sbatch --array=1-14 slurm/pong_eval.sh
#SBATCH -A p30845
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -J pong_eval
#SBATCH -o logs/pong_eval_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="${PYTHON:-$HOME/mlds_hw1/env/bin/python}"
[ -x "$PY" ] || { echo "no python at $PY"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

read -r BASELINE LR SEED < <(sed -n "${SLURM_ARRAY_TASK_ID}p" slurm/pong_configs.txt)
RUN="results/pong/${BASELINE}_lr${LR}_s${SEED}"
[ -f "$RUN/last.pt" ] || { echo "no checkpoint in $RUN"; exit 1; }
PART=$([ "$BASELINE" = none ] && echo "Part 1, no baseline" || echo "Part 2, learned V(s) baseline")
echo "node $(hostname) task $SLURM_ARRAY_TASK_ID -> $RUN"

"$PY" -W ignore pg/evaluate_pong.py --ckpt "$RUN/last.pt" --episodes 500 --n-envs 16
"$PY" -W ignore pg/plot_results.py --run "$RUN" --title "Pong-v5 ($PART, lr $LR, seed $SEED)"
