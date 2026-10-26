#!/bin/bash
# Pong REINFORCE sweep on Quest. One array task = one training run = one line of pong_configs.txt.
#   cd <repo root> && sbatch slurm/pong_train.sh
# logs/ must exist before sbatch (it is in the repo as logs/.gitkeep). Python env: $PYTHON,
# default ~/mlds_hw1/env (torch CPU, gymnasium[atari], ale-py, numpy, matplotlib).
# A task that hits the time limit can be resubmitted: pong.py resumes from last.pt.
# Extra runs, e.g. the lr 0.01 lines 13-14 with a shorter budget:
#   sbatch --array=13-14 -t 03:00:00 --export=ALL,MAX_HOURS=2.5 slurm/pong_train.sh
#SBATCH -A p30845
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -J pong_pg
#SBATCH --array=1-12
#SBATCH -o logs/pong_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="${PYTHON:-$HOME/mlds_hw1/env/bin/python}"
[ -x "$PY" ] || { echo "no python at $PY"; exit 1; }
# One BLAS thread per env worker; the learner sets its own thread count (--torch-threads).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

read -r BASELINE LR SEED < <(sed -n "${SLURM_ARRAY_TASK_ID}p" slurm/pong_configs.txt)
OUT="results/pong/${BASELINE}_lr${LR}_s${SEED}"
echo "node $(hostname) task $SLURM_ARRAY_TASK_ID -> $OUT"

# 16 env worker processes + the learner process (4 torch threads) on 20 cores.
"$PY" pg/pong.py --baseline "$BASELINE" --lr "$LR" --seed "$SEED" \
    --n-envs 16 --torch-threads 4 --max-hours "${MAX_HOURS:-7.5}" --out "$OUT"
