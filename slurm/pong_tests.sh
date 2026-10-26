#!/bin/bash
# Pong validation tests (pg/pong_tests.py) on Quest.
#   cd <repo root> && sbatch slurm/pong_tests.sh results/pong/none_lr1e-3_s1 results/pong/value_lr1e-3_s1 [last.pt]
#SBATCH -A p30845
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -J pong_tests
#SBATCH -o logs/pong_tests_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="${PYTHON:-$HOME/mlds_hw1/env/bin/python}"
[ -x "$PY" ] || { echo "no python at $PY"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -W ignore pg/pong_tests.py --run-none "$1" --run-value "$2" --ckpt "${3:-last.pt}" --out results/pong/tests
