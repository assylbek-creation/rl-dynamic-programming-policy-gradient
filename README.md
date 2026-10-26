# MLDS 490 — Assignment 1: Value/Policy Iteration and Policy Gradient

All commands are run from the repository root.

## Setup

```bash
python3 -m venv env && source env/bin/activate
pip install -r requirements.txt
```

Python 3.12. CPU is enough: the networks are tiny and Pong is limited by the Atari emulator and the learner
process, not by the GPU (`scripts/bench_pong_throughput.py` measures the rollout throughput).

## 1. Shuttle dispatching (enumeration, value iteration, policy iteration)

```bash
python shuttle/run_shuttle.py   # solves the MDP, plots -> results/shuttle/{a,b,c}_*.png   (~1 s)
python shuttle/validate.py      # validation experiments T1–T14 -> results/shuttle/validation.json (~1 min)
```

## 2. Policy gradient on CartPole-v1 (Part 1: no baseline, Part 2: learned V(s) baseline)

One run (training, 500-episode evaluation of the final policy, plots in the output folder):

```bash
python pg/cartpole.py --baseline none  --lr 0.001 --episodes 5000 --seed 1 --out results/cartpole/main/part1_none_s1
python pg/cartpole.py --baseline value --lr 0.001 --lr-value 0.001 --episodes 5000 --seed 3 --out results/cartpole/main/part2_value_s3
```

All runs used in the report (80 runs, ~8 min with 10 parallel processes) are listed in
`scripts/cartpole_jobs.txt` (`<out dir> <arguments>` per line):

```bash
xargs -P 10 -L 1 sh -c 'out=$0; python pg/cartpole.py "$@" --out $out' < scripts/cartpole_jobs.txt
python pg/cartpole_tests.py     # validation V1–V8 -> results/cartpole/tests/   (~3 min)
```

Useful flags: `--baseline {none,value,mean}`, `--discount-from-start` (γ^t weighting, the exact lab
pseudo-loss), `--bootstrap-truncation` (value baseline only: bootstrap V(s_T) at the 500-step limit).

## 3. Policy gradient on Pong-v5 (ALE/Pong-v5, actions RIGHT/LEFT only)

```bash
python pg/check_pong.py         # preprocessing / action mapping / return checks (~10 s)
python pg/pong.py --baseline none  --lr 1e-3 --seed 0 --out results/pong/none_lr1e-3_s0    # Part 1
python pg/pong.py --baseline value --lr 1e-3 --seed 0 --out results/pong/value_lr1e-3_s0   # Part 2
python pg/evaluate_pong.py --ckpt results/pong/value_lr1e-3_s0/last.pt --episodes 500
python pg/plot_results.py --run results/pong/value_lr1e-3_s0 --title "Pong, value baseline"
```

`pong.py` uses 16 parallel environments (one gradient step per 16 episodes), checkpoints every 10
rounds and resumes automatically from `last.pt`. The 12-run sweep in the report ran on the Quest
cluster (Northwestern) as a Slurm array, 20 CPU cores per run:

```bash
mkdir -p logs && sbatch slurm/pong_train.sh      # lines of slurm/pong_configs.txt: baseline lr seed
```

## Layout

```
shuttle/   mdp.py (model + solvers), run_shuttle.py, validate.py
pg/        reinforce.py (shared REINFORCE pieces), cartpole.py, cartpole_tests.py,
           pong.py, evaluate_pong.py, check_pong.py, plot_results.py
slurm/     Quest job scripts
results/   all numbers and figures used in the report
report/    report sources
```
