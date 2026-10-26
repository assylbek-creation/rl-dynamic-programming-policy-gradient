"""Plots required by the assignment for a policy-gradient run.

    python pg/plot_results.py --run results/pong/none_lr1e-3_s0 --title "Pong, no baseline"
      -> training_curve.png  (episode reward + 100-episode moving average)
      -> eval_hist_<tag>.png (histogram of the 500 evaluation rewards, mean and std in the title)
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def moving_average(x, w=100):
    """Trailing mean over the last min(w, t+1) episodes, so the curve starts at episode 1."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(0, idx - w)
    return (c[idx] - c[lo]) / (idx - lo)


def make_plots(run, title=""):
    data = np.loadtxt(os.path.join(run, "episodes.csv"), delimiter=",", skiprows=1, ndmin=2)
    ep, ret = data[:, 0], data[:, 2]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ep, ret, lw=0.6, alpha=0.45, label="episode reward")
    ax.plot(ep, moving_average(ret), lw=2, label="moving average (100 episodes)")
    ax.set_xlabel("training episode")
    ax.set_ylabel("episode reward")
    ax.set_title(f"{title}\ntraining reward", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(run, "training_curve.png"), dpi=150)
    plt.close(fig)

    for f in glob.glob(os.path.join(run, "eval_*.npy")):
        if f.endswith("_len.npy"):  # episode lengths, not rewards
            continue
        tag = os.path.basename(f)[5:-4]
        r = np.load(f)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        bins = np.arange(r.min() - 0.5, r.max() + 1.5) if np.allclose(r, np.round(r)) and np.ptp(r) <= 60 else 30
        ax.hist(r, bins=bins, edgecolor="black", alpha=0.8)
        ax.axvline(r.mean(), color="k", ls="--", label=f"mean = {r.mean():.2f}")
        ax.set_xlabel("episode reward")
        ax.set_ylabel("number of episodes")
        ax.set_title(f"{title}\n{len(r)} evaluation episodes ({tag}): mean = {r.mean():.2f}, std = {r.std():.2f}",
                     fontsize=10)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(run, f"eval_hist_{tag}.png"), dpi=150)
        plt.close(fig)
        print(json.dumps({"run": run, "tag": tag, "mean": float(r.mean()), "std": float(r.std())}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--title", default="")
    args = p.parse_args()
    make_plots(args.run, args.title)


if __name__ == "__main__":
    main()
