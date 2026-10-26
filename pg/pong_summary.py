"""Summary of all Pong runs for the report (run after slurm/pong_eval.sh).

    python pg/pong_summary.py --root results/pong

-> results/pong/summary/pong_summary.json   per-run table: training length, final / best 100-episode
                                             average, final entropy, 500-episode evaluation mean / std /
                                             fraction of games won
-> results/pong/summary/part1_vs_part2.png  learning curves of both parts at the headline learning rate
-> results/pong/summary/eval_hist_grid.png  500-episode evaluation histograms, both parts, both seeds

Headline learning rate (rule fixed in advance): among the main-sweep learning rates (both parts x 2 seeds,
same 7.5 h budget), the one with the highest mean final 100-episode average. Both seeds of both parts are shown, so no seed is selected.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_results import moving_average


def load_run(d):
    lines = open(os.path.join(d, "episodes.csv")).read().splitlines()[1:]
    data = np.array([[float(x) for x in l.split(",")] for l in lines if l.count(",") == 4])
    ent = []
    for l in open(os.path.join(d, "updates.jsonl")):
        try:
            ent.append(json.loads(l)["entropy"])
        except ValueError:  # torn last line while training is still writing
            pass
    cfg = json.load(open(os.path.join(d, "config.json")))
    ev_f = os.path.join(d, "eval_last.npy")
    ev = np.load(ev_f) if os.path.exists(ev_f) else None
    return cfg, data, ent, ev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/pong")
    args = p.parse_args()
    out = os.path.join(args.root, "summary")
    os.makedirs(out, exist_ok=True)

    runs, table = {}, {}
    for d in sorted(glob.glob(os.path.join(args.root, "*_lr*_s*"))):
        if not os.path.exists(os.path.join(d, "updates.jsonl")):
            continue
        cfg, data, ent, ev = load_run(d)
        if len(data) < 100 or not ent:
            continue
        name = os.path.basename(d)
        ma = moving_average(data[:, 2])
        runs[name] = (cfg, data, ma, ev)
        row = {"baseline": cfg["baseline"], "lr": cfg["lr"], "seed": cfg["seed"], "episodes": len(data),
               "updates": len(ent), "hours": round(float(data[-1, 4]) / 3600, 2),
               "final_ma100": round(float(ma[-1]), 2), "best_ma100": round(float(ma[99:].max()), 2),
               "first_episode_ma100_gt_0": next((int(i + 1) for i in range(99, len(ma)) if ma[i] > 0), None),
               "final_entropy": round(float(np.mean(ent[-10:])), 3), "min_entropy": round(float(np.min(ent)), 3)}
        if ev is not None:
            row.update(eval_episodes=len(ev), eval_mean=round(float(ev.mean()), 2), eval_std=round(float(ev.std()), 2),
                       eval_frac_won=round(float(np.mean(ev > 0)), 3), eval_frac_21_0=round(float(np.mean(ev == 21)), 3))
        table[name] = row

    by_lr = {}
    for r in table.values():
        by_lr.setdefault(r["lr"], []).append(r["final_ma100"])
    # only the main sweep (both parts x 2 seeds, same budget) is eligible; the lr 0.01 runs are shorter
    eligible = [lr for lr in by_lr if len(by_lr[lr]) >= 4]
    print("runs per lr:", {lr: len(v) for lr, v in by_lr.items()})
    assert all(len(by_lr[lr]) == 4 for lr in eligible), "a main-sweep lr is missing runs"
    headline_lr = max(eligible, key=lambda lr: np.mean(by_lr[lr]))
    summary = {"headline_lr_rule": "highest mean final ma100 over the 4 runs (2 parts x 2 seeds) of each main-sweep lr",
               "headline_lr": headline_lr,
               "mean_final_ma100_by_lr": {str(k): round(float(np.mean(v)), 2) if k in eligible else
                                          f"{np.mean(v):.2f} (not eligible: {len(v)} runs, shorter budget)"
                                          for k, v in by_lr.items()},
               "runs": table}
    with open(os.path.join(out, "pong_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in table.items():
        print(f"{k:18s} {v}")
    print("headline lr:", headline_lr, summary["mean_final_ma100_by_lr"])

    head = {k: v for k, v in runs.items() if v[0]["lr"] == headline_lr}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k, (cfg, data, ma, _) in sorted(head.items()):
        i = 0 if cfg["baseline"] == "none" else 1
        label = ("Part 1: no baseline" if i == 0 else "Part 2: learned V(s) baseline") + f", seed {cfg['seed']}"
        ax.plot(data[:, 0], data[:, 2], color=f"C{i}", lw=0.3, alpha=0.15)
        ax.plot(data[:, 0], ma, color=f"C{i}", ls=["-", "--"][cfg["seed"] % 2], lw=2, label=label)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("training episode"); ax.set_ylabel("episode reward (faint) and 100-episode moving average")
    n_envs = next(iter(head.values()))[0]["n_envs"]
    ax.set_title(f"Pong-v5, Adam lr {headline_lr}: Part 1 vs Part 2 ({n_envs} episodes per update)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "part1_vs_part2.png"), dpi=150); plt.close(fig)

    with_eval = {k: v for k, v in head.items() if v[3] is not None}
    if with_eval:
        keys = sorted(with_eval, key=lambda k: (with_eval[k][0]["baseline"] != "none", with_eval[k][0]["seed"]))
        fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.8), sharey=True)
        for ax, k in zip(np.atleast_1d(axes), keys):
            cfg, _, _, ev = with_eval[k]
            ax.hist(ev, bins=np.arange(-21.5, 22.5), edgecolor="black",
                    color="C0" if cfg["baseline"] == "none" else "C1", alpha=0.85)
            part = "Part 1 (no baseline)" if cfg["baseline"] == "none" else "Part 2 (V(s) baseline)"
            ax.set_title(f"{part}, seed {cfg['seed']}\nmean {ev.mean():.2f}, std {ev.std():.2f}", fontsize=9)
            ax.set_xlabel("episode reward (points won − lost)")
        np.atleast_1d(axes)[0].set_ylabel(f"games (of {len(ev)})")
        fig.suptitle(f"Pong-v5, lr {headline_lr}: 500-episode evaluation of the final policy")
        fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(os.path.join(out, "eval_hist_grid.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
