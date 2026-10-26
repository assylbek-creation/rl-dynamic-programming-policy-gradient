"""Validation experiments for Pong (run on the cluster after / during training).

    python pg/pong_tests.py --run-none results/pong/none_lr1e-3_s1 --run-value results/pong/value_lr1e-3_s1

P1 reference    uniform random RIGHT/LEFT policy (what "no learning" looks like)
P2 stochasticity sampled vs greedy (argmax) policy; the same with sticky actions switched off
                (repeat_action_probability = 0). Greedy + no sticky actions is fully deterministic: every
                seed replays the same game, so it is reported as one episode
P3 point reset  on real episodes: with the discount restarted at every point, sign(G_t) must equal the sign
                of the next point and |G_t| <= 1 for every step
P4 trace        first 10 steps and the steps around the first point: pixels in the frame difference,
                pi(RIGHT|s), action, reward, G_t, V(s_t), A_t
P5 variance     per-episode gradient variance with no baseline, a constant baseline and the learned V(s),
                on the Part 2 policy (unbiasedness of the same advantage code is shown on CartPole, V1/V2);
                R^2 of V(s) on the returns; and the effect of switching off the reset at points
                (prediction: larger |G_t| and a larger gradient variance)
P6 training     summary of all runs in results/pong (final / best 100-episode average, entropy, first
                episode with a positive average) and learning curves by learning rate and baseline
"""
import argparse
import glob
import json
import os

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from plot_results import moving_average
from pong import ACTIONS, ENV_ID, OBS_DIM, _preprocess_wrapper, make_vec_env, play_round
from reinforce import MLP, discounted_returns, make_advantages

results = {}


def report(name, ok, **info):
    results[name] = {"pass": None if ok is None else bool(ok), **info}
    tag = "INFO" if ok is None else ("PASS" if ok else "FAIL")
    print(f"[{tag}] {name}: " + ", ".join(f"{k}={v}" for k, v in info.items()), flush=True)


class RandomPolicy(torch.nn.Module):
    def forward(self, x):
        return torch.zeros(len(x), 2)


def load(run_dir, ckpt="last.pt"):
    ck = torch.load(os.path.join(run_dir, ckpt), weights_only=False)
    hidden = ck["policy"]["net.0.weight"].shape[0]
    policy = MLP(OBS_DIM, hidden, 2); policy.load_state_dict(ck["policy"]); policy.eval()
    value = None
    if ck.get("value") is not None:
        value = MLP(OBS_DIM, hidden, 1); value.load_state_dict(ck["value"]); value.eval()
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    return policy, value, cfg, ck["state"]


def collect(venv, policy, n, seed, store=False, greedy=False):
    eps, r = [], 0
    while len(eps) < n:
        eps += play_round(venv, policy, seed=seed + r * venv.num_envs, store=store, greedy=greedy)
        r += 1
    return eps[:n]


def stats(eps):
    R = np.array([e["rewards"].sum() for e in eps])
    return {"episodes": len(R), "mean": round(float(R.mean()), 2), "std": round(float(R.std()), 2),
            "mean_length": round(float(np.mean([len(e["rewards"]) for e in eps])), 0)}


def p1_p2(venv, policy, n):
    rnd = stats(collect(venv, RandomPolicy(), n, seed=100_000_000))
    report("P1_random_policy_reference", None, **rnd)
    sampled = stats(collect(venv, policy, n, seed=110_000_000))
    greedy = stats(collect(venv, policy, n, seed=110_000_000, greedy=True))
    nosticky_env = gym.make_vec(ENV_ID, num_envs=venv.num_envs, vectorization_mode="async",
                                wrappers=[_preprocess_wrapper], vector_kwargs={"context": "forkserver"},
                                repeat_action_probability=0.0)
    sampled_ns = stats(collect(nosticky_env, policy, n, seed=110_000_000))
    det = collect(nosticky_env, policy, 2, seed=110_000_000, greedy=True)
    nosticky_env.close()
    identical = len(det[0]["rewards"]) == len(det[1]["rewards"]) and np.array_equal(det[0]["rewards"], det[1]["rewards"])
    greedy_ns = {"episodes": 1, "return": float(det[0]["rewards"].sum()), "length": len(det[0]["rewards"]),
                 "different_seeds_replay_identical_game": bool(identical)}
    tol = 2 * np.sqrt(sampled["std"] ** 2 + greedy["std"] ** 2) / np.sqrt(n)
    ok = sampled["mean"] > rnd["mean"] and greedy["mean"] >= sampled["mean"] - tol
    report("P2_stochasticity", ok, sampled=sampled, greedy=greedy, sampled_no_sticky_actions=sampled_ns,
           greedy_no_sticky_actions=greedy_ns,
           hypothesis="greedy >= sampled - 2 SE; removing environment randomness should not hurt")


def p3_point_reset(eps, gamma):
    n_steps, bad_sign, too_big, points, trailing, non_unit = 0, 0, 0, 0, 0, 0
    for e in eps:
        r = e["rewards"]
        G = discounted_returns(r, gamma, reset_on_nonzero=True)
        nxt = np.zeros_like(r)  # sign of the next point at or after t
        cur = 0.0
        for t in reversed(range(len(r))):
            if r[t] != 0:
                cur = np.sign(r[t])
            nxt[t] = cur
        scored = nxt != 0  # steps after the last point (none in a finished game) have no target
        bad_sign += int(np.sum(np.sign(G[scored]) != nxt[scored]))
        too_big += int(np.sum(np.abs(G) > 1 + 1e-6))
        n_steps += len(r); points += int(np.sum(r != 0))
        trailing += int(np.sum(nxt == 0))  # steps after the last point: 0 if every game ends on a point
        non_unit += int(np.sum((r != 0) & (np.abs(r) != 1)))
    report("P3_point_reset", bad_sign == 0 and too_big == 0 and non_unit == 0, episodes=len(eps), steps=n_steps,
           points=points, steps_with_wrong_sign=bad_sign, steps_with_abs_G_above_1=too_big,
           trailing_steps_after_last_point=trailing, rewards_not_plus_minus_1=non_unit)


def p4_trace(ep, policy, value, gamma):
    X = torch.from_numpy(ep["x"].astype(np.float32))
    with torch.no_grad():
        P = F.softmax(policy(X), -1)[:, 0].numpy()  # output 0 = RIGHT
        V = value(X).squeeze(-1).numpy() if value is not None else np.full(len(X), np.nan)
    r = ep["rewards"]
    G = discounted_returns(r, gamma, reset_on_nonzero=True)
    first_point = int(np.flatnonzero(r)[0])
    def row(t):
        return {"t": t, ("pixels_on_first_frame" if t == 0 else "pixels_changed"): int(np.count_nonzero(ep["x"][t])), "pi(RIGHT|s)": round(float(P[t]), 3),
                "action": ["RIGHT", "LEFT"][int(ep["a"][t])], "reward": float(r[t]), "G_t": round(float(G[t]), 3),
                "V(s_t)": round(float(V[t]), 3), "A_t": round(float(G[t] - V[t]), 3)}
    steps = [row(t) for t in range(10)]
    around = [row(t) for t in range(max(0, first_point - 3), min(len(r), first_point + 3))]
    results["P4_trace"] = {"first_10_steps": steps, "around_first_point": around, "first_point_step": first_point}
    print(f"P4 trace (first point at step {first_point}):")
    for x in steps + [{"...": "..."}] + around:
        print("   ", x)


def p5_variance(eps, policy, value, gamma):
    params = list(policy.parameters())
    held = np.concatenate([discounted_returns(e["rewards"], gamma, reset_on_nonzero=True) for e in eps[: len(eps) // 4]])
    const_b = float(held.mean())  # estimated on the first quarter, applied to the rest
    use = eps[len(eps) // 4:]
    kinds = ("none", "constant", "learned_V", "none_no_point_reset")
    s1 = {k: None for k in kinds}; s2 = {k: None for k in kinds}
    sq_err, sq_dev, all_G, absG = 0.0, [], [], {"reset": [], "no_reset": []}
    for e in use:
        X = torch.from_numpy(e["x"].astype(np.float32)); A = torch.from_numpy(e["a"])
        G = torch.from_numpy(discounted_returns(e["rewards"], gamma, reset_on_nonzero=True))
        G_nr = torch.from_numpy(discounted_returns(e["rewards"], gamma, reset_on_nonzero=False))
        logp = F.log_softmax(policy(X), -1).gather(1, A[:, None]).squeeze(1)
        with torch.no_grad():
            V = value(X).squeeze(-1)
        sq_err += float(((V - G) ** 2).sum()); all_G.append(G.numpy())
        absG["reset"].append(float(G.abs().mean())); absG["no_reset"].append(float(G_nr.abs().mean()))
        advs = (make_advantages(G, "none"), G - const_b, make_advantages(G, "value", V), make_advantages(G_nr, "none"))
        for i, (k, adv) in enumerate(zip(kinds, advs)):
            g = torch.autograd.grad((logp * adv).sum(), params, retain_graph=i < len(kinds) - 1)
            g = torch.cat([x.reshape(-1) for x in g]).double()
            s1[k] = g if s1[k] is None else s1[k] + g
            s2[k] = g * g if s2[k] is None else s2[k] + g * g
    M = len(use)
    var = {k: float(((s2[k] - s1[k] ** 2 / M) / (M - 1)).sum()) for k in kinds}
    out = {k: {"total_variance": round(var[k], 1), "ratio_vs_none": round(var[k] / var["none"], 4)} for k in kinds}
    Gc = np.concatenate(all_G)
    r2 = 1 - sq_err / float(((Gc - Gc.mean()) ** 2).sum())
    ok = out["learned_V"]["ratio_vs_none"] < 1 and r2 > 0 and \
        out["none_no_point_reset"]["ratio_vs_none"] > 1 and np.mean(absG["no_reset"]) > np.mean(absG["reset"])
    report("P5_gradient_variance", ok, episodes=M, constant_baseline=round(const_b, 4), **out,
           value_R2_on_returns=round(r2, 3), learned_V_beats_constant=out["learned_V"]["ratio_vs_none"] < out["constant"]["ratio_vs_none"],
           mean_abs_G={k: round(float(np.mean(v)), 3) for k, v in absG.items()},
           prediction="V explains part of G (R^2 > 0); no point reset -> larger |G| and larger variance")


def p6_training(root, out):
    rows, curves = {}, {}
    for d in sorted(glob.glob(os.path.join(root, "*_lr*_s*"))):
        f = os.path.join(d, "episodes.csv")
        try:  # a run may be mid-write (training still appends) or empty: skip it rather than fail
            lines = open(f).read().splitlines()[1:]
            data = np.array([[float(x) for x in l.split(",")] for l in lines if l.count(",") == 4])
            ent = []
            for l in open(os.path.join(d, "updates.jsonl")):
                try:
                    ent.append(json.loads(l)["entropy"])
                except ValueError:
                    pass
            if len(data) < 100 or not ent:
                continue
        except (OSError, ValueError) as err:
            print(f"    skip {d}: {err}")
            continue
        R = data[:, 2]
        ma = moving_average(R)
        pos = np.flatnonzero(ma[99:] > 0)
        name = os.path.basename(d)
        rows[name] = {"episodes": len(R), "hours": round(float(data[-1, 4]) / 3600, 2),
                      "final_ma100": round(float(ma[-1]), 2), "best_ma100": round(float(ma[99:].max()), 2) if len(R) >= 100 else None,
                      "first_episode_ma100_gt_0": int(pos[0] + 100) if len(pos) else None,
                      "final_entropy": round(float(np.mean(ent[-10:])), 3)}
        curves[name] = ma
    report("P6_training_summary", None)
    for k, v in rows.items():
        print(f"    {k:18s} {v}")
    results["P6_table"] = rows
    if not curves:
        return
    lrs =sorted({k.split("_lr")[1].split("_s")[0] for k in curves}, key=float, reverse=True)
    fig, axes = plt.subplots(1, len(lrs), figsize=(5.5 * len(lrs), 4.2), sharey=True)
    for ax, lr in zip(np.atleast_1d(axes), lrs):
        for i, (b, label) in enumerate((("none", "Part 1: no baseline"), ("value", "Part 2: learned V(s)"))):
            for j, k in enumerate(sorted(c for c in curves if c.startswith(f"{b}_lr{lr}_"))):
                ax.plot(curves[k], color=f"C{i}", ls=["-", "--"][j % 2], lw=1.5,
                        label=f"{label}, seed {k.split('_s')[-1]}")
        ax.axhline(-21, color="gray", ls=":", lw=1)
        ax.set_title(f"Adam lr = {lr}"); ax.set_xlabel("training episode"); ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("100-episode moving average reward")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("Pong-v5: learning curves (16 episodes per update)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "pong_learning_curves.png"), dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-none", required=True)
    p.add_argument("--run-value", required=True)
    p.add_argument("--ckpt", default="last.pt")
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--variance-episodes", type=int, default=64)
    p.add_argument("--out", default="results/pong/tests")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)

    policy_v, value, cfg, state = load(args.run_value, args.ckpt)
    results["checkpoints"] = {"value_run": args.run_value, "ckpt": args.ckpt, "trained_episodes": state["episodes"]}
    venv = make_vec_env(16)
    p1_p2(venv, policy_v, args.episodes)
    eps = collect(venv, policy_v, args.variance_episodes, seed=120_000_000, store=True)
    p3_point_reset(eps, cfg["gamma"])
    p4_trace(eps[0], policy_v, value, cfg["gamma"])
    p5_variance(eps, policy_v, value, cfg["gamma"])
    policy_n, _, _, state_n = load(args.run_none, args.ckpt)
    results["checkpoints"]["none_run_trained_episodes"] = state_n["episodes"]
    report("P2b_part1_policy_sampled", None, **stats(collect(venv, policy_n, args.episodes, seed=110_000_000)))
    venv.close()
    p6_training(os.path.dirname(args.run_value.rstrip("/")), args.out)
    tag = os.path.splitext(args.ckpt)[0]
    with open(os.path.join(args.out, f"pong_tests_{tag}.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    n_fail = sum(1 for v in results.values() if isinstance(v, dict) and v.get("pass") is False)
    print(f"\n{n_fail} test(s) failed")


if __name__ == "__main__":
    main()
