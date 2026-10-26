"""REINFORCE on ALE/Pong-v5 with a 2-action policy (RIGHT=2, LEFT=3).

Training is done in synchronous rounds: N vectorized environments each play exactly one full
episode (game to 21) with the *current* policy, then one gradient step is taken on those N
episodes. Environments that finish early keep being stepped (the vector env steps all of them),
but their extra transitions are discarded, so every sample used for the gradient is on-policy.

Example:
    python pg/pong.py --baseline none  --lr 1e-3 --seed 0 --out results/pong/none_lr1e-3_s0
    python pg/pong.py --baseline value --lr 1e-3 --seed 0 --out results/pong/value_lr1e-3_s0
"""
import argparse
import csv
import json
import os
import time

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from reinforce import MLP, discounted_returns, make_advantages

gym.register_envs(ale_py)

ENV_ID = "ALE/Pong-v5"
ACTIONS = np.array([2, 3])  # policy output 0 -> RIGHT (2), 1 -> LEFT (3)
OBS_DIM = 80 * 80


def preprocess(image):
    """ prepro 210x160x3 uint8 frame into 6400 (80x80) 2D float array """
    # Provided in the assignment, unchanged. Used as the reference in tests.
    image = image[35:195]  # crop
    image = image[::2, ::2, 0]  # downsample by factor of 2
    image[image == 144] = 0  # erase background (background type 1)
    image[image == 109] = 0  # erase background (background type 2)
    image[image != 0] = 1  # everything else (paddles, ball) just set to 1
    return np.reshape(image.astype(np.float32).ravel(), [80, 80])


def preprocess_frame(obs):
    """Same pixels as preprocess(), as a flat (6400,) uint8 array. Runs inside each env worker,
    so only 6.4 KB per step (instead of the raw 100 KB frame) reaches the learner process.
    Copies first so the environment's observation buffer is never modified in place."""
    img = obs[35:195:2, ::2, 0].copy()
    img[img == 144] = 0
    img[img == 109] = 0
    img[img != 0] = 1
    return img.reshape(OBS_DIM)


def _preprocess_wrapper(env):
    return gym.wrappers.TransformObservation(env, preprocess_frame, gym.spaces.Box(0, 1, (OBS_DIM,), np.uint8))


def make_vec_env(n_envs):
    # forkserver: workers are not forked from the learner after torch has started its thread pool.
    return gym.make_vec(ENV_ID, num_envs=n_envs, vectorization_mode="async",
                        wrappers=[_preprocess_wrapper], vector_kwargs={"context": "forkserver"})


def play_round(venv, policy, seed, store=True, greedy=False):
    """Every env plays one full episode with `policy`. Returns a list of per-episode dicts.

    Input to the policy is the frame difference x_t = f_t - f_{t-1} (motion of the ball); at the
    first step of an episode f_{-1} = 0, so x_0 = f_0.
    """
    n = venv.num_envs
    obs, _ = venv.reset(seed=seed)  # env i gets seed + i
    prev = np.zeros((n, OBS_DIM), dtype=np.float32)
    active = np.ones(n, dtype=bool)
    xs = [[] for _ in range(n)]
    acts = [[] for _ in range(n)]
    rews = [[] for _ in range(n)]
    while active.any():
        cur = obs.astype(np.float32)  # already preprocessed by the env workers
        x = cur - prev
        prev = cur
        with torch.no_grad():
            logits = policy(torch.from_numpy(x))
            a = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        a = a.numpy()
        obs, r, term, trunc, _ = venv.step(ACTIONS[a])
        for i in np.flatnonzero(active):
            if store:
                xs[i].append(x[i].astype(np.int8))  # values in {-1, 0, 1}: 4x less memory
                acts[i].append(a[i])
            rews[i].append(float(r[i]))
        # Truncation (ALE frame cap) is treated as the end of the episode, like termination.
        active &= ~(term | trunc)
    episodes = []
    for i in range(n):
        ep = {"rewards": np.array(rews[i], dtype=np.float32)}
        if store:
            ep["x"] = np.stack(xs[i])
            ep["a"] = np.array(acts[i], dtype=np.int64)
        episodes.append(ep)
    return episodes


def update(policy, opt, value_net, opt_v, episodes, args):
    X = torch.from_numpy(np.concatenate([ep["x"] for ep in episodes]).astype(np.float32))
    A = torch.from_numpy(np.concatenate([ep["a"] for ep in episodes]))
    G = torch.from_numpy(np.concatenate(
        [discounted_returns(ep["rewards"], args.gamma, reset_on_nonzero=args.reset_at_point) for ep in episodes]))

    log_probs = F.log_softmax(policy(X), dim=-1)
    logp = log_probs.gather(1, A[:, None]).squeeze(1)
    entropy = -(log_probs.exp() * log_probs).sum(-1).mean()

    values = value_net(X).squeeze(-1) if value_net is not None else None
    adv = make_advantages(G, args.baseline, values)
    # Average over episodes (not steps): an unbiased estimate of grad J per episode.
    loss = -(logp * adv).sum() / len(episodes)

    opt.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), float("inf")).item()  # measure only
    opt.step()

    stats = {"loss": loss.item(), "entropy": entropy.item(), "grad_norm": grad_norm,
             "adv_mean": adv.mean().item(), "adv_std": adv.std().item(), "steps": len(G)}
    if value_net is not None:
        # Fit V(s) to the returns after the policy step; the advantages above used the values
        # from before this fit. Several regression steps so the baseline keeps up with G.
        for k in range(args.value_steps):
            v = values if k == 0 else value_net(X).squeeze(-1)
            loss_v = F.mse_loss(v, G)
            opt_v.zero_grad()
            loss_v.backward()
            opt_v.step()
            if k == 0:
                stats["value_loss"] = loss_v.item()  # before fitting = how good the baseline was
    return stats


def save_ckpt(path, policy, opt, value_net, opt_v, state):
    tmp = path + ".tmp"
    torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(),
                "value": value_net.state_dict() if value_net is not None else None,
                "opt_v": opt_v.state_dict() if opt_v is not None else None,
                "state": state, "torch_rng": torch.get_rng_state()}, tmp)
    os.replace(tmp, path)  # atomic: a job killed mid-save never leaves a corrupt checkpoint


def truncate_lines(path, n_keep):
    if os.path.exists(path):
        with open(path) as f:
            lines = f.readlines()[:n_keep]
        with open(path, "w") as f:
            f.writelines(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", choices=["none", "mean", "value"], default="none")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--hidden", type=int, default=200)
    p.add_argument("--n-envs", type=int, default=16, help="episodes per gradient step")
    p.add_argument("--lr-value", type=float, default=1e-3)
    p.add_argument("--value-steps", type=int, default=3, help="value regression steps per round")
    p.add_argument("--max-episodes", type=int, default=100000)
    p.add_argument("--max-hours", type=float, default=7.5,
                   help="wall-clock budget of this job (not cumulative); stop and save before the Slurm limit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-reset-at-point", dest="reset_at_point", action="store_false")
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--ckpt-every", type=int, default=10, help="rounds")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.torch_threads)  # env workers use the other cores
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    policy = MLP(OBS_DIM, args.hidden, 2)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    value_net = MLP(OBS_DIM, args.hidden, 1) if args.baseline == "value" else None
    opt_v = torch.optim.Adam(value_net.parameters(), lr=args.lr_value) if value_net is not None else None

    last = os.path.join(args.out, "last.pt")
    state = {"round": 0, "episodes": 0, "best_ma100": -np.inf, "elapsed": 0.0}
    if os.path.exists(last):  # resume after a time limit / preemption
        ck = torch.load(last, weights_only=False)
        policy.load_state_dict(ck["policy"]); opt.load_state_dict(ck["opt"])
        if value_net is not None:
            value_net.load_state_dict(ck["value"]); opt_v.load_state_dict(ck["opt_v"])
        state = ck["state"]
        torch.set_rng_state(ck["torch_rng"])
        # Rounds logged after the last checkpoint are replayed, so drop their log lines.
        truncate_lines(os.path.join(args.out, "episodes.csv"), 1 + state["episodes"])
        truncate_lines(os.path.join(args.out, "updates.jsonl"), state["round"])
        best = os.path.join(args.out, "best.pt")
        if os.path.exists(best):  # best.pt may be newer than last.pt; never overwrite it with a worse model
            state["best_ma100"] = torch.load(best, weights_only=False)["state"]["best_ma100"]
        print(f"resumed from round {state['round']}, episode {state['episodes']}", flush=True)
    else:
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

    ep_file = open(os.path.join(args.out, "episodes.csv"), "a", newline="")
    ep_csv = csv.writer(ep_file)
    if state["episodes"] == 0:
        ep_csv.writerow(["episode", "round", "return", "length", "wall_s"])
    up_file = open(os.path.join(args.out, "updates.jsonl"), "a")

    returns_hist = []
    if state["episodes"] > 0:
        returns_hist = list(np.loadtxt(os.path.join(args.out, "episodes.csv"), delimiter=",",
                                       skiprows=1, usecols=2, ndmin=1))

    venv = make_vec_env(args.n_envs)
    t_start = time.time() - state["elapsed"]  # for the logged cumulative wall time
    job_start = time.time()  # for this job's budget, so a resubmitted job keeps training
    while state["episodes"] < args.max_episodes and (time.time() - job_start) < args.max_hours * 3600:
        seed = args.seed * 1_000_000 + state["round"] * args.n_envs
        episodes = play_round(venv, policy, seed)
        stats = update(policy, opt, value_net, opt_v, episodes, args)

        state["round"] += 1
        wall = time.time() - t_start
        for ep in episodes:
            state["episodes"] += 1
            R = float(ep["rewards"].sum())
            returns_hist.append(R)
            ep_csv.writerow([state["episodes"], state["round"], R, len(ep["rewards"]), round(wall, 1)])
        ep_file.flush()
        ma100 = float(np.mean(returns_hist[-100:]))
        stats.update(round=state["round"], episodes=state["episodes"], ma100=ma100, wall_s=round(wall, 1),
                     batch_return=float(np.mean([ep["rewards"].sum() for ep in episodes])))
        up_file.write(json.dumps(stats) + "\n"); up_file.flush()
        print(f"round {state['round']:5d} ep {state['episodes']:6d} ma100 {ma100:6.2f} "
              f"ent {stats['entropy']:.3f} gn {stats['grad_norm']:.2e} {wall/60:6.1f} min", flush=True)

        state["elapsed"] = wall
        if len(returns_hist) >= 100 and ma100 > state["best_ma100"]:
            state["best_ma100"] = ma100
            save_ckpt(os.path.join(args.out, "best.pt"), policy, opt, value_net, opt_v, state)
        if state["round"] % args.ckpt_every == 0:
            save_ckpt(last, policy, opt, value_net, opt_v, state)

    save_ckpt(last, policy, opt, value_net, opt_v, state)
    venv.close()
    print("done", json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
