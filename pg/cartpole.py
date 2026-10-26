"""REINFORCE on CartPole-v1 (gamma = 0.95, Adam lr = 0.01), one episode per gradient step.

After training, the final policy is rolled out for 500 episodes and the required plots are made.

    python pg/cartpole.py --baseline none  --seed 0 --out results/cartpole/none_s0    # Part 1
    python pg/cartpole.py --baseline value --seed 0 --out results/cartpole/value_s0   # Part 2
"""
import argparse
import csv
import json
import os
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from plot_results import make_plots, moving_average
from reinforce import MLP, discounted_returns, make_advantages

ENV_ID = "CartPole-v1"


def run_episode(env, policy, seed, greedy=False):
    """One episode with the current policy. Returns states, actions, rewards, whether the pole fell
    (terminated; False means the 500-step limit cut the episode) and the state after the last step."""
    s, _ = env.reset(seed=seed)
    states, actions, rewards = [], [], []
    while True:
        with torch.no_grad():
            logits = policy(torch.as_tensor(s, dtype=torch.float32))
        a = int(logits.argmax()) if greedy else int(torch.distributions.Categorical(logits=logits).sample())
        states.append(s); actions.append(a)
        s, r, term, trunc, _ = env.step(a)
        rewards.append(r)
        if term or trunc:
            return (np.array(states, dtype=np.float32), np.array(actions), np.array(rewards, dtype=np.float32),
                    bool(term), np.asarray(s, dtype=np.float32))


def episode_loss(policy, value_net, states, actions, rewards, args, bootstrap=0.0):
    """Pseudo-loss for one episode: -sum_t log pi(a_t|s_t) A_t. Also returns V(s_t), G_t, entropy."""
    S = torch.from_numpy(states)
    A = torch.from_numpy(actions)
    G = torch.from_numpy(discounted_returns(rewards, args.gamma, bootstrap=bootstrap))
    log_probs = F.log_softmax(policy(S), dim=-1)
    logp = log_probs.gather(1, A[:, None]).squeeze(1)
    values = value_net(S).squeeze(-1) if value_net is not None else None
    adv = make_advantages(G, args.baseline, values)
    if args.discount_from_start:
        # Lab 4 pseudo-loss: sum_{t'>=t} gamma^{t'} R = gamma^t G_t, the exact gradient of the discounted
        # objective. Without it (default) the estimator weights every step equally (standard practice).
        adv = adv * args.gamma ** torch.arange(len(G), dtype=torch.float32)
    loss = -(logp * adv).sum()
    entropy = -(log_probs.exp() * log_probs).sum(-1).mean()
    return loss, values, G, entropy


def evaluate(policy, n, seed, greedy=False):
    env = gym.make(ENV_ID)
    out = np.array([run_episode(env, policy, seed + i, greedy)[2].sum() for i in range(n)])
    env.close()
    return out


def train(args):
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    env = gym.make(ENV_ID)
    policy = MLP(4, args.hidden, 2)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    value_net = MLP(4, args.hidden, 1) if args.baseline == "value" else None
    opt_v = torch.optim.Adam(value_net.parameters(), lr=args.lr_value) if value_net is not None else None

    rows, t0 = [], time.time()
    for ep in range(1, args.episodes + 1):
        states, actions, rewards, fell, last_state = run_episode(env, policy, seed=args.seed * 1_000_000 + ep)
        boot = 0.0
        if args.bootstrap_truncation and not fell:
            # Time limit, not failure: the return would have continued, so bootstrap with V(s_T).
            with torch.no_grad():
                boot = float(value_net(torch.from_numpy(last_state)))
        loss, values, G, entropy = episode_loss(policy, value_net, states, actions, rewards, args, boot)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if value_net is not None:
            for k in range(args.value_steps):
                v = values if k == 0 else value_net(torch.from_numpy(states)).squeeze(-1)
                loss_v = F.mse_loss(v, G)
                opt_v.zero_grad(); loss_v.backward(); opt_v.step()
        rows.append([ep, ep, float(rewards.sum()), len(rewards), round(time.time() - t0, 2),
                     int(fell), round(entropy.item(), 4)])
    env.close()

    with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "round", "return", "length", "wall_s", "terminated", "entropy"])
        w.writerows(rows)
    torch.save({"policy": policy.state_dict(), "value": value_net.state_dict() if value_net else None},
               os.path.join(args.out, "last.pt"))
    return policy, np.array([r[2] for r in rows])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", choices=["none", "mean", "value"], default="none")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--lr-value", type=float, default=0.01)
    p.add_argument("--value-steps", type=int, default=3)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--bootstrap-truncation", action="store_true",
                   help="value baseline only: add gamma^(T-t) V(s_T) to G_t when the 500-step limit cuts the episode")
    p.add_argument("--discount-from-start", action="store_true",
                   help="weight step t by gamma^t (exact gradient of the discounted objective, Lab 4 slide 14)")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--eval-episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    assert not args.bootstrap_truncation or args.baseline == "value", "bootstrapping needs the value network"
    torch.set_num_threads(1)

    policy, train_returns = train(args)
    ma = moving_average(train_returns)
    solved = np.flatnonzero(ma >= 475)

    eval_seed = 10_000_000 + args.seed * 1000  # disjoint from training seeds
    ev = evaluate(policy, args.eval_episodes, eval_seed)
    np.save(os.path.join(args.out, "eval_last.npy"), ev)
    ev_greedy = evaluate(policy, 100, eval_seed, greedy=True)
    summary = {"baseline": args.baseline, "seed": args.seed, "lr": args.lr,
               "first_episode_ma100_ge_475": int(solved[0] + 1) if len(solved) else None,
               "final_ma100": float(ma[-1]), "eval_mean": float(ev.mean()), "eval_std": float(ev.std()),
               "eval_frac_500": float(np.mean(ev == 500)), "greedy_eval_mean_100eps": float(ev_greedy.mean())}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    part = {"none": "Part 1, no baseline", "value": "Part 2, learned V(s) baseline",
            "mean": "return standardization"}[args.baseline]
    part += ", γ^t weighting" if args.discount_from_start else ""
    part += ", bootstrap at time limit" if args.bootstrap_truncation else ""
    part += f", lr {args.lr}"
    make_plots(args.out, f"CartPole-v1 ({part}, seed {args.seed})")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
