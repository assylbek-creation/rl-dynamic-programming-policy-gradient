"""Roll out a trained Pong policy for N episodes (default 500) and save the episode rewards.

    python pg/evaluate_pong.py --ckpt results/pong/none_lr1e-4_s0/last.pt --episodes 500
The final model (last.pt) is the reported number. best.pt is chosen on the noisy training
moving average, so its evaluation is optimistically biased; report it only as secondary.
    python pg/evaluate_pong.py --random --episodes 100 --out results/pong/random   # reference
"""
import argparse
import json
import os

import numpy as np
import torch

from pong import OBS_DIM, MLP, make_vec_env, play_round


class RandomPolicy(torch.nn.Module):
    def forward(self, x):
        return torch.zeros(len(x), 2)  # uniform over RIGHT/LEFT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt")
    p.add_argument("--random", action="store_true", help="uniform random RIGHT/LEFT policy")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    p.add_argument("--seed", type=int, default=12345, help="disjoint from training seeds")
    p.add_argument("--out", help="output dir (default: checkpoint dir)")
    args = p.parse_args()

    if args.random:
        policy, tag = RandomPolicy(), "random"
    else:
        ck = torch.load(args.ckpt, weights_only=False)
        hidden = ck["policy"]["net.0.weight"].shape[0]
        policy = MLP(OBS_DIM, hidden, 2)
        policy.load_state_dict(ck["policy"])
        tag = os.path.splitext(os.path.basename(args.ckpt))[0] + ("_greedy" if args.greedy else "")
    policy.eval()
    out = args.out or os.path.dirname(args.ckpt)
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)  # sampled actions reproducible run to run

    venv = make_vec_env(args.n_envs)
    returns, lengths, r = [], [], 0
    while len(returns) < args.episodes:
        eps = play_round(venv, policy, seed=args.seed * 1_000_000 + r * args.n_envs, store=False, greedy=args.greedy)
        r += 1
        for ep in eps[: args.episodes - len(returns)]:
            returns.append(float(ep["rewards"].sum()))
            lengths.append(len(ep["rewards"]))
        print(f"{len(returns)}/{args.episodes} mean so far {np.mean(returns):.2f}", flush=True)
    venv.close()

    returns = np.array(returns)
    np.save(os.path.join(out, f"eval_{tag}.npy"), returns)
    np.save(os.path.join(out, f"eval_{tag}_len.npy"), np.array(lengths))  # to spot games cut by the ALE frame cap
    summary = {"tag": tag, "episodes": len(returns), "mean": float(returns.mean()), "std": float(returns.std()),
               "min": float(returns.min()), "max": float(returns.max()), "mean_length": float(np.mean(lengths))}
    with open(os.path.join(out, f"eval_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
