"""Pong rollout throughput (vector env + batched policy forward), used to choose the hardware.

    python scripts/bench_pong_throughput.py 16,32,48

variant 'full': workers send raw 210x160x3 frames and the learner preprocesses
variant 'pre' : workers preprocess and send 6400 uint8 pixels (what pg/pong.py does)
Measured on a Quest node (Xeon Gold 6230R, 52 cores): 16 envs 5.7k (full) / 7.0k (pre) steps/s,
32 envs 4.8k / 6.4k, 48 envs 5.3k / 7.6k -> one run is limited by the learner process, not by the
number of environments, so extra cores are better spent on parallel runs.
"""
import sys, time
import numpy as np, torch, torch.nn as nn
import gymnasium as gym, ale_py

gym.register_envs(ale_py)


def pre_one(obs):
    img = obs[35:195:2, ::2, 0].copy()
    img[img == 144] = 0; img[img == 109] = 0; img[img != 0] = 1
    return img.reshape(6400)


def make(n, variant):
    if variant == "pre":
        space = gym.spaces.Box(0, 1, (6400,), np.uint8)
        wr = [lambda e: gym.wrappers.TransformObservation(e, pre_one, space)]
        return gym.make_vec("ALE/Pong-v5", num_envs=n, vectorization_mode="async", wrappers=wr)
    return gym.make_vec("ALE/Pong-v5", num_envs=n, vectorization_mode="async")


def main():
    torch.set_num_threads(4)
    net = nn.Sequential(nn.Linear(6400, 200), nn.ReLU(), nn.Linear(200, 2))
    for n in [int(a) for a in sys.argv[1].split(",")]:
        for variant in ["full", "pre"]:
            venv = make(n, variant); obs, _ = venv.reset(seed=0)
            prev = np.zeros((n, 6400), np.float32); steps = 0; t0 = time.time()
            while time.time() - t0 < 20:
                if variant == "full":
                    img = obs[:, 35:195:2, ::2, 0].copy(); img[img == 144] = 0; img[img == 109] = 0; img[img != 0] = 1
                    cur = img.reshape(n, 6400).astype(np.float32)
                else:
                    cur = obs.astype(np.float32)
                x = cur - prev; prev = cur
                with torch.no_grad():
                    a = torch.distributions.Categorical(logits=net(torch.from_numpy(x))).sample().numpy()
                obs, *_ = venv.step(a + 2); steps += n
            print(f"n_envs={n:3d} {variant:4s}: {steps/(time.time()-t0):7.0f} steps/s", flush=True)
            venv.close()


if __name__ == "__main__":
    main()
