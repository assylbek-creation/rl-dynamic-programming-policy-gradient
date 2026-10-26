"""Fast correctness checks for the Pong pipeline (run before launching long jobs).

    python pg/check_pong.py
"""
import gymnasium as gym
import numpy as np
import torch

from pong import ACTIONS, ENV_ID, make_vec_env, preprocess, preprocess_frame
from reinforce import discounted_returns, make_advantages


def check_preprocess():
    """The vector env (preprocessing inside workers) must give exactly preprocess(raw frame)
    for the same seed and action sequence."""
    env = gym.make(ENV_ID)
    venv = make_vec_env(1)
    raw, _ = env.reset(seed=0)
    vobs, _ = venv.reset(seed=0)
    for t in range(200):
        before = raw.copy()
        ref = preprocess(raw.copy()).ravel()
        assert np.array_equal(preprocess_frame(raw).astype(np.float32), ref), f"preprocess_frame differs at t={t}"
        assert np.array_equal(raw, before), "preprocess_frame modified the observation in place"
        assert np.array_equal(vobs[0].astype(np.float32), ref), f"vector env obs differs at t={t}"
        a = ACTIONS[t % 2]
        raw, *_ = env.step(int(a))
        vobs, *_ = venv.step(np.array([a]))
    venv.close()
    print(f"preprocess: OK (200 frames identical to the provided preprocess(), "
          f"{ref.mean()*100:.2f}% pixels on in last frame)")


def check_actions():
    env = gym.make(ENV_ID)
    names = env.unwrapped.get_action_meanings()
    assert [names[a] for a in ACTIONS] == ["RIGHT", "LEFT"], names
    print(f"actions: OK {dict(zip([0, 1], [names[a] for a in ACTIONS]))}")


def check_returns():
    g = 0.5
    np.testing.assert_allclose(discounted_returns([0, 0, 1], g), [0.25, 0.5, 1.0])
    # Pong: point lost at t=1, point won at t=3 -> sum restarts after t=1
    np.testing.assert_allclose(discounted_returns([0, -1, 0, 1], g, reset_on_nonzero=True), [-0.5, -1, 0.5, 1])
    np.testing.assert_allclose(discounted_returns([0, -1, 0, 1], g), [-0.5 + 0.125, -1 + 0.25, 0.5, 1])
    G = torch.tensor([2.0, 2.0, 2.0])
    assert torch.all(torch.isfinite(make_advantages(G, "mean")))  # std = 0 edge case
    print("discounted returns / advantages: OK")


if __name__ == "__main__":
    check_actions()
    check_preprocess()
    check_returns()
