"""Validation experiments for the policy-gradient implementation (CartPole + estimator checks).
Run after the CartPole runs (see README): results/cartpole/{sweep,main,labformula_lr0.01}/

    python pg/cartpole_tests.py

V1 estimator   toy problem with a closed-form objective: the training loss code gives the exact gradient
               (lab formula) / the predicted biased value (reward-to-go); a baseline lowers the variance
V2 variance    3000 episodes per policy: gradient variance with no baseline, a constant baseline and the
               learned V(s) (mid-training policy); bias check with a positive control (0.5*G must be
               detected) on an untrained policy, where the true gradient is large enough to test it
V3 reference   uniform random policy, 500 episodes (what "no learning" looks like)
V4 determinism greedy policy + fixed env seed replays identically; greedy vs sampled return
V5 trace       first 10 and last 5 steps of an episode: state, pi(a|s), action, reward, G_t, V(s), A_t
V6 sweep       lr x baseline x 5 seeds (2000 episodes): table + learning curves with seed bands
V7 truncation  bias of A_t at the end of 500-step (time-limited) episodes, with and without bootstrapping
V8 main        lr 1e-3, 5000 episodes, 5 seeds: Part 1 vs Part 2 vs lab formula vs bootstrap; the
               headline run of each part is its median-eval seed (rule fixed in code), and all 5 seeds
               of both parts are shown as histograms
"""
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

from cartpole import ENV_ID, episode_loss, run_episode
from plot_results import moving_average
from reinforce import MLP, discounted_returns, make_advantages

RES = os.path.join(os.path.dirname(__file__), "..", "results", "cartpole")
SWEEP, MAIN, LAB01 = (os.path.join(RES, d) for d in ("sweep", "main", "labformula_lr0.01"))
OUT = os.path.join(RES, "tests")
results = {}


def report(name, ok, **info):
    results[name] = {"pass": None if ok is None else bool(ok), **info}
    tag = "INFO" if ok is None else ("PASS" if ok else "FAIL")
    print(f"[{tag}] {name}: " + ", ".join(f"{k}={v}" for k, v in info.items()))


def flat_grad(loss, params, retain=False):
    g = torch.autograd.grad(loss, params, retain_graph=retain)
    return torch.cat([x.reshape(-1) for x in g])


def v1_toy_estimator():
    """Toy problem with a known objective: horizon H, one constant state, 2 actions, reward 1 for
    action 0 and 0 for action 1. The gradient estimates are produced by the *training code*
    (cartpole.episode_loss) and compared with exact gradients from autograd:
      lab formula  sum_t grad log pi(a_t) gamma^t G_t   -> grad J,  J  = sum_t gamma^t pi_0
      reward-to-go sum_t grad log pi(a_t) G_t           -> here H * grad pi_0 (= grad of the undiscounted
                   sum of immediate rewards); in general it is not the gradient of any objective
                   (Nota & Thomas, 2020), which is why it differs from grad J
    and a constant per-step baseline b_t = E[G_t] must keep the mean and lower the variance."""
    from types import SimpleNamespace
    torch.manual_seed(0); rng = np.random.default_rng(0)
    H, gamma, N = 4, 0.9, 30000
    policy = MLP(1, 8, 2)
    params = list(policy.parameters())
    s1 = torch.ones(1, 1)
    pi0 = F.softmax(policy(s1), -1)[0, 0]
    target = {"lab_formula": flat_grad(sum(gamma ** t for t in range(H)) * pi0, params, retain=True),
              "reward_to_go": flat_grad(H * pi0, params)}
    p0 = float(pi0)
    b = torch.tensor([p0 * sum(gamma ** k for k in range(H - t)) for t in range(H)])
    disc = torch.tensor([gamma ** t for t in range(H)])
    states = np.ones((H, 1), dtype=np.float32)
    grads = {"lab_formula": [], "reward_to_go": [], "lab_formula+constant_baseline": []}
    for _ in range(N):
        acts = (rng.random(H) >= p0).astype(np.int64)  # action 0 with probability p0
        rew = (acts == 0).astype(np.float32)
        for kind, dfs in (("lab_formula", True), ("reward_to_go", False)):
            args = SimpleNamespace(gamma=gamma, baseline="none", discount_from_start=dfs)
            loss, _, _, _ = episode_loss(policy, None, states, acts, rew, args)
            grads[kind].append(-flat_grad(loss, params))  # loss = -objective
        S = torch.from_numpy(states); A = torch.from_numpy(acts)
        logp = F.log_softmax(policy(S), -1).gather(1, A[:, None]).squeeze(1)
        G = torch.from_numpy(discounted_returns(rew, gamma))
        grads["lab_formula+constant_baseline"].append(flat_grad((logp * disc * (G - b)).sum(), params))
    out, ok = {}, True
    for kind, gs in grads.items():
        gs = torch.stack(gs)
        tgt = target["reward_to_go" if kind == "reward_to_go" else "lab_formula"]
        mean, se = gs.mean(0), gs.std(0) / np.sqrt(N)
        z = ((mean - tgt) / (se + 1e-12)).abs().max().item()
        rel = ((mean - tgt).norm() / tgt.norm()).item()
        rel_to_J = ((mean - target["lab_formula"]).norm() / target["lab_formula"].norm()).item()
        ok &= rel < 0.02 and z < 4.5
        out[kind] = {"rel_error_vs_own_target": round(rel, 4), "max_abs_z": round(z, 2),
                     "rel_diff_vs_grad_J": round(rel_to_J, 4), "total_variance": round(gs.var(0).sum().item(), 4)}
    ok &= out["lab_formula+constant_baseline"]["total_variance"] < out["lab_formula"]["total_variance"]
    report("V1_estimator_unbiased_toy", ok, samples=N, **out,
           note="reward-to-go without gamma^t is biased w.r.t. grad J; predicted |ratio| "
                f"{H / sum(gamma ** t for t in range(H)):.3f}")


def load_policy(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    ck = torch.load(os.path.join(run_dir, "last.pt"), weights_only=False)
    policy = MLP(4, cfg["hidden"], 2); policy.load_state_dict(ck["policy"])
    value = None
    if ck.get("value") is not None:
        value = MLP(4, cfg["hidden"], 1); value.load_state_dict(ck["value"])
    return policy, value, cfg


def summary(d):
    return json.load(open(os.path.join(d, "summary.json")))


def bias_check(d, M):
    """Paired difference d_i = g_i(estimator) - g_i(no baseline). Under E[d] = 0,
    ||mean d||^2 / (tr Var(d) / M) ~ chi2_k / k with k = k_eff = (tr S)^2 / tr(S^2); z = (stat - 1) / sqrt(2 / k_eff).
    With small k_eff the null is skewed (close to chi2_1), so z < 3 is a heuristic cut; the positive
    control in V2 shows whether the test has power at this M."""
    noise = float(d.var(0).sum()) / M
    stat = float(d.mean(0).pow(2).sum()) / noise
    dc = d - d.mean(0)
    gram = dc @ dc.T / (M - 1)  # same non-zero eigenvalues as the P x P covariance
    k_eff = float(torch.trace(gram) ** 2 / gram.pow(2).sum())
    return {"bias_stat": round(stat, 3), "k_eff": round(k_eff, 2), "bias_z": round((stat - 1) / np.sqrt(2 / k_eff), 2)}


def fit_value(policy, gamma, hidden, n_episodes=300, steps=2000, seed=80_000_000):
    """Regress V(s) on G_t from episodes that are NOT used in the gradient comparison, so the baseline
    is a fixed function of the state (independent of the evaluated episodes)."""
    env = gym.make(ENV_ID)
    S, G = [], []
    for i in range(n_episodes):
        st, _, r, *_ = run_episode(env, policy, seed=seed + i)
        S.append(st); G.append(discounted_returns(r, gamma))
    env.close()
    S, G = torch.from_numpy(np.concatenate(S)), torch.from_numpy(np.concatenate(G))
    value = MLP(4, hidden, 1)
    opt = torch.optim.Adam(value.parameters(), lr=3e-3)
    for _ in range(steps):
        loss = F.mse_loss(value(S).squeeze(-1), G)
        opt.zero_grad(); loss.backward(); opt.step()
    return value


def gradient_samples(policy, value, gamma, M, seed):
    params = list(policy.parameters())
    env = gym.make(ENV_ID)
    eps = [run_episode(env, policy, seed=seed + i) for i in range(M)]
    # constant baseline estimated on a separate batch so it is independent of the episodes it is applied to
    held = [discounted_returns(run_episode(env, policy, seed=seed + 5_000_000 + i)[2], gamma) for i in range(200)]
    const_b = float(np.mean(np.concatenate(held)))
    env.close()
    kinds = ("none", "constant", "learned_V", "standardization", "control_0.5G")
    grads = {k: [] for k in kinds}
    for S, A, R, *_ in eps:
        S_t, A_t = torch.from_numpy(S), torch.from_numpy(A)
        G = torch.from_numpy(discounted_returns(R, gamma))
        logp = F.log_softmax(policy(S_t), -1).gather(1, A_t[:, None]).squeeze(1)
        with torch.no_grad():
            V = value(S_t).squeeze(-1)
        advs = (G, G - const_b, G - V, make_advantages(G, "mean"), 0.5 * G)
        for i, (k, adv) in enumerate(zip(kinds, advs)):
            grads[k].append(flat_grad((logp * adv).sum(), params, retain=i < len(kinds) - 1))
    g = {k: torch.stack(v) for k, v in grads.items()}
    v_none = float(g["none"].var(0).sum())
    out = {"mean_episode_length": round(float(np.mean([len(e[2]) for e in eps])), 1),
           "constant_baseline": round(const_b, 3)}
    for k in kinds:
        out[k] = {"variance_ratio_vs_none": round(float(g[k].var(0).sum()) / v_none, 5)}
        if k != "none":
            out[k].update(bias_check(g[k] - g["none"], M))
    return out


def v2_cartpole_variance(mid_run_dir, M=3000):
    """(a) mid-training policy (varied episode lengths): how much each baseline reduces the variance.
    (b) untrained policy, where the true gradient is large relative to the noise: bias check with power.
    A positive control (0.5*G, which halves the expected gradient) must be detected for (b) to count;
    'standardization' rescales by 1/std, so it is expected to be flagged as well."""
    torch.manual_seed(1)
    policy, value, cfg = load_policy(mid_run_dir)
    mid = gradient_samples(policy, value, cfg["gamma"], M, seed=20_000_000)
    torch.manual_seed(123)
    init_policy = MLP(4, cfg["hidden"], 2)
    init_value = fit_value(init_policy, cfg["gamma"], cfg["hidden"])
    init = gradient_samples(init_policy, init_value, cfg["gamma"], M, seed=90_000_000)
    power = init["control_0.5G"]["bias_z"] > 3
    variance_ok = all(r[k]["variance_ratio_vs_none"] < 1 for r in (mid, init) for k in ("constant", "learned_V"))
    unbiased_ok = all(init[k]["bias_z"] < 3 for k in ("constant", "learned_V"))
    report("V2_gradient_variance_and_bias", power and variance_ok and unbiased_ok, episodes_per_policy=M,
           bias_test_has_power=bool(power), mid_policy=os.path.basename(mid_run_dir),
           mid_training=mid, untrained_policy=init,
           note="bias is judged on the untrained policy only; on the mid policy the true gradient is below "
                "the noise floor, so the control is not detectable there (bias_z shown for completeness)")


def v3_random_reference():
    env = gym.make(ENV_ID); rng = np.random.default_rng(0); R = []
    for i in range(500):
        env.reset(seed=40_000_000 + i); done, tot = False, 0
        while not done:
            _, r, te, tr, _ = env.step(int(rng.integers(2))); tot += r; done = te or tr
        R.append(tot)
    report("V3_random_policy_reference", None, mean=round(float(np.mean(R)), 2), std=round(float(np.std(R)), 2),
           max=float(np.max(R)))
    return float(np.mean(R))


def v4_determinism(run_dir):
    policy, _, _ = load_policy(run_dir)
    env = gym.make(ENV_ID)
    a = [run_episode(env, policy, seed=50_000_000 + i, greedy=True)[2].sum() for i in range(20)]
    b = [run_episode(env, policy, seed=50_000_000 + i, greedy=True)[2].sum() for i in range(20)]
    torch.manual_seed(0); c = [run_episode(env, policy, seed=50_000_000 + i)[2].sum() for i in range(20)]
    torch.manual_seed(0); d = [run_episode(env, policy, seed=50_000_000 + i)[2].sum() for i in range(20)]
    sm = summary(run_dir)
    report("V4_determinism", a == b and c == d, run=os.path.basename(run_dir),
           greedy_replay_identical=a == b, sampled_same_torch_seed_identical=c == d,
           sampled_eval_mean_500=round(sm["eval_mean"], 1), greedy_eval_mean_100=round(sm["greedy_eval_mean_100eps"], 1))


def v5_trace(run_dir):
    policy, value, cfg = load_policy(run_dir)
    env = gym.make(ENV_ID)
    torch.manual_seed(0)
    S, A, R, fell, _ = run_episode(env, policy, seed=60_000_000)
    G = discounted_returns(R, cfg["gamma"])
    with torch.no_grad():
        P = F.softmax(policy(torch.from_numpy(S)), -1).numpy()
        V = value(torch.from_numpy(S)).squeeze(-1).numpy()
    def row(t):
        return {"t": t, "state[x, x_dot, theta, theta_dot]": [round(float(v), 3) for v in S[t]],
                "pi(right|s)": round(float(P[t, 1]), 3), "action": "right" if A[t] else "left",
                "reward": float(R[t]), "G_t": round(float(G[t]), 3), "V(s_t)": round(float(V[t]), 3),
                "A_t=G_t-V": round(float(G[t] - V[t]), 3)}
    first, last = [row(t) for t in range(10)], [row(t) for t in range(len(R) - 5, len(R))]
    results["V5_trace"] = {"run": os.path.basename(run_dir), "episode_return": float(R.sum()), "pole_fell": fell,
                           "first_10_steps": first, "last_5_steps": last}
    print(f"V5 trace ({os.path.basename(run_dir)}, return {R.sum():.0f}, pole fell: {fell}):")
    for r in first + [{"...": "..."}] + last:
        print("   ", r)


def load_runs(pattern):
    runs = []
    for d in sorted(glob.glob(pattern)):
        if os.path.exists(os.path.join(d, "summary.json")):
            runs.append((d, summary(d), np.loadtxt(os.path.join(d, "episodes.csv"), delimiter=",", skiprows=1, usecols=2)))
    return runs


def table_row(runs):
    ev = np.array([r[1]["eval_mean"] for r in runs])
    first = [r[1]["first_episode_ma100_ge_475"] for r in runs]
    hit = [f for f in first if f is not None]
    return {"seeds": len(runs), "reached_ma100_475": sum(f is not None for f in first),
            "median_first_episode_475": int(np.median(hit)) if hit else None,
            "final_ma100_mean": round(float(np.mean([r[1]["final_ma100"] for r in runs])), 1),
            "eval500_mean_over_seeds": round(float(ev.mean()), 1), "eval500_worst_seed": round(float(ev.min()), 1),
            "seeds_eval_ge_475": int(np.sum(ev >= 475))}


def curves_plot(groups, title, fname, random_mean, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (label, runs) in enumerate(groups):
        curves = np.stack([moving_average(r[2]) for r in runs])
        x = np.arange(1, curves.shape[1] + 1)
        m, sd = curves.mean(0), curves.std(0)
        ax.plot(x, m, color=f"C{i}", label=label)
        ax.fill_between(x, m - sd, m + sd, color=f"C{i}", alpha=0.15)
    ax.axhline(random_mean, color="gray", ls=":", label="random policy")
    ax.set_title(title); ax.set_xlabel("training episode"); ax.grid(alpha=0.3)
    ax.set_ylabel("100-episode moving average reward\n(mean ± std over 5 seeds)")
    if own:
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=150); plt.close(fig)


def v6_sweep(random_mean):
    labels = {"none": "no baseline (Part 1)", "mean": "return standardization (heuristic)",
              "value": "learned V(s) baseline (Part 2)"}
    table, lrs = {}, ("0.01", "0.003", "0.001")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3), sharey=True)
    for ax, lr in zip(axes, lrs):
        groups = []
        for b in ("none", "mean", "value"):
            runs = load_runs(os.path.join(SWEEP, f"{b}_lr{lr}_s*"))
            table[f"{b:5s} lr={lr}"] = table_row(runs)
            groups.append((labels[b], runs))
        curves_plot(groups, f"Adam lr = {lr}", None, random_mean, ax=ax)
    axes[0].legend(fontsize=8)
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.suptitle("CartPole-v1, 2000 episodes: learning rate × baseline (5 seeds each)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "sweep_learning_curves.png"), dpi=150); plt.close(fig)
    for b in ("none", "value"):
        table[f"{b:5s} lr=0.01 gamma^t (lab formula)"] = table_row(load_runs(os.path.join(LAB01, f"{b}_s*")))
    report("V6_lr_baseline_sweep", None, random_policy_mean=round(random_mean, 1))
    for k, v in table.items():
        print(f"    {k:36s} {v}")
    results["V6_table"] = table


def v7_truncation(run_dir, n=20):
    """Advantage at the end of time-limited episodes. Without bootstrapping, G_t near t = 500 is cut short
    (G_499 = 1 although the pole is still up), so A_t = G_t - V(s_t) becomes very negative there and the
    update pushes down the last actions of a perfect episode (time-limit bias, Pardo et al. 2018)."""
    policy, value, cfg = load_policy(run_dir)
    env = gym.make(ENV_ID); torch.manual_seed(0)
    late, early, late_b, early_b, k = [], [], [], [], 0
    for i in range(200):
        S, A, R, fell, last = run_episode(env, policy, seed=70_000_000 + i)
        if fell:
            continue
        with torch.no_grad():
            V = value(torch.from_numpy(S)).squeeze(-1).numpy()
            boot = float(value(torch.from_numpy(last)))
        A0 = discounted_returns(R, cfg["gamma"]) - V
        A1 = discounted_returns(R, cfg["gamma"], bootstrap=boot) - V
        early.append(A0[:440].mean()); late.append(A0[440:].mean())
        early_b.append(A1[:440].mean()); late_b.append(A1[440:].mean())
        k += 1
        if k == n:
            break
    out = {"episodes_reaching_500": k,
           "no_bootstrap": {"mean_A_t<440": round(float(np.mean(early)), 3), "mean_A_t>=440": round(float(np.mean(late)), 3)},
           "bootstrap": {"mean_A_t<440": round(float(np.mean(early_b)), 3), "mean_A_t>=440": round(float(np.mean(late_b)), 3)}}
    ok = k > 0 and abs(np.mean(late_b)) < abs(np.mean(late))
    report("V7_time_limit_bias", ok, run=os.path.basename(run_dir), **out)


def v8_main(random_mean):
    variants = [("part1_none", "Part 1: no baseline"), ("part2_value", "Part 2: learned V(s) baseline"),
                ("part2_value_bootstrap", "Part 2 + bootstrap at time limit"),
                ("lab_none", "lab formula (γ^t), no baseline"), ("lab_value", "lab formula (γ^t), V(s) baseline")]
    table, groups = {}, []
    for key, label in variants:
        runs = load_runs(os.path.join(MAIN, f"{key}_s*"))
        table[key] = table_row(runs)
        groups.append((label, runs))
    report("V8_main_runs_lr1e-3_5000ep", None)
    for k, v in table.items():
        print(f"    {k:22s} {v}")
    results["V8_table"] = table
    curves_plot(groups[:2], "CartPole-v1, Adam lr 1e-3: Part 1 vs Part 2", "main_part1_vs_part2.png", random_mean)
    curves_plot(groups, "CartPole-v1, Adam lr 1e-3: all variants", "main_all_variants.png", random_mean)
    # Headline run of each part: its median-eval seed (no cherry-picking), plus all seeds below.
    head, per_seed = {"rule": "median eval-mean seed, separately for each part"}, {}
    for key, (label, runs) in (("part1_none", groups[0]), ("part2_value", groups[1])):
        srt = sorted(runs, key=lambda r: (r[1]["eval_mean"], r[1]["seed"]))
        med = srt[len(srt) // 2][1]
        head[key] = {"seed": med["seed"], "eval_mean": round(med["eval_mean"], 1), "eval_std": round(med["eval_std"], 1),
                     "run_dir": os.path.relpath(srt[len(srt) // 2][0], os.path.join(RES, "..", ".."))}
        per_seed[key] = {r[1]["seed"]: {"eval_mean": round(r[1]["eval_mean"], 1), "eval_std": round(r[1]["eval_std"], 1),
                                        "frac_500": r[1]["eval_frac_500"], "final_ma100": round(r[1]["final_ma100"], 1)}
                         for r in runs}
    results["headline"], results["per_seed"] = head, per_seed
    print("    headline:", head)
    for k, v in per_seed.items():
        print(f"    {k} per seed: {v}")
    fig, axes = plt.subplots(2, 5, figsize=(18, 6.5), sharex=True)
    for row, (key, (label, runs)) in enumerate((("part1_none", groups[0]), ("part2_value", groups[1]))):
        for ax, r in zip(axes[row], sorted(runs, key=lambda r: r[1]["seed"])):
            ev = np.load(os.path.join(r[0], "eval_last.npy"))
            ax.hist(ev, bins=np.linspace(0, 500, 26), edgecolor="black", color=f"C{row}", alpha=0.8)
            star = " (headline)" if r[1]["seed"] == head[key]["seed"] else ""
            ax.set_title(f"{label.split(':')[0]}, seed {r[1]['seed']}{star}\nmean {ev.mean():.1f}, std {ev.std():.1f}",
                         fontsize=9)
            ax.set_xlabel("episode reward")
        axes[row][0].set_ylabel("episodes (of 500)")
    fig.suptitle("CartPole-v1, lr 1e-3, 5000 training episodes: 500-episode evaluation of the final policy, every seed")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "main_eval_hist_all_seeds.png"), dpi=150); plt.close(fig)
    return head


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(4)
    v1_toy_estimator()
    random_mean = v3_random_reference()
    v6_sweep(random_mean)
    head = v8_main(random_mean)
    # a mid-quality policy (varied episode lengths) for the variance test and the trace; ties broken by name
    mid = min(sorted(glob.glob(os.path.join(SWEEP, "value_lr*_s*"))), key=lambda d: abs(summary(d)["eval_mean"] - 250))
    v2_cartpole_variance(mid)
    v4_determinism(os.path.join(MAIN, f"part2_value_s{head['part2_value']['seed']}"))
    v5_trace(mid)
    v7_truncation(os.path.join(MAIN, f"part2_value_s{head['part2_value']['seed']}"))  # headline Part 2 model
    with open(os.path.join(OUT, "tests.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    n_fail = sum(1 for v in results.values() if isinstance(v, dict) and v.get("pass") is False)
    print(f"\n{n_fail} test(s) failed")


if __name__ == "__main__":
    main()
