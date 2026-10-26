# Report notes: what must be stated (collected from the reviews)

## Shuttle (Part 2 of the assignment, "Value and Policy Iteration")
- Model: s = customers waiting at the decision epoch (0..200); decide after observing s, before this
  period's arrivals; one shuttle, binary action, no travel time. Shuttle leaves with min(s, K); c_h is
  charged on customers still waiting after the dispatch; then A_t ~ U{1..5} arrive (i.i.d., independent
  of state and action); s' = min(max(s-Ka,0)+A, 200), arrivals above 200 are turned away at no cost.
- Cost minimization: plots show cost-to-go V (reward = -cost).
- Finite horizon: decisions t = 0..T-1 (500 decisions), V_T = 0, discounted with gamma = 0.95.
- VI: start V = 0, Puterman stopping rule ||V_{k+1}-V_k|| < eps(1-g)/(2g), eps = 1e-6 -> 410 iterations
  (stricter than the lab's plain eps). PI: start "never dispatch", exact linear solve, keeps the current
  action on ties (no cycling), 6 iterations. Ties broken towards "wait".
- Result: threshold policy, dispatch iff s >= 13; V*(0) = 576.67; three methods agree to 5e-9.
- (a) and (b) look identical: expected, gamma^500 ~ 7e-12. The finite-horizon effect appears only in the
  last epochs (t = 495: 12, t = 496: 14, t = 497..499: never) -> enumeration_threshold_vs_t.png.
- Cost-timing alternatives do not change the policy: charging holding after arrivals shifts V by exactly
  c_h E[A]/(1-g) = 120 (threshold 13); charging on s before dispatch -> threshold 13, V(0) = 680.26.
- Cap: never binds under pi* (T8). "Never dispatch" is bounded because of discounting, not because of the
  cap: uncapped cost from s=0 is 3 c_h g/(1-g)^2 = 2280; with the cap 2203.91 (cap only trims the tail).
  V_never(200) = 8000 is finite only because of the cap (would grow without it).
- c_f = 0 -> threshold 1 relies on the wait tie-break at s = 0. gamma = 0 -> never dispatch since
  100 + 2(s-15)^+ > 2s for all s.
- Tuning evidence: Q-gap -3.78 at s=12, +4.10 at s=13; threshold 13 even with VI eps = 100.
- Monte Carlo: per-state Bonferroni |z| < 2.64 and pooled chi2_6 (one fixed seed; the reviewer checked
  the z-scores are unbiased across 40 seeds).
- Optimal policy is a threshold policy for every (c_f, c_h) in the 40-combination grid; threshold never
  exceeds K = 15.

## CartPole (Policy Gradient Parts 1 and 2)
- Estimator: reward-to-go G_t = sum_{k>=t} gamma^(k-t) r_k WITHOUT gamma^t. This deviates from the lab
  pseudo-loss (slide 14, gamma^{t'}). V1: it is biased w.r.t. grad J (toy ratio 1.163 = theory; on the toy
  the bias is a scalar, same direction -- do not overclaim). Lab formula is unbiased (0.4% error).
  Ablation: at lr 1e-3 / 5000 ep gamma^t weighting is clearly worse (lab_none 1/5 reach 475, eval 230;
  lab_value eval 367 vs 341/440) because gamma^t < 0.05 beyond t ~ 60: only the first ~60 states carry
  signal. At lr 0.01 with the value baseline it is comparable (3 seeds eval >= 475 either way).
- Hyperparameters: gamma 0.95, hidden 64, one episode per Adam step, loss summed over steps.
  Adam lr 1e-3 (assignment default 0.01 is shown in the sweep; it is unstable).
- lr 0.01 seed 0 collapse: ~500 episodes at ma 9.5 (entropy 0.05-0.09), recovered to 500 by ep ~1600,
  ended 143 -- NOT permanent. Cause: all-positive returns + large Adam steps -> near-deterministic policy.
- Value baseline (Part 2 choice): separate MLP, Adam lr = policy lr, 3 MSE steps per episode on G_t after
  the policy step; advantages use the detached pre-update V. Unbiased (V2 z = 0.1 with a positive control
  z = 150); variance ratio 0.29 (untrained policy) and 0.0006 (mid-training policy).
- "mean" option = per-episode return standardization: a heuristic, demonstrably biased (V2 z = 106) ->
  not used as Part 2.
- Truncation at 500 treated as termination in Part 1/Part 2 headline: G_t near t = 500 is cut short,
  mean A_t over the last 60 steps = -4.84 (headline Part 2 model) -> pushes down the last actions of a
  perfect episode (time-limit bias, Pardo et al. 2018). Bootstrapping V(s_T) fixes it (+0.81); presented
  as an extra variant (part2_value_bootstrap, 4/5 seeds eval >= 475), not the headline, because it changes
  the return target beyond "adding a baseline".
- G_t saturates at 1/(1-g) = 20 after ~60 steps: from early states the objective barely distinguishes a
  100-step from a 500-step episode (edge case).
- Evaluation: final policy (no checkpoint selection), stochastic sampling, 500 episodes, eval seeds
  disjoint from training seeds, std = population std. Greedy policy evaluated separately (reduced
  stochasticity: Part 2 headline greedy 500 vs sampled 490).
- "Reached ma100 >= 475 at some point" is NOT final quality: Part 1 5/5 reached it, but only 1/5 seeds
  ends with eval >= 475 (seeds 2 and 4 end at 133 / 210). Always show both columns.
- Headline rule: median eval-mean seed of each part -> Part 1 seed 1 (406.7 +- 111.9), Part 2 seed 3
  (490.0 +- 36.6). Show all 5 seeds (main_eval_hist_all_seeds.png) and the 5-seed table.
- V2 bias statistic: chi-square-like with k_eff ~ 1.3-2 (skewed null) -> z < 3 is a heuristic cut; the
  positive/negative controls carry the argument.

## Pong
- reward-to-go reset at every point (non-zero reward), Karpathy trick; keep --no-reset-at-point as the
  ablation flag. Same reward-to-go-without-gamma^t estimator as CartPole.
- lr deviates from 0.01 (sweep 1e-3 / 3e-4 / 1e-4); with Adam 0.01 would collapse.
- Part 2 baseline: learned V(s), separate --lr-value 1e-3, 3 regression steps per round.
- Synchronous rounds of 16 episodes per update; envs that finish early are stepped but their data is
  discarded (strictly on-policy). Truncation (ALE frame cap) treated as end of episode.
- Report last.pt as the primary evaluation (best.pt is selected on the noisy training average).
