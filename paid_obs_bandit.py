"""
Multiarmed Bandits with Paid Observations (Seldin et al., ICML 2014).

Implements Algorithm 2 from "Prediction with Limited Advice and
Multiarmed Bandits with Paid Observations".

The algorithm uses exponential weights (EXP3-style) with probabilistic
observation decisions. Each arm h is observed independently with
probability p_t(h) = min{1, sqrt(eta_t * q_t(h) / (2 * c(h)))}.
Unobserved losses are estimated via importance weighting:
    L_t^h = (ell_t^h / p_t(h)) * 1_t^h.

The learning rate eta_t is set according to Theorem 3 (two options):
  - 'simple'  : bound (3), always non-increasing, worst-case O((cN ln N)^{1/3} T^{2/3})
  - 'adaptive': bound (2), data-dependent, can be tighter under benign conditions

Note: Algorithm 2 allows playing an arm without observing it.
The played arm H_t is drawn from exponential weights q_t;
observation of each arm h (including H_t) is an independent coin flip
with probability p_t(h).
"""

import numpy as np
import math
from typing import Dict, Optional
from bandit_env import CostlyBanditEnv


class PaidObsBandit:
    """Algorithm 2: Multiarmed Bandits with Paid Observations.

    Parameters
    ----------
    env : CostlyBanditEnv
        The bandit environment.
    eta_mode : str
        Learning rate schedule:
        - 'simple'   : Theorem 3, bound (3).  Always non-increasing.
        - 'adaptive' : Theorem 3, bound (2).  Data-dependent, tighter.
    """

    def __init__(self, env: CostlyBanditEnv, eta_mode: str = "simple"):
        self.env = env
        self.K = env.K
        self.costs = env.costs.copy()
        self.eta_mode = eta_mode

    def run(self, T: int, verbose: bool = False) -> Dict:
        """Run Algorithm 2 for T rounds.

        Returns
        -------
        dict with keys:
            cumulative_regret — array of length T
            arms_played       — array of length T
            obs_counts        — number of times each arm was observed
            total_obs_cost    — total observation cost paid
            L_hat             — final cumulative estimated losses
        """
        env = self.env
        env.reset()
        K = self.K
        costs = self.costs
        rng = env.rng

        lnN = math.log(max(K, 2))
        # Constant alpha = (2 / (3 ln N))^{2/3}
        alpha = (2.0 / (3.0 * lnN)) ** (2.0 / 3.0)
        C_sum = float(np.sum(costs))        # Sigma_h c(h)
        sqrt_C_sum = math.sqrt(C_sum) if C_sum > 0 else 0.0

        # Per-arm cumulative estimated losses: L_hat_t(h) = sum_{s=1}^t L_s^h
        L_hat = np.zeros(K)

        regrets = np.zeros(T)
        arms_played = np.zeros(T, dtype=int)
        obs_counts = np.zeros(K, dtype=int)
        cumulative_regret = 0.0
        total_obs_cost = 0.0

        # For adaptive eta: cumulative sum of Sigma_h sqrt(q_s(h) * c(h))
        cum_weighted_cost = 0.0

        for t_idx in range(T):
            t = t_idx + 1  # 1-indexed round number

            # ---- Compute eta_t ----
            if self.eta_mode == "adaptive":
                # Bound (2): S_t = sqrt(C_sum) + cum_weighted_cost
                S_t = sqrt_C_sum + cum_weighted_cost
                denom = (S_t / alpha) ** (2/3) + math.sqrt(t / lnN)
            else:
                # Bound (3): simple, always non-increasing
                # denominator = t * sqrt(C_sum) / alpha + sqrt(t / ln N)
                denom = (t * sqrt_C_sum) ** 2/3 / alpha + math.sqrt(t / lnN)

            eta_t = 1.0 / denom if denom > 1e-15 else 1.0

            # ---- Compute q_t(h) = exp(-eta_t * L_hat(h)) / Z ----
            logits = -eta_t * L_hat
            logits -= np.max(logits)  # numerical stability
            weights = np.exp(logits)
            q_t = weights / np.sum(weights)

            # ---- Draw action H_t according to q_t and play it ----
            H_t = int(rng.choice(K, p=q_t))

            # ---- Compute observation probabilities p_t(h) ----
            p_t = np.ones(K)
            pos_cost = costs > 0
            p_t[pos_cost] = np.minimum(
                1.0,
                np.sqrt(eta_t * q_t[pos_cost] / (2.0 * costs[pos_cost]))
            )
            # Arms with cost 0 keep p_t = 1 (always observed for free)

            # ---- Sample observation decisions: 1_t^h ----
            obs_indicators = rng.random(K) < p_t
            # Always observe the played arm (no play without observation)
            obs_indicators[H_t] = True

            # ---- Sample losses and compute cost ----
            # Always sample played arm's loss (incurred regardless of observation)
            played_loss = env._sample_loss(H_t)

            # Observation cost: sum of c_h for observed arms
            obs_cost = float(np.sum(costs[obs_indicators]))
            total_obs_cost += obs_cost

            # ---- Update loss estimates: L_t^h = (ell_t^h / p_t(h)) * 1_t^h ----
            for h in range(K):
                if obs_indicators[h]:
                    if h == H_t:
                        loss_h = played_loss
                    else:
                        loss_h = env._sample_loss(h)
                    obs_counts[h] += 1
                    L_hat[h] += loss_h / p_t[h]

            # ---- Track regret ----
            # Regret = (played loss + observation cost) - theta*
            instant_regret = played_loss + obs_cost - env.theta_star
            cumulative_regret += instant_regret
            regrets[t_idx] = cumulative_regret
            arms_played[t_idx] = H_t

            # ---- Update adaptive tracking ----
            cum_weighted_cost += float(
                np.sum(np.sqrt(q_t * costs))
            )

            if verbose and t % max(1, T // 10) == 0:
                print(f"  t={t:>6d}  eta={eta_t:.6f}  "
                      f"regret={cumulative_regret:>8.1f}  "
                      f"obs={obs_counts.tolist()}")

        return {
            "cumulative_regret": regrets,
            "arms_played": arms_played,
            "obs_counts": obs_counts.copy(),
            "total_obs_cost": total_obs_cost,
            "L_hat": L_hat.copy(),
        }


# ======================================================================
# Demo
# ======================================================================

if __name__ == "__main__":
    env = CostlyBanditEnv(
        K=5,
        costs=[0.1, 0.05, 0.3, 0.02, 0.15],
        means=[0.3, 0.5, 0.2, 0.6, 0.4],
        distribution="bernoulli",
        seed=42,
    )
    T = 10000

    print("=" * 62)
    print("Environment")
    print("=" * 62)
    print(f"  K       = {env.K}")
    print(f"  costs   = {env.costs.tolist()}")
    print(f"  means   = {env.means.tolist()}")
    print(f"  theta   = {env.theta.tolist()}")
    print(f"  i*      = {env.i_star}  (theta* = {env.theta_star})")
    print(f"  gaps    = {np.round(env.gaps, 4).tolist()}")
    print()

    # ------------------------------------------------------------------
    # Run Algorithm 2 (simple eta)
    # ------------------------------------------------------------------
    print("=" * 62)
    print(f"Running Paid Obs Bandit [simple eta]  (T={T})")
    print("=" * 62)

    algo = PaidObsBandit(env, eta_mode="simple")
    results_simple = algo.run(T, verbose=True)

    print(f"\nFinal cumulative regret : {results_simple['cumulative_regret'][-1]:.1f}")
    print(f"Observation counts      : {results_simple['obs_counts'].tolist()}")
    print(f"Total observation cost  : {results_simple['total_obs_cost']:.1f}")

    # ------------------------------------------------------------------
    # Run Algorithm 2 (adaptive eta)
    # ------------------------------------------------------------------
    env2 = CostlyBanditEnv(
        K=5,
        costs=[0.1, 0.05, 0.3, 0.02, 0.15],
        means=[0.3, 0.5, 0.2, 0.6, 0.4],
        distribution="bernoulli",
        seed=42,
    )

    print()
    print("=" * 62)
    print(f"Running Paid Obs Bandit [adaptive eta]  (T={T})")
    print("=" * 62)

    algo2 = PaidObsBandit(env2, eta_mode="adaptive")
    results_adapt = algo2.run(T, verbose=True)

    print(f"\nFinal cumulative regret : {results_adapt['cumulative_regret'][-1]:.1f}")
    print(f"Observation counts      : {results_adapt['obs_counts'].tolist()}")
    print(f"Total observation cost  : {results_adapt['total_obs_cost']:.1f}")

    # ------------------------------------------------------------------
    # Compare with UCB baseline
    # ------------------------------------------------------------------
    print()
    print("=" * 62)
    print("Comparison")
    print("=" * 62)

    from bandit_env import UCBCostly

    env3 = CostlyBanditEnv(
        K=5,
        costs=[0.1, 0.05, 0.3, 0.02, 0.15],
        means=[0.3, 0.5, 0.2, 0.6, 0.4],
        distribution="bernoulli",
        seed=42,
    )
    ucb = UCBCostly(env3, alpha=2.0)
    ucb_results = ucb.run(T)

    print(f"  UCB              final regret : "
          f"{ucb_results['cumulative_regret'][-1]:.1f}")
    print(f"  Paid Obs (simple)  final regret : "
          f"{results_simple['cumulative_regret'][-1]:.1f}")
    print(f"  Paid Obs (adaptive) final regret: "
          f"{results_adapt['cumulative_regret'][-1]:.1f}")
