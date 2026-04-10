"""
Cost-Aware Elimination + Gap-Cheap Side Observations (LCB-play).

Algorithm: at each round, compute confidence bounds on theta_i = mu_i + c_i.
  1. Eliminate arms whose LCB exceeds the best UCB.
  2. Play the most optimistic active arm (argmin LCB).
  3. Side-observe "cheap" arms whose observation cost is below their
     estimated gap to the played arm.
"""

import numpy as np
import math
from typing import Dict, Optional
from bandit_env import CostlyBanditEnv


class CostAwareElimLCB:
    """Cost-Aware Elimination with Gap-Cheap Side Observations.

    Parameters
    ----------
    env : CostlyBanditEnv
        The bandit environment to interact with.
    alpha : float
        Observation threshold multiplier. Side-observe arm i if
        cost[i] <= alpha * gap_i. Default 1.0 (original rule).
        Lower alpha = more conservative (fewer side observations).
    """

    def __init__(self, env: CostlyBanditEnv, alpha: float = 1.0):
        self.env = env
        self.K = env.K
        self.costs = env.costs.copy()
        self.alpha = alpha

    def run(self, T: int, verbose: bool = False) -> Dict:
        """Run the algorithm for T rounds.

        Returns
        -------
        dict with keys:
            cumulative_regret — array of length T
            arms_played       — array of length T
            mu_hat            — final empirical means
            N                 — observation counts per arm
            active            — arms remaining at termination
        """
        self.env.reset()
        K = self.K
        beta = math.log(2.0 * K * T ** 3)

        # Per-arm statistics
        N = np.zeros(K, dtype=int)
        sum_losses = np.zeros(K, dtype=float)
        mu_hat = np.zeros(K, dtype=float)
        active = list(range(K))

        regrets = np.zeros(T)
        arms_played = np.zeros(T, dtype=int)
        t = 0

        # ---- Warm start: pull each arm once ----
        for i in range(K):
            if t >= T:
                break
            result = self.env.pull(i)
            N[i] = 1
            sum_losses[i] = result["loss"]
            mu_hat[i] = sum_losses[i]
            regrets[t] = self.env.cumulative_regret
            arms_played[t] = i
            t += 1

        if verbose:
            print(f"Warm start done: t={t}, "
                  f"mu_hat={np.round(mu_hat, 4).tolist()}")

        # ---- Main loop ----
        while len(active) > 1 and t < T:
            # Compute confidence bounds for active arms
            theta_hat = {}
            rad = {}
            lcb = {}
            ucb = {}
            for i in active:
                theta_hat[i] = mu_hat[i] + self.costs[i]
                if N[i] > 0:
                    rad[i] = math.sqrt(2.0 * beta / N[i])
                else:
                    rad[i] = float("inf")
                lcb[i] = theta_hat[i] - rad[i]
                ucb[i] = theta_hat[i] + rad[i]

            # Elimination: keep arms whose LCB <= best UCB
            bestU = min(ucb[i] for i in active)
            prev_len = len(active)
            active = [i for i in active if lcb[i] <= bestU]

            if verbose and len(active) < prev_len:
                elim = sorted(set(range(K)) - set(active))
                print(f"  t={t}: eliminated to {len(active)} arms, "
                      f"active={active}")

            if len(active) <= 1:
                break

            # Play rule: most optimistic arm (lowest LCB)
            a_t = min(active, key=lambda i: lcb[i])

            # Gap-based cheap set: observe if cost[i] <= alpha * gap_i
            theta_hat_at = theta_hat[a_t]
            cheap_set = []
            for i in active:
                if i == a_t:
                    continue
                gap_i = theta_hat[i] - theta_hat_at
                if self.costs[i] <= self.alpha * gap_i:
                    cheap_set.append(i)

            # Execute: pull a_t, side-observe cheap arms
            subset = [a_t] + cheap_set
            result = self.env.step(subset, a_t)

            # Update statistics for all observed arms
            for arm, loss in result["observed_losses"].items():
                N[arm] += 1
                sum_losses[arm] += loss
                mu_hat[arm] = sum_losses[arm] / N[arm]

            regrets[t] = self.env.cumulative_regret
            arms_played[t] = a_t
            t += 1

        # ---- Commit phase: play the best remaining arm ----
        if t < T:
            if len(active) == 1:
                i_final = active[0]
            else:
                i_final = min(active, key=lambda i: mu_hat[i] + self.costs[i])

            if verbose:
                print(f"Commit: playing arm {i_final} for "
                      f"remaining {T - t} rounds")

            while t < T:
                result = self.env.pull(i_final)
                regrets[t] = self.env.cumulative_regret
                arms_played[t] = i_final
                t += 1

        return {
            "cumulative_regret": regrets,
            "arms_played": arms_played,
            "mu_hat": mu_hat.copy(),
            "N": N.copy(),
            "active": list(active),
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

    print("=" * 62)
    print(f"Running Cost-Aware Elim LCB  (T={T})")
    print("=" * 62)

    algo = CostAwareElimLCB(env)
    results = algo.run(T, verbose=True)

    print(f"\nFinal cumulative regret : {results['cumulative_regret'][-1]:.1f}")
    print(f"Observation counts      : {results['N'].tolist()}")
    print(f"Estimated mu            : "
          f"{np.round(results['mu_hat'], 4).tolist()}")
    print(f"True mu                 : {env.means.tolist()}")
    print(f"True theta              : {env.theta.tolist()}")
    print(f"Active arms remaining   : {results['active']}")

    # ------------------------------------------------------------------
    # Compare with UCB (m=1 baseline)
    # ------------------------------------------------------------------
    print()
    print("=" * 62)
    print("Comparison: UCB (m=1)  vs  Cost-Aware Elim LCB")
    print("=" * 62)

    from bandit_env import UCBCostly

    env2 = CostlyBanditEnv(
        K=5,
        costs=[0.1, 0.05, 0.3, 0.02, 0.15],
        means=[0.3, 0.5, 0.2, 0.6, 0.4],
        distribution="bernoulli",
        seed=42,
    )
    ucb = UCBCostly(env2, alpha=2.0)
    ucb_results = ucb.run(T)

    print(f"  UCB              final regret : "
          f"{ucb_results['cumulative_regret'][-1]:.1f}")
    print(f"  Cost-Aware Elim  final regret : "
          f"{results['cumulative_regret'][-1]:.1f}")
