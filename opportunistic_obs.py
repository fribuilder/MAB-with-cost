"""
Opportunistic Observation Algorithm for Multi-Arm Bandits with Costs.

The algorithm balances between playing the empirically best arm and
the UCB-optimal arm by opportunistically observing cheap arms when
the budget allows.

Key idea:
  - If the empirical best (i_emp) differs from UCB choice (j_ucb),
    and we can afford to observe some arms within the "gap budget",
    we play i_emp while side-observing the most optimistic arms.
  - Otherwise, we fall back to standard UCB play.
"""

import numpy as np
import math
from typing import Dict, List, Optional
from bandit_env import CostlyBanditEnv


class OpportunisticObs:
    """Opportunistic Observation Algorithm.

    Parameters
    ----------
    env : CostlyBanditEnv
        The bandit environment to interact with.
    """

    def __init__(self, env: CostlyBanditEnv):
        self.env = env
        self.K = env.K
        self.costs = env.costs.copy()

    def run(self, T: int, verbose: bool = False) -> Dict:
        """Run the algorithm for T rounds.

        Returns
        -------
        dict with keys:
            cumulative_regret — array of length T
            arms_played       — array of length T
            mu_hat            — final empirical means
            N                 — observation counts per arm
            total_observations — total number of observations made
        """
        self.env.reset()
        K = self.K
        costs = self.costs
        log_T = math.log(max(T, 2))

        # Per-arm statistics
        N = np.zeros(K, dtype=int)
        sum_losses = np.zeros(K, dtype=float)
        mu_hat = np.zeros(K, dtype=float)

        regrets = np.zeros(T)
        arms_played = np.zeros(T, dtype=int)
        total_observations = 0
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
            total_observations += 1
            t += 1

        if verbose:
            print(f"Warm start done: t={t}, "
                  f"mu_hat={np.round(mu_hat, 4).tolist()}")

        # ---- Main loop ----
        while t < T:
            # Compute estimates and confidence bounds
            theta_hat = np.zeros(K)
            rad = np.zeros(K)
            lcb = np.zeros(K)
            ucb = np.zeros(K)

            for i in range(K):
                theta_hat[i] = mu_hat[i] + costs[i]
                if N[i] > 0:
                    rad[i] = math.sqrt(2.0 * log_T / N[i])
                else:
                    rad[i] = float("inf")
                lcb[i] = theta_hat[i] - rad[i]
                ucb[i] = theta_hat[i] + rad[i]

            # Empirical best arm
            i_emp = int(np.argmin(theta_hat))

            # UCB choice (lowest LCB = most optimistic)
            j_ucb = int(np.argmin(lcb))

            # Check opportunistic observation condition
            if i_emp != j_ucb and lcb[i_emp] > lcb[j_ucb]:
                # Candidate set: arms with LCB below i_emp's LCB
                O = [j for j in range(K) if j != i_emp and lcb[j] < lcb[i_emp]]

                # Sort by LCB ascending
                O.sort(key=lambda j: lcb[j])

                # Greedy selection under budget
                budget = theta_hat[j_ucb] - theta_hat[i_emp]
                selected = []
                total_cost = 0.0

                for j in O:
                    if total_cost + costs[j] < budget:
                        selected.append(j)
                        total_cost += costs[j]
                    else:
                        break

                # if total_cost + costs[O[0]] < budget:
                #     selected.append(O[0])
                #     total_cost += costs[O[0]]

                if len(selected) >= 1:
                    # Opportunistic: play i_emp, observe selected arms
                    a_t = i_emp
                    S_t = selected
                else:
                    # Cannot afford, fall back to UCB
                    a_t = j_ucb
                    S_t = []
            else:
                # Standard UCB
                a_t = j_ucb
                S_t = []

            # Execute: play a_t, observe a_t and all arms in S_t
            subset = [a_t] + S_t
            result = self.env.step(subset, a_t)

            # Update statistics for all observed arms
            for arm, loss in result["observed_losses"].items():
                N[arm] += 1
                sum_losses[arm] += loss
                mu_hat[arm] = sum_losses[arm] / N[arm]

            total_observations += len(subset)
            regrets[t] = self.env.cumulative_regret
            arms_played[t] = a_t
            t += 1

            if verbose and t % max(1, T // 10) == 0:
                print(f"  t={t:>6d}  regret={self.env.cumulative_regret:>8.1f}  "
                      f"N={N.tolist()}  total_obs={total_observations}")

        return {
            "cumulative_regret": regrets,
            "arms_played": arms_played,
            "mu_hat": mu_hat.copy(),
            "N": N.copy(),
            "total_observations": total_observations,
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
    print(f"Running Opportunistic Observation  (T={T})")
    print("=" * 62)

    algo = OpportunisticObs(env)
    results = algo.run(T, verbose=True)

    print(f"\nFinal cumulative regret : {results['cumulative_regret'][-1]:.1f}")
    print(f"Observation counts      : {results['N'].tolist()}")
    print(f"Estimated mu            : "
          f"{np.round(results['mu_hat'], 4).tolist()}")
    print(f"True mu                 : {env.means.tolist()}")
    print(f"True theta              : {env.theta.tolist()}")
    print(f"Total observations      : {results['total_observations']}")

    # ------------------------------------------------------------------
    # Compare with UCB (m=1 baseline) and CostAwareElim
    # ------------------------------------------------------------------
    print()
    print("=" * 62)
    print("Comparison: UCB vs CostAwareElim vs OpportunisticObs")
    print("=" * 62)

    from bandit_env import UCBCostly
    from legacy.cost_aware_elim_lcb import CostAwareElimLCB

    env2 = CostlyBanditEnv(
        K=5,
        costs=[0.1, 0.05, 0.3, 0.02, 0.15],
        means=[0.3, 0.5, 0.2, 0.6, 0.4],
        distribution="bernoulli",
        seed=42,
    )
    ucb = UCBCostly(env2, alpha=2.0)
    ucb_results = ucb.run(T)

    env3 = CostlyBanditEnv(
        K=5,
        costs=[0.1, 0.05, 0.3, 0.02, 0.15],
        means=[0.3, 0.5, 0.2, 0.6, 0.4],
        distribution="bernoulli",
        seed=42,
    )
    cae = CostAwareElimLCB(env3)
    cae_results = cae.run(T)

    print(f"  UCB               final regret : "
          f"{ucb_results['cumulative_regret'][-1]:.1f}")
    print(f"  CostAwareElim     final regret : "
          f"{cae_results['cumulative_regret'][-1]:.1f}")
    print(f"  OpportunisticObs  final regret : "
          f"{results['cumulative_regret'][-1]:.1f}")
