"""
m-EXP3 (play-then-observe) algorithm for costly bandits.

Based on Algorithm 1 from the provided pseudocode:
    - At each round, play one arm according to q_t, then observe m arms total.
    - Forms unbiased loss estimators accounting for observation probabilities.
    - Optimizes over all observation budgets m ∈ {1, ..., K}.
"""

import numpy as np
from typing import List, Optional, Dict, Union
from bandit_env import CostlyBanditEnv


class mEXP3Costly:
    """m-EXP3 algorithm (play-then-observe) for costly bandits.

    At each round t:
      1. Compute mixed selection probabilities: q_i(t) = w_i(t) / sum_j w_j(t)
      2. Sample arm I_t ~ q_t (the played arm).
      3. Sample U_t subset [K] \\ {I_t} uniformly at random with |U_t| = m-1.
      4. Set S_t = {I_t} union U_t (observe m arms total).
      5. For each arm i, compute observation probability:
         o_i(i) = Pr(i in S_t | q_t) = q_i + (1 - q_i) * (m-1) / (K-1)
      6. Form unbiased loss estimator:
         l_hat_i(t) = l_i(t) * 1[i in S_t] / o_i(i)
      7. Define combined cost estimator:
         L_hat_i(t) = l_hat_i(t) + c_i
      8. Update weights:
         log w_i <- log w_i - eta * L_hat_i(t)

    Parameters
    ----------
    env : CostlyBanditEnv
        The bandit environment to interact with.
    m : int
        Observation budget (number of arms to observe per round).
        Must satisfy 1 <= m <= K.
    eta : float, optional
        Learning rate for the exponential weight update.
        Auto-tuned from T if not provided.
    T : int, optional
        Horizon used for auto-tuning eta (ignored if eta is given).
    """

    def __init__(
        self,
        env: CostlyBanditEnv,
        m: int,
        eta: Optional[float] = None,
        T: Optional[int] = None,
    ):
        assert 1 <= m <= env.K, f"m must be in {{1, ..., K}}, got m={m}, K={env.K}"
        self.env = env
        self.K = env.K
        self.m = m
        self.costs = env.costs.copy()

        if eta is None:
            if T is None:
                raise ValueError(
                    "Provide T for auto-tuning, or supply eta explicitly."
                )
            # Standard EXP3 tuning
            gamma = min(
                1.0,
                np.sqrt(self.K * np.log(self.K) / ((np.e - 1.0) * T)),
            )
            self.eta = gamma / self.K
        else:
            self.eta = eta

        self.reset()

    def reset(self):
        """Reset algorithm state (also resets the environment)."""
        self.env.reset()
        self.log_weights = np.zeros(self.K, dtype=float)
        self.t = 0
        return self

    def _probabilities(self) -> np.ndarray:
        """Compute current mixed selection probability vector q_t."""
        lw = self.log_weights - self.log_weights.max()
        w = np.exp(lw)
        return w / w.sum()

    def run(self, T: int, verbose: bool = False) -> Dict:
        """Run m-EXP3 for T rounds.

        Parameters
        ----------
        T : int
            Number of rounds.
        verbose : bool
            Print progress every T/10 rounds.

        Returns
        -------
        dict with:
            cumulative_regret — array of shape (T,) tracking regret over time
            arms_played       — array of shape (T,) of arms played
            probabilities     — final selection probability vector
        """
        regrets = np.zeros(T)
        arms_played = np.zeros(T, dtype=int)

        for t_idx in range(T):
            q = self._probabilities()

            # Step 1-2: Sample I_t ~ q (the arm to play)
            played_arm = int(self.env.rng.choice(self.K, p=q))

            # Step 3: Sample U_t ⊆ [K]\{I_t} uniformly with |U_t| = m-1
            if self.m == 1:
                observed_set = [played_arm]
            else:
                remaining_arms = np.delete(np.arange(self.K), played_arm)
                sampled_arms = self.env.rng.choice(
                    remaining_arms, size=self.m - 1, replace=False
                )
                observed_set = [played_arm] + list(sampled_arms)

            # Step 4: Observe losses via env.step()
            result = self.env.step(observed_set, played_arm)

            # Step 5: Compute observation probabilities
            # o_i = Pr(i ∈ S_t | q_t)
            # For i = I_t: o_i = 1 (always observed)
            # For i ≠ I_t: o_i = (m-1) / (K-1) (sampled uniformly)
            # Equivalently: o_i = q_i + (1 - q_i) * (m-1) / (K-1)
            if self.K == 1:
                o = np.ones(self.K)
            else:
                o = q + (1.0 - q) * (self.m - 1) / (self.K - 1)

            # Step 6: Form unbiased loss estimators
            # ℓ̂_i = ℓ_i * 1[i ∈ S_t] / o_i
            loss_hat = np.zeros(self.K)
            for i in range(self.K):
                if i in observed_set:
                    loss_hat[i] = result["observed_losses"][i] / o[i]

            # Step 7: Define combined cost estimator
            # L̂_i = ℓ̂_i + c_i
            L_hat = loss_hat + self.costs

            # Step 8: Update weights for all arms
            self.log_weights -= self.eta * L_hat

            self.t += 1
            regrets[t_idx] = self.env.cumulative_regret
            arms_played[t_idx] = played_arm

            if verbose and (t_idx + 1) % max(1, T // 10) == 0:
                print(
                    f"  t={t_idx+1:>6d}  "
                    f"regret={self.env.cumulative_regret:>8.1f}  "
                    f"m={self.m}  q={np.round(q, 3).tolist()}"
                )

        return {
            "cumulative_regret": regrets,
            "arms_played": arms_played,
            "probabilities": self._probabilities(),
        }


def run_mexp3_all_budgets(
    K: int,
    costs: List[float],
    means: List[float],
    T: int,
    distribution: Union[str, List[str]] = "bernoulli",
    dist_params: Union[None, dict, List[dict]] = None,
    seed: Optional[int] = None,
    verbose: bool = False,
    eta: Optional[float] = None,
) -> Dict:
    """Run m-EXP3 for all observation budgets m ∈ {1, ..., K}.

    For each m, creates a fresh environment and runs m-EXP3 independently.
    Returns regrets for all m and identifies the best-performing budget.

    Parameters
    ----------
    K : int
        Number of arms.
    costs : list of float
        Observation costs.
    means : list of float
        Mean losses.
    T : int
        Time horizon.
    distribution : str or list of str, optional
        Loss distribution (default 'bernoulli').
    dist_params : dict or list of dict, optional
        Distribution parameters.
    seed : int, optional
        Random seed for reproducibility.
    verbose : bool
        Print detailed progress (default False).

    Returns
    -------
    dict with:
        results_by_m     — dict mapping m -> algorithm results
        final_regrets    — dict mapping m -> final cumulative regret
        best_m           — observation budget with lowest final regret
        best_regret      — lowest final regret achieved
    """
    results_by_m = {}
    final_regrets = {}

    for m in range(1, K + 1):
        if verbose:
            print(f"\n{'='*70}")
            print(f"Running m-EXP3 with m={m}")
            print(f"{'='*70}")

        # Create fresh environment for this m
        env = CostlyBanditEnv(
            K=K,
            costs=costs,
            means=means,
            distribution=distribution,
            dist_params=dist_params,
            seed=seed,  # Use same seed for fair comparison
        )

        algo = mEXP3Costly(env, m=m, T=T, eta=eta)
        results = algo.run(T=T, verbose=verbose)
        results_by_m[m] = results
        final_regrets[m] = results["cumulative_regret"][-1]

    # Find best m
    best_m = min(final_regrets, key=final_regrets.get)

    if verbose:
        print(f"\n{'='*70}")
        print("SUMMARY: Final cumulative regrets for all m values:")
        for m in sorted(final_regrets.keys()):
            marker = " <-- BEST" if m == best_m else ""
            print(f"  m={m}: {final_regrets[m]:>10.1f}{marker}")
        print(f"{'='*70}")

    return {
        "results_by_m": results_by_m,
        "final_regrets": final_regrets,
        "best_m": best_m,
        "best_regret": final_regrets[best_m],
    }


# ======================================================================
# Demo
# ======================================================================
if __name__ == "__main__":
    # Example: 5 arms
    #   Arm:     0      1      2      3      4
    #   mu_i:  0.3    0.5    0.2    0.6    0.4
    #   p_i:   0.1    0.05   0.3    0.02   0.15
    #   theta: 0.4    0.55   0.5    0.62   0.55
    #   Best arm: 0 with theta* = 0.4

    K = 5
    costs = [0.1, 0.05, 0.3, 0.02, 0.15]
    means = [0.3, 0.5, 0.2, 0.6, 0.4]
    T = 10000
    seed = 42

    print("="*70)
    print("m-EXP3 Bandit Algorithm: Testing All Observation Budgets")
    print("="*70)
    print(f"Arms: {K}, Time horizon: {T}")
    print(f"Costs (p_i): {costs}")
    print(f"Means (mu_i): {means}")
    print()

    # Run m-EXP3 for all budgets
    results = run_mexp3_all_budgets(
        K=K,
        costs=costs,
        means=means,
        T=T,
        distribution="bernoulli",
        seed=seed,
        verbose=True,
    )

    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(f"\nBest observation budget: m={results['best_m']}")
    print(f"Best final regret: {results['best_regret']:.1f}")
    print(f"\nFinal regrets for all m:")
    for m in sorted(results['final_regrets'].keys()):
        marker = " <-- BEST" if m == results['best_m'] else ""
        print(f"  m={m}: {results['final_regrets'][m]:>10.1f}{marker}")
