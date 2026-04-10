"""
m-ELIM: Successive Elimination with Fixed Observation Size m.

Implements Algorithm 1 (m-ELIM) from "Expert Advice with Costly Observations"
(Shuo, Lev, Aadirupa), Section 3.1.

Given K arms with observation costs p_i and loss means mu_i, the algorithm:
  1. Computes the theoretically optimal m (number of arms to observe per round)
  2. Runs successive elimination with groups of size m
  3. Eliminates suboptimal arms using confidence bounds on theta_i = mu_i + p_i

Optimal m computation:
  - Minimax (Corollary 1):  f(m) = a/sqrt(m) + b(m-1),  m* = (a/(2b))^{2/3}
  - Instance-dependent (Corollary 3): f(m) = a/m + b(m-1), m* = sqrt(a/b)
"""

import numpy as np
import math
from typing import Dict, List, Optional, Union
from bandit_env import CostlyBanditEnv, UCBCostly
import matplotlib.pyplot as plt

# ======================================================================
# Compute optimal m
# ======================================================================

def compute_best_m_minimax(K: int, T: int, p_bar: float) -> Dict:
    """Compute optimal m for minimax regret bound (Corollary 1, Theorem 2).

    Regret bound: f(m) = a * m^{-1/2} + b * (m - 1)
    where a = C * sqrt(K * T * log K),  b = p_bar * T.
    Unconstrained minimizer: m* = (a / (2b))^{2/3}.
    """
    C = 2.0 * math.sqrt(2)
    a = C * math.sqrt(K * T * math.log(max(K, 2)))
    b = p_bar * T

    if b <= 1e-12:
        return {"m": K, "m_star_real": float(K), "bound": a / math.sqrt(K),
                "a": a, "b": b, "method": "minimax"}

    # Evaluate f(m) for all m in {1, ..., K} and pick the minimizer
    best_m, best_val = 1, float("inf")
    for m in range(1, K + 1):
        val = a / math.sqrt(m) + b * (m - 1)
        if val < best_val:
            best_val = val
            best_m = m

    m_star_real = (a / (2.0 * b)) ** (2.0 / 3.0)
    return {"m": best_m, "m_star_real": m_star_real, "bound": best_val,
            "a": a, "b": b, "method": "minimax"}


def compute_best_m_instance(K: int, T: int, p_bar: float,
                            gaps: np.ndarray) -> Dict:
    """Compute optimal m for instance-dependent bound (Corollary 3, Theorem 4).

    Regret bound: f(m) = a / m + b * (m - 1) + 2
    where a = C * log(4 K^2 T^2) * H,  b = p_bar * T,
          H = sum_{i : Delta_i > 0} 1 / Delta_i.
    Unconstrained minimizer: m* = sqrt(a / b).
    """
    C = 48.0
    H = sum(1.0 / g for g in gaps if g > 1e-12)
    L = math.log(4.0 * K ** 2 * T ** 2)
    a = C * L * H
    b = p_bar * T

    if b <= 1e-12:
        return {"m": K, "m_star_real": float(K), "bound": a / K + 2,
                "a": a, "b": b, "H": H, "method": "instance-dependent"}

    # Evaluate f(m) for all m in {1, ..., K} and pick the minimizer
    best_m, best_val = 1, float("inf")
    for m in range(1, K + 1):
        val = a / m + b * (m - 1)
        if val < best_val:
            best_val = val
            best_m = m

    m_star_real = math.sqrt(a / b) if a > 0 else 1.0
    return {"m": best_m, "m_star_real": m_star_real, "bound": best_val + 2,
            "a": a, "b": b, "H": H, "method": "instance-dependent"}


# ======================================================================
# m-ELIM algorithm (Algorithm 1)
# ======================================================================

class MElim:
    """m-ELIM: Successive Elimination with fixed observation size m.

    Algorithm 1 from the paper.  Maintains an active set A = [K].
    Proceeds in stages r = 1, 2, ... with target accuracy eps_r = 2^{-r}.
    In each stage, partitions A into groups of size <= m, observes each
    group for n_r rounds (round-robin play within each group), then
    eliminates arms whose lower confidence bound exceeds the best upper
    confidence bound.

    Parameters
    ----------
    env : CostlyBanditEnv
    m : int or None
        Number of experts to observe per round.  If None, computed from
        instance parameters via Corollary 3.
    """

    def __init__(self, env: CostlyBanditEnv, m: Optional[int] = None):
        self.env = env
        self.K = env.K
        self.costs = env.costs.copy()
        self.p_bar = float(np.max(self.costs))
        self._m_given = m

    def _resolve_m(self, T: int) -> int:
        if self._m_given is not None:
            return min(self.K, max(1, self._m_given))
        info = compute_best_m_instance(self.K, T, self.p_bar, self.env.gaps)
        return info["m"]

    def run(self, T: int, verbose: bool = False) -> Dict:
        """Run m-ELIM for T rounds.

        Parameters
        ----------
        T : int
            Time horizon (number of rounds).
        verbose : bool
            Print stage-level progress.

        Returns
        -------
        dict with keys:
            cumulative_regret — array of length T
            arms_played       — array of length T
            mu_hat            — final empirical means
            O                 — observation counts per arm
            m                 — observation budget used
            active            — arms remaining at termination
        """
        self.env.reset()
        m = self._resolve_m(T)

        # Per-arm statistics
        O = np.zeros(self.K, dtype=int)            # observation counts
        sum_losses = np.zeros(self.K, dtype=float)
        mu_hat = np.zeros(self.K, dtype=float)
        active = list(range(self.K))

        L = math.log(4.0 * self.K ** 2 * T ** 2)
        regrets = np.zeros(T)
        arms_played = np.zeros(T, dtype=int)
        t = 0  # global round counter (0-indexed)

        stage = 0
        while len(active) > 1 and t < T:
            stage += 1
            eps_r = 2.0 ** (-stage)
            n_r = math.ceil(2.0 * L / eps_r ** 2)

            # Partition active set into groups of size at most m
            groups = [active[i:i + m] for i in range(0, len(active), m)]

            if verbose:
                print(f"Stage {stage}: eps={eps_r:.6f}, n_r={n_r}, "
                      f"|A|={len(active)}, #groups={len(groups)}, m={m}")

            # --- Observe each group for n_r rounds ---
            broke = False
            for G in groups:
                rr_idx = 0  # round-robin index within group
                for _ in range(n_r):
                    if t >= T:
                        broke = True
                        break

                    played = G[rr_idx % len(G)]
                    rr_idx += 1

                    result = self.env.step(G, played)

                    # Update statistics for every observed arm
                    for arm, loss in result["observed_losses"].items():
                        O[arm] += 1
                        sum_losses[arm] += loss
                        mu_hat[arm] = sum_losses[arm] / O[arm]

                    regrets[t] = self.env.cumulative_regret
                    arms_played[t] = played
                    t += 1

                if broke:
                    break
            if broke:
                break

            # --- Elimination step ---
            theta_hat = {}
            rad = {}
            for i in active:
                if O[i] > 0:
                    theta_hat[i] = mu_hat[i] + self.costs[i]
                    rad[i] = math.sqrt(L / (2.0 * O[i]))
                else:
                    theta_hat[i] = float("inf")
                    rad[i] = float("inf")

            # Best arm = lowest optimistic estimate (upper confidence bound)
            b_arm = min(active, key=lambda i: theta_hat[i] + rad[i])
            threshold = theta_hat[b_arm] + rad[b_arm]

            new_active = [i for i in active
                          if theta_hat[i] - rad[i] <= threshold]

            if verbose and len(new_active) < len(active):
                elim = sorted(set(active) - set(new_active))
                print(f"  Eliminated arms {elim}, "
                      f"remaining {new_active}  (t={t})")

            active = new_active

        # --- Exploitation phase: play the surviving arm ---
        if t < T:
            if len(active) == 1:
                arm = active[0]
            else:
                # Pick arm with lowest empirical theta
                arm = min(active, key=lambda i: mu_hat[i] + self.costs[i])

            if verbose:
                print(f"Exploitation: playing arm {arm} for "
                      f"remaining {T - t} rounds")

            while t < T:
                result = self.env.step([arm], arm)
                regrets[t] = self.env.cumulative_regret
                arms_played[t] = arm
                t += 1

        return {
            "cumulative_regret": regrets,
            "arms_played": arms_played,
            "mu_hat": mu_hat.copy(),
            "O": O.copy(),
            "m": m,
            "active": list(active),
        }


# ======================================================================
# Run m-ELIM for all budgets and pick the empirically best m
# ======================================================================

def run_melim_all_budgets(
    K: int,
    costs: List[float],
    means: List[float],
    T: int,
    distribution: Union[str, List[str]] = "bernoulli",
    dist_params: Union[None, dict, List[dict]] = None,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> Dict:
    """Run m-ELIM for every observation budget m in {1, ..., K}.

    Each m gets a fresh environment with the same seed so results are
    directly comparable.  Returns the results for all m and identifies
    the one with the lowest final cumulative regret.

    Parameters
    ----------
    K, costs, means, T, distribution, dist_params, seed, verbose
        Same as CostlyBanditEnv / MElim.

    Returns
    -------
    dict with:
        results_by_m  — dict mapping m -> MElim.run() output
        final_regrets — dict mapping m -> final cumulative regret
        best_m        — m with lowest final regret
        best_regret   — lowest final regret achieved
    """
    results_by_m = {}
    final_regrets = {}

    for m in range(1, K + 1):
        if verbose:
            print(f"\n{'='*60}")
            print(f"Running m-ELIM with m={m}")
            print(f"{'='*60}")

        env = CostlyBanditEnv(
            K=K,
            costs=costs,
            means=means,
            distribution=distribution,
            dist_params=dist_params,
            seed=seed,
        )
        algo = MElim(env, m=m)
        result = algo.run(T, verbose=verbose)
        results_by_m[m] = result
        final_regrets[m] = result["cumulative_regret"][-1]

    best_m = min(final_regrets, key=final_regrets.get)

    if verbose:
        print(f"\n{'='*60}")
        print("SUMMARY: Final cumulative regrets for all m values:")
        for m in sorted(final_regrets):
            marker = "  <-- BEST" if m == best_m else ""
            print(f"  m={m}: {final_regrets[m]:>10.1f}{marker}")
        print(f"{'='*60}")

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
    # Same 5-arm instance as bandit_env.py demo
    # env = CostlyBanditEnv(
    #     K=5,
    #     costs=[0.05, 0.05, 0.05, 0.05, 0.05],
    #     means=[0.3, 0.5, 0.2, 0.6, 0.4],
    #     distribution="bernoulli",
    #     seed=40,
    # )
    # T = 500000

    # print("=" * 62)
    # print("Environment")
    # print("=" * 62)
    # print(f"  K       = {env.K}")
    # print(f"  costs   = {env.costs.tolist()}")
    # print(f"  means   = {env.means.tolist()}")
    # print(f"  theta   = {env.theta.tolist()}")
    # print(f"  i*      = {env.i_star}  (theta* = {env.theta_star})")
    # print(f"  gaps    = {np.round(env.gaps, 4).tolist()}")
    # print(f"  p_bar   = {float(np.max(env.costs))}")
    # print()


    # ------------------------------------------------------------------
    # Run m-ELIM for all m, pick empirically best
    # ------------------------------------------------------------------
    # print()
    # print("=" * 62)
    # print(f"Running m-ELIM for all m in {{1, ..., {env.K}}}")
    # print("=" * 62)

    # melim_results = run_melim_all_budgets(
    #     K=env.K,
    #     costs=env.costs.tolist(),
    #     means=env.means.tolist(),
    #     T=T,
    #     distribution="bernoulli",
    #     seed=42,
    #     verbose=True,
    # )

    # best_m = melim_results["best_m"]
    # best_result = melim_results["results_by_m"][best_m]

    # print(f"\nBest m (empirical): m={best_m}")
    # print(f"Final cumulative regret : {melim_results['best_regret']:.1f}")
    # print(f"Active arms remaining   : {best_result['active']}")

    # # ------------------------------------------------------------------
    # # Compare best m-ELIM against UCB
    # # ------------------------------------------------------------------
    # print()
    # print("=" * 62)
    # print("Comparison: UCB  vs  best m-ELIM")
    # print("=" * 62)

    # from bandit_env import UCBCostly

    # env_ucb = CostlyBanditEnv(
    #     K=5,
    #     costs=[0.05, 0.05, 0.05, 0.05, 0.05],
    #     means=[0.3, 0.5, 0.2, 0.6, 0.4],
    #     distribution="bernoulli",
    #     seed=40,
    # )

    # ucb = UCBCostly(env_ucb, alpha=2.0)
    # ucb_results = ucb.run(T)

    # print(f"\n  UCB              final regret : {ucb_results['cumulative_regret'][-1]:.1f}")
    # print(f"  m-ELIM (best m={best_m}) final regret : {melim_results['best_regret']:.1f}")
    # print()
    # print("  m-ELIM regrets by m:")
    # for m in sorted(melim_results["final_regrets"]):
    #     marker = "  <-- best" if m == best_m else ""
    #     print(f"    m={m}: {melim_results['final_regrets'][m]:>10.1f}{marker}")


    # ------------------------------------------------------------------
    # Avewrage plot of the comparison between best m-ELIM against UCB
    # ------------------------------------------------------------------
    from collections import deque

    WINDOW = 50   # rolling window size for arm-diversity count

    def rolling_diversity(arms, window):
        """Number of distinct arms in the last `window` rounds (O(T) via deque)."""
        K_loc = int(arms.max()) + 1
        cnt   = np.zeros(K_loc, dtype=int)
        n_uniq = 0
        q      = deque()
        div    = np.empty(len(arms), dtype=int)
        for t, a in enumerate(arms):
            if cnt[a] == 0:
                n_uniq += 1
            cnt[a] += 1
            q.append(a)
            if len(q) > window:
                old = q.popleft()
                cnt[old] -= 1
                if cnt[old] == 0:
                    n_uniq -= 1
            div[t] = n_uniq
        return div

    T = 500000
    m_lim_average = []
    ucb_average = []
    m_lim_div = []
    ucb_div = []
    for i in range(10):

        env = CostlyBanditEnv(
            K=5,
            costs=[0.05, 0.05, 0.05, 0.05, 0.05],
            means=[0.3, 0.5, 0.2, 0.6, 0.4],
            distribution="bernoulli",
            seed=40,
        )

        melim_results = run_melim_all_budgets(
            K=env.K,
            costs=env.costs.tolist(),
            means=env.means.tolist(),
            T=T,
            distribution="bernoulli",
            seed=42,
            verbose=True,
        )

        best_r = melim_results['results_by_m'][melim_results['best_m']]
        m_lim_average.append(best_r['cumulative_regret'])
        m_lim_div.append(rolling_diversity(best_r['arms_played'], WINDOW))

        env_ucb = CostlyBanditEnv(
        K=5,
        costs=[0.05, 0.05, 0.05, 0.05, 0.05],
        means=[0.3, 0.5, 0.2, 0.6, 0.4],
        distribution="bernoulli",
        seed=40,
        )

        ucb = UCBCostly(env_ucb, alpha=2.0)
        ucb_results = ucb.run(T)
        ucb_average.append(ucb_results['cumulative_regret'])
        ucb_div.append(rolling_diversity(ucb_results['arms_played'], WINDOW))

    ucb_average   = np.mean(ucb_average,   axis=0)
    m_lim_average = np.mean(m_lim_average, axis=0)
    ucb_div_mean   = np.mean(ucb_div,   axis=0)
    m_lim_div_mean = np.mean(m_lim_div, axis=0)

    fig, (ax_reg, ax_div) = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True,
        gridspec_kw={"hspace": 0.08},
    )
    fig.suptitle("m-ELIM vs UCB  (averaged over 10 trials)", fontsize=12)

    ts = range(0, T)
    ax_reg.plot(ts, m_lim_average, label="m-ELIM")
    ax_reg.plot(ts, ucb_average,   label="UCB")
    ax_reg.set_ylabel("Cumulative regret")
    ax_reg.legend()
    ax_reg.grid()

    ax_div.plot(ts, m_lim_div_mean, label="m-ELIM")
    ax_div.plot(ts, ucb_div_mean,   label="UCB")
    ax_div.axhline(1, color="grey", linewidth=0.8, linestyle="--",
                   label="1 arm (committed)")
    ax_div.set_xlabel("Time")
    ax_div.set_ylabel(f"Distinct arms played\n(last {WINDOW} rounds)")
    ax_div.set_ylim(0, env.K + 0.5)
    ax_div.legend()
    ax_div.grid()

    plt.savefig("m_selection_comparison.png", dpi=150)
    plt.show()
