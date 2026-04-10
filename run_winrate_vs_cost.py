"""
Win-rate comparison of UCB, EXP3, m-EXP3 (best m), m-ELIM (best m) as the
largest arm cost (c_max) varies.

For each c_max in C_MAX_VALUES:
  - Losses (means) are sampled uniformly from [0.9, 1.0]   (fixed range)
  - Costs  (obs. costs) are sampled uniformly from [c_max - 0.1, c_max]
  - N_TRIALS independent trials are run
  - In each trial one random instance (same costs/means for all algos) is used;
    the algorithm with the lowest *final* cumulative regret wins
  - Win rate = fraction of trials each algorithm wins (ties split equally)

X-axis : largest arm cost  c_max
Y-axis : win rate per algorithm
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bandit_env import CostlyBanditEnv, UCBCostly, EXP3Costly
from mexp3_bandit import run_mexp3_all_budgets
from m_selection import run_melim_all_budgets

# ======================================================================
# Configuration
# ======================================================================

T            = 5_000        # time horizon per trial
N_TRIALS     = 200          # independent repetitions per c_max value
K            = 15            # number of arms
MASTER_SEED  = 2025

LOSS_LOW     = 0.9          # lower bound of loss (mean) range  — fixed
LOSS_HIGH    = 1.0          # upper bound of loss (mean) range  — fixed
COST_WIDTH   = 0.1          # width of cost range: [c_max - 0.1,  c_max]

# c_max values to sweep (largest arm cost)
C_MAX_VALUES = np.round(np.arange(0.01, 0.1, 0.01), 2).tolist()

ALGO_NAMES  = ["UCB", "EXP3", "m-EXP3 (best m)", "m-ELIM (best m)"]
COLORS      = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
MARKERS     = ["o", "s", "^", "D"]
LINESTYLES  = ["-", "--", "-.", ":"]


# ======================================================================
# Instance generator
# ======================================================================

def generate_instance(K: int, c_max: float, rng: np.random.Generator):
    """Sample means ~ U(LOSS_LOW, LOSS_HIGH) and costs ~ U(c_max-0.1, c_max)."""
    means = rng.uniform(LOSS_LOW, LOSS_HIGH, size=K)
    costs = rng.uniform(max(0.0, c_max - COST_WIDTH), c_max, size=K)
    return means.tolist(), costs.tolist()


# ======================================================================
# Per-algorithm runners  (return final cumulative regret — scalar)
# ======================================================================

def run_ucb(K, costs, means, T, seed):
    env = CostlyBanditEnv(K=K, costs=costs, means=means,
                          distribution="bernoulli", seed=seed)
    return float(UCBCostly(env, alpha=2.0).run(T)["cumulative_regret"][-1])


def run_exp3(K, costs, means, T, seed):
    env = CostlyBanditEnv(K=K, costs=costs, means=means,
                          distribution="bernoulli", seed=seed)
    return float(EXP3Costly(env, T=T).run(T)["cumulative_regret"][-1])


def run_mexp3_best(K, costs, means, T, seed):
    res = run_mexp3_all_budgets(
        K=K, costs=costs, means=means, T=T,
        distribution="bernoulli", seed=seed,
    )
    return float(res["results_by_m"][res["best_m"]]["cumulative_regret"][-1])


def run_melim_best(K, costs, means, T, seed):
    res = run_melim_all_budgets(
        K=K, costs=costs, means=means, T=T,
        distribution="bernoulli", seed=seed,
    )
    return float(res["results_by_m"][res["best_m"]]["cumulative_regret"][-1])


RUNNERS = [run_ucb, run_exp3, run_mexp3_best, run_melim_best]


# ======================================================================
# Main
# ======================================================================

def main():
    master_rng = np.random.default_rng(MASTER_SEED)

    n_algos  = len(ALGO_NAMES)
    n_cmax   = len(C_MAX_VALUES)

    # win_counts[algo_idx, cmax_idx] — accumulated (fractional) wins
    win_counts = np.zeros((n_algos, n_cmax), dtype=float)

    for ci, c_max in enumerate(C_MAX_VALUES):
        cost_low = max(0.0, c_max - COST_WIDTH)
        print(f"\nc_max = {c_max:.2f}  "
              f"costs ~ U({cost_low:.2f}, {c_max:.2f})  "
              f"losses ~ U({LOSS_LOW}, {LOSS_HIGH})")

        for trial in range(N_TRIALS):
            means, costs = generate_instance(K, c_max, master_rng)
            seed = int(master_rng.integers(0, 2**31))

            final_regrets = np.array([
                runner(K, costs, means, T, seed)
                for runner in RUNNERS
            ])

            # Find winner(s); split credit equally among ties
            min_r  = final_regrets.min()
            tied   = np.isclose(final_regrets, min_r)
            credit = tied / tied.sum()          # fractional win per algo
            win_counts[:, ci] += credit

            if (trial + 1) % 50 == 0:
                print(f"  trial {trial+1:>3d}/{N_TRIALS}  "
                      f"regrets = {[f'{r:.1f}' for r in final_regrets]}")

    win_rates = win_counts / N_TRIALS           # shape (n_algos, n_cmax)

    # ------------------------------------------------------------------
    # Print summary table
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"Win rates  (K={K}, T={T}, {N_TRIALS} trials/point)")
    header = f"{'c_max':>8s}" + "".join(f"{c:>8.2f}" for c in C_MAX_VALUES)
    print(header)
    print("-" * len(header))
    for ai, name in enumerate(ALGO_NAMES):
        row = f"{name:>8s}" + "".join(f"{win_rates[ai, ci]:>8.3f}"
                                       for ci in range(n_cmax))
        print(row)

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))

    for ai, algo_name in enumerate(ALGO_NAMES):
        ax.plot(
            C_MAX_VALUES, win_rates[ai],
            color=COLORS[ai], marker=MARKERS[ai], linestyle=LINESTYLES[ai],
            linewidth=2, markersize=7, label=algo_name,
        )

    ax.set_xlabel("Largest arm cost  $c_{\\mathrm{max}}$", fontsize=12)
    ax.set_ylabel("Win rate  (fraction of trials)", fontsize=12)
    ax.set_title(
        f"Algorithm Win Rate vs. Largest Arm Cost\n"
        f"K={K}, T={T:,}, {N_TRIALS} trials/point  |  "
        f"losses ~ U({LOSS_LOW}, {LOSS_HIGH}),  "
        f"costs ~ U($c_{{\\mathrm{{max}}}}$−{COST_WIDTH}, $c_{{\\mathrm{{max}}}}$)",
        fontsize=11,
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(min(C_MAX_VALUES) - 0.02, max(C_MAX_VALUES) + 0.02)
    ax.set_ylim(-0.02, 1.05)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))

    fig.tight_layout()
    out_path = "winrate_vs_cost.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved  →  {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
