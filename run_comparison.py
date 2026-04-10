"""
Comparison: UCB vs EXP3 vs m-EXP3 (best m) vs m-ELIM (best m).

For each K in {5, 10, 15, 50}:
  - Randomly generate costs (p_i) and means (mu_i) in [0, 1].
  - Run all four algorithms, averaged over N_TRIALS independent trials.
  - Plot cumulative regret curves with ±1 std shaded bands.

m-EXP3 and m-ELIM use the empirical-best-m selection functions in
mexp3_bandit.py and m_selection.py respectively: each internally tries
every m in {1, ..., K} and returns the trajectory for the m that
achieved the lowest final regret on that trial.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bandit_env import CostlyBanditEnv, UCBCostly, EXP3Costly
from mexp3_bandit import run_mexp3_all_budgets
from m_selection import run_melim_all_budgets
from opportunistic_obs import OpportunisticObs

# ======================================================================
# Configuration
# ======================================================================

T            = 10_000       # time horizon
N_TRIALS     = 10           # independent repetitions (averaged for plots)
K_VALUES     = [5, 10, 15, 50]  # arm counts to compare

INSTANCE_SEED    = 42       # seed for generating random arm parameters
TRIAL_BASE_SEED  = 1000     # trial t uses seed TRIAL_BASE_SEED + t * 97

ALGO_NAMES  = ["UCB", "EXP3", "m-EXP3 (best m)", "m-ELIM (best m)", "OpportunisticObs"]
COLORS      = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
LINESTYLES  = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]


# ======================================================================
# Random instance generation
# ======================================================================

def generate_instance(K: int, seed: int):
    """Uniformly sample means in [0.1, 0.9] and costs in [0.01, 0.5]."""
    rng = np.random.default_rng(seed)
    means = rng.uniform(0.4, 0.5, size=K)
    costs = rng.uniform(0.01, 0.04, size=K)
    return means.tolist(), costs.tolist()


# ======================================================================
# Per-algorithm runners  (each returns a cumulative-regret array of length T)
# ======================================================================

def run_ucb(K, costs, means, T, seed):
    env = CostlyBanditEnv(K=K, costs=costs, means=means,
                          distribution="bernoulli", seed=seed)
    return UCBCostly(env, alpha=2.0).run(T)["cumulative_regret"]


def run_exp3(K, costs, means, T, seed):
    env = CostlyBanditEnv(K=K, costs=costs, means=means,
                          distribution="bernoulli", seed=seed)
    return EXP3Costly(env, T=T).run(T)["cumulative_regret"]


def run_mexp3_best(K, costs, means, T, seed):
    """Try all m in {1,...,K}; return the trajectory of the best m."""
    res = run_mexp3_all_budgets(
        K=K, costs=costs, means=means, T=T,
        distribution="bernoulli", seed=seed,
    )
    return res["results_by_m"][res["best_m"]]["cumulative_regret"]


def run_melim_best(K, costs, means, T, seed):
    """Try all m in {1,...,K}; return the trajectory of the best m."""
    res = run_melim_all_budgets(
        K=K, costs=costs, means=means, T=T,
        distribution="bernoulli", seed=seed,
    )
    return res["results_by_m"][res["best_m"]]["cumulative_regret"]


def run_opportunistic(K, costs, means, T, seed):
    env = CostlyBanditEnv(K=K, costs=costs, means=means,
                          distribution="bernoulli", seed=seed)
    return OpportunisticObs(env).run(T)["cumulative_regret"]


RUNNERS = [run_ucb, run_exp3, run_mexp3_best, run_melim_best, run_opportunistic]


# ======================================================================
# Main
# ======================================================================

def main():
    ts = np.arange(1, T + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=False)
    fig.suptitle(
        f"Cumulative Regret — 5 Algorithms  "
        f"(T={T:,}, averaged over {N_TRIALS} trials)",
        fontsize=13,
    )

    for k_idx, K in enumerate(K_VALUES):
        ax = axes.flat[k_idx]

        # ---- generate a random instance for this K ----
        means, costs = generate_instance(K, seed=INSTANCE_SEED + k_idx)
        env_tmp = CostlyBanditEnv(K=K, costs=costs, means=means, seed=0)

        print(f"\n{'='*60}")
        print(f"K = {K}")
        print(f"  means  = {[f'{m:.3f}' for m in means]}")
        print(f"  costs  = {[f'{c:.3f}' for c in costs]}")
        print(f"  theta  = {[f'{t:.3f}' for t in env_tmp.theta.tolist()]}")
        print(f"  theta* = {env_tmp.theta_star:.4f}  (arm {env_tmp.i_star})")

        # ---- run all algorithms over N_TRIALS ----
        regret_bank = {name: [] for name in ALGO_NAMES}

        for trial in range(N_TRIALS):
            seed = TRIAL_BASE_SEED + trial * 97   # well-separated seeds
            print(f"  Trial {trial + 1:>2d}/{N_TRIALS}  (seed={seed})  ", end="")
            for algo_name, runner in zip(ALGO_NAMES, RUNNERS):
                r = runner(K, costs, means, T, seed)
                regret_bank[algo_name].append(r)
                print(f"{algo_name}✓", end="  ", flush=True)
            print()

        # ---- plot mean ± std ----
        for ai, algo_name in enumerate(ALGO_NAMES):
            mat = np.array(regret_bank[algo_name])   # shape (N_TRIALS, T)
            mu  = mat.mean(axis=0)
            sd  = mat.std(axis=0)

            ax.plot(ts, mu,
                    color=COLORS[ai], linestyle=LINESTYLES[ai],
                    linewidth=2, label=algo_name)
            ax.fill_between(ts, mu - sd, mu + sd,
                            color=COLORS[ai], alpha=0.12)

        ax.set_title(f"K = {K}  (θ* = {env_tmp.theta_star:.3f})", fontsize=11)
        ax.set_xlabel("Round t")
        ax.set_ylabel("Cumulative regret")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(1, T)
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}")
        )

    fig.tight_layout()
    out_path = "comparison_regret.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved  →  {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
