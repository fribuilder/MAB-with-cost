"""
Randomized Algorithm Comparison: UCB, m-ELIM, CostAwareElim, PaidObs, OpportunisticObs.

Repeats experiments 50 times per case with randomly generated hyperparameters
(costs and means), then reports average and variance of cumulative regret.

Four case settings (structural properties preserved):
  S1 Baseline   : K=5, costs ~ U(0.02, 0.3), means ~ U(0.1, 0.7)
  S2 High costs  : K=5, costs ~ U(0.2, 0.5),  means ~ U(0.1, 0.5)
  S3 Low costs   : K=5, costs ~ U(0.001, 0.05), means ~ U(0.1, 0.7)
  S4 Many arms   : K=10, costs ~ U(0.02, 0.3), means ~ U(0.1, 0.7)

Produces:
  - random_comparison_regret.png   : 2x2 mean regret curves with +/- 1 std bands
  - random_comparison_final.png    : 2x2 bar plots of final regret (mean +/- std)
  - random_comparison_results.txt  : detailed statistics table
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bandit_env import CostlyBanditEnv, UCBCostly
from m_selection import MElim
from legacy.cost_aware_elim_lcb import CostAwareElimLCB
from paid_obs_bandit import PaidObsBandit
from opportunistic_obs import OpportunisticObs

# ======================================================================
# Configuration
# ======================================================================

T = 10000
N_REPEATS = 50
MASTER_SEED = 2024

CASE_CONFIGS = [
    {
        "name": "S1: Baseline",
        "K": 5,
        "cost_low": 0.02, "cost_high": 0.30,
        "mean_low": 0.10, "mean_high": 0.70,
    },
    {
        "name": "S2: High costs",
        "K": 5,
        "cost_low": 0.20, "cost_high": 0.50,
        "mean_low": 0.10, "mean_high": 0.50,
    },
    {
        "name": "S3: Low costs",
        "K": 5,
        "cost_low": 0.001, "cost_high": 0.05,
        "mean_low": 0.10, "mean_high": 0.70,
    },
    {
        "name": "S4: Many arms",
        "K": 10,
        "cost_low": 0.02, "cost_high": 0.30,
        "mean_low": 0.10, "mean_high": 0.70,
    },
]

ALGO_NAMES = [
    "UCB",
    "m-ELIM",
    "CostAwareElim",
    "PaidObs-simple",
    "PaidObs-adaptive",
    "OpportunisticObs",
]

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
LINESTYLES = ["-", "--", "-.", ":", "-", "--"]


# ======================================================================
# Generate random setting parameters
# ======================================================================

def generate_random_setting(case_config, rng):
    """Generate a random (costs, means) pair for the given case structure."""
    K = case_config["K"]
    costs = rng.uniform(case_config["cost_low"], case_config["cost_high"], size=K)
    means = rng.uniform(case_config["mean_low"], case_config["mean_high"], size=K)
    # Clip to [0, 1] for safety
    costs = np.clip(costs, 0.0, 1.0)
    means = np.clip(means, 0.0, 1.0)
    return costs.tolist(), means.tolist()


# ======================================================================
# Run one algorithm on a fresh environment
# ======================================================================

def run_algo(algo_name, K, costs, means, seed):
    """Create a fresh env and run the specified algorithm.

    Returns
    -------
    cumulative_regret : ndarray of shape (T,)
    """
    env = CostlyBanditEnv(
        K=K,
        costs=costs,
        means=means,
        distribution="bernoulli",
        seed=seed,
    )

    if algo_name == "UCB":
        algo = UCBCostly(env, alpha=2.0)
        res = algo.run(T)
    elif algo_name == "m-ELIM":
        algo = MElim(env, m=None)
        res = algo.run(T)
    elif algo_name == "CostAwareElim":
        algo = CostAwareElimLCB(env)
        res = algo.run(T)
    elif algo_name == "PaidObs-simple":
        algo = PaidObsBandit(env, eta_mode="simple")
        res = algo.run(T)
    elif algo_name == "PaidObs-adaptive":
        algo = PaidObsBandit(env, eta_mode="adaptive")
        res = algo.run(T)
    elif algo_name == "OpportunisticObs":
        algo = OpportunisticObs(env)
        res = algo.run(T)
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

    return res["cumulative_regret"]


# ======================================================================
# Main
# ======================================================================

def main():
    master_rng = np.random.default_rng(MASTER_SEED)

    # Storage: regret_data[case_idx][algo_name] = ndarray of shape (N_REPEATS, T)
    regret_data = []
    # Also store final regrets for summary: final_regrets[case_idx][algo_name] = (N_REPEATS,)
    final_regrets = []

    for ci, case_config in enumerate(CASE_CONFIGS):
        case_name = case_config["name"]
        K = case_config["K"]
        print(f"\n{'='*70}")
        print(f"Case {ci+1}: {case_name}  (K={K})")
        print(f"  costs ~ U({case_config['cost_low']}, {case_config['cost_high']})")
        print(f"  means ~ U({case_config['mean_low']}, {case_config['mean_high']})")
        print(f"  Running {N_REPEATS} repetitions x {len(ALGO_NAMES)} algorithms...")

        case_regrets = {name: np.zeros((N_REPEATS, T)) for name in ALGO_NAMES}

        for rep in range(N_REPEATS):
            # Generate random hyperparameters for this repetition
            costs, means = generate_random_setting(case_config, master_rng)

            # Use a different seed for each repetition's stochastic losses
            env_seed = int(master_rng.integers(0, 2**31))

            for algo_name in ALGO_NAMES:
                cum_reg = run_algo(algo_name, K, costs, means, seed=env_seed)
                case_regrets[algo_name][rep, :] = cum_reg

            if (rep + 1) % 10 == 0 or rep == 0:
                print(f"    Repetition {rep+1}/{N_REPEATS} done")

        regret_data.append(case_regrets)
        case_finals = {name: case_regrets[name][:, -1] for name in ALGO_NAMES}
        final_regrets.append(case_finals)

        # Print summary for this case
        print(f"\n  {'Algorithm':<20s}{'Mean Regret':>14s}{'Std':>12s}{'Min':>10s}{'Max':>10s}")
        print(f"  {'-'*56}")
        for algo_name in ALGO_NAMES:
            fr = case_finals[algo_name]
            print(f"  {algo_name:<20s}{np.mean(fr):>14.1f}{np.std(fr):>12.1f}"
                  f"{np.min(fr):>10.1f}{np.max(fr):>10.1f}")

    # ==================================================================
    # Plot 1: Mean regret curves with +/- 1 std shaded bands (2x2)
    # ==================================================================
    ts = np.arange(1, T + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Cumulative Regret (mean +/- 1 std over {N_REPEATS} random instances)",
        fontsize=14,
    )

    for ci, (ax, case_config) in enumerate(zip(axes.flat, CASE_CONFIGS)):
        for ai, algo_name in enumerate(ALGO_NAMES):
            data = regret_data[ci][algo_name]  # (N_REPEATS, T)
            mean_curve = np.mean(data, axis=0)
            std_curve = np.std(data, axis=0)

            ax.plot(
                ts, mean_curve,
                color=COLORS[ai], linestyle=LINESTYLES[ai],
                linewidth=1.5, label=algo_name,
            )
            ax.fill_between(
                ts,
                mean_curve - std_curve,
                mean_curve + std_curve,
                color=COLORS[ai], alpha=0.12,
            )

        ax.set_title(case_config["name"], fontsize=11)
        ax.set_xlabel("Round t")
        ax.set_ylabel("Cumulative regret")
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("random_comparison_regret.png", dpi=150)
    print(f"\nSaved random_comparison_regret.png")
    plt.close(fig)

    # ==================================================================
    # Plot 2: Bar plot of final regret (mean +/- std) for each case (2x2)
    # ==================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Final Regret at T={T} (mean +/- 1 std over {N_REPEATS} random instances)",
        fontsize=14,
    )

    x_pos = np.arange(len(ALGO_NAMES))
    bar_width = 0.6

    for ci, (ax, case_config) in enumerate(zip(axes.flat, CASE_CONFIGS)):
        means_arr = np.array([np.mean(final_regrets[ci][name]) for name in ALGO_NAMES])
        stds_arr = np.array([np.std(final_regrets[ci][name]) for name in ALGO_NAMES])

        bars = ax.bar(
            x_pos, means_arr, bar_width,
            yerr=stds_arr, capsize=4,
            color=COLORS, edgecolor="black", linewidth=0.5,
            error_kw={"linewidth": 1.2},
        )

        ax.set_title(case_config["name"], fontsize=11)
        ax.set_ylabel("Final cumulative regret")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(ALGO_NAMES, rotation=30, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("random_comparison_final.png", dpi=150)
    print(f"Saved random_comparison_final.png")
    plt.close(fig)

    # ==================================================================
    # Results table
    # ==================================================================
    lines = []
    lines.append("=" * 110)
    lines.append("Randomized Algorithm Comparison Results")
    lines.append("=" * 110)
    lines.append(f"T = {T}, N_REPEATS = {N_REPEATS}, MASTER_SEED = {MASTER_SEED}")
    lines.append("")

    for ci, case_config in enumerate(CASE_CONFIGS):
        lines.append("-" * 110)
        lines.append(f"{case_config['name']}  (K={case_config['K']})")
        lines.append(f"  costs ~ U({case_config['cost_low']}, {case_config['cost_high']})")
        lines.append(f"  means ~ U({case_config['mean_low']}, {case_config['mean_high']})")
        lines.append("")

        lines.append(
            f"  {'Algorithm':<20s}"
            f"{'Mean Regret':>14s}{'Std':>12s}{'Variance':>14s}"
            f"{'Min':>10s}{'Max':>10s}{'Median':>10s}"
        )
        lines.append(f"  {'-'*78}")

        for algo_name in ALGO_NAMES:
            fr = final_regrets[ci][algo_name]
            lines.append(
                f"  {algo_name:<20s}"
                f"{np.mean(fr):>14.1f}{np.std(fr):>12.1f}{np.var(fr):>14.1f}"
                f"{np.min(fr):>10.1f}{np.max(fr):>10.1f}{np.median(fr):>10.1f}"
            )

        lines.append("")

        # Regret at checkpoints (mean +/- std)
        checkpoints = [100, 500, 1000, 2000, 5000, 10000]
        lines.append(f"  Regret at checkpoints (mean +/- std):")
        cp_header = "".join(f"{'t='+str(cp):>18s}" for cp in checkpoints)
        lines.append(f"  {'Algorithm':<20s}{cp_header}")
        lines.append(f"  {'-'*18:<20s}" + "-" * 18 * len(checkpoints))

        for algo_name in ALGO_NAMES:
            data = regret_data[ci][algo_name]
            vals = []
            for cp in checkpoints:
                m = np.mean(data[:, cp - 1])
                s = np.std(data[:, cp - 1])
                vals.append(f"{m:>8.1f}+/-{s:<6.1f}")
            lines.append(f"  {algo_name:<20s}{''.join(vals)}")

        lines.append("")

    table_text = "\n".join(lines)
    print(f"\n{table_text}")

    with open("random_comparison_results.txt", "w") as f:
        f.write(table_text + "\n")
    print(f"\nSaved random_comparison_results.txt")


if __name__ == "__main__":
    main()
