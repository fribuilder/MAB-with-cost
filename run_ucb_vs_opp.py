"""
Head-to-head Comparison: UCB vs OpportunisticObs.

Repeats experiments 50 times per case with randomly generated hyperparameters,
then reports average and variance of cumulative regret and produces focused plots.

Produces:
  - ucb_vs_opp_regret.png    : 2x2 mean regret curves with +/- 1 std bands
  - ucb_vs_opp_final.png     : 2x2 bar plots of final regret (mean +/- std)
  - ucb_vs_opp_scatter.png   : 2x2 scatter of per-instance final regret (UCB vs Opp)
  - ucb_vs_opp_results.txt   : detailed statistics and pairwise comparison table
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sp_stats

from bandit_env import CostlyBanditEnv, UCBCostly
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

ALGO_NAMES = ["UCB", "OpportunisticObs"]
COLORS = {"UCB": "#1f77b4", "OpportunisticObs": "#8c564b"}
LINESTYLES = {"UCB": "-", "OpportunisticObs": "--"}


# ======================================================================
# Helpers
# ======================================================================

def generate_random_setting(case_config, rng):
    K = case_config["K"]
    costs = rng.uniform(case_config["cost_low"], case_config["cost_high"], size=K)
    means = rng.uniform(case_config["mean_low"], case_config["mean_high"], size=K)
    costs = np.clip(costs, 0.0, 1.0)
    means = np.clip(means, 0.0, 1.0)
    return costs.tolist(), means.tolist()


def run_algo(algo_name, K, costs, means, seed):
    env = CostlyBanditEnv(
        K=K, costs=costs, means=means,
        distribution="bernoulli", seed=seed,
    )
    if algo_name == "UCB":
        algo = UCBCostly(env, alpha=2.0)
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

    regret_data = []   # regret_data[ci][algo] = (N_REPEATS, T)
    final_regrets = [] # final_regrets[ci][algo] = (N_REPEATS,)

    for ci, case_config in enumerate(CASE_CONFIGS):
        K = case_config["K"]
        print(f"\n{'='*70}")
        print(f"Case {ci+1}: {case_config['name']}  (K={K})")
        print(f"  costs ~ U({case_config['cost_low']}, {case_config['cost_high']})")
        print(f"  means ~ U({case_config['mean_low']}, {case_config['mean_high']})")
        print(f"  Running {N_REPEATS} repetitions...")

        case_regrets = {name: np.zeros((N_REPEATS, T)) for name in ALGO_NAMES}

        for rep in range(N_REPEATS):
            costs, means = generate_random_setting(case_config, master_rng)
            env_seed = int(master_rng.integers(0, 2**31))

            for algo_name in ALGO_NAMES:
                cum_reg = run_algo(algo_name, K, costs, means, seed=env_seed)
                case_regrets[algo_name][rep, :] = cum_reg

            if (rep + 1) % 10 == 0 or rep == 0:
                print(f"    Repetition {rep+1}/{N_REPEATS} done")

        regret_data.append(case_regrets)
        case_finals = {name: case_regrets[name][:, -1] for name in ALGO_NAMES}
        final_regrets.append(case_finals)

        # Quick summary
        for algo_name in ALGO_NAMES:
            fr = case_finals[algo_name]
            print(f"  {algo_name:<20s} mean={np.mean(fr):.1f}  std={np.std(fr):.1f}")

    # ==================================================================
    # Plot 1: Mean regret curves with shaded bands (2x2)
    # ==================================================================
    ts = np.arange(1, T + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"UCB vs OpportunisticObs: Cumulative Regret "
        f"(mean +/- 1 std, {N_REPEATS} random instances)",
        fontsize=13,
    )

    for ci, (ax, cc) in enumerate(zip(axes.flat, CASE_CONFIGS)):
        for algo_name in ALGO_NAMES:
            data = regret_data[ci][algo_name]
            mean_c = np.mean(data, axis=0)
            std_c = np.std(data, axis=0)
            ax.plot(ts, mean_c, color=COLORS[algo_name],
                    linestyle=LINESTYLES[algo_name], linewidth=2,
                    label=algo_name)
            ax.fill_between(ts, mean_c - std_c, mean_c + std_c,
                            color=COLORS[algo_name], alpha=0.18)

        ax.set_title(cc["name"], fontsize=11)
        ax.set_xlabel("Round t")
        ax.set_ylabel("Cumulative regret")
        ax.legend(fontsize=10, loc="upper left")
        ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("ucb_vs_opp_regret.png", dpi=150)
    print(f"\nSaved ucb_vs_opp_regret.png")
    plt.close(fig)

    # ==================================================================
    # Plot 2: Bar plot of final regret (2x2)
    # ==================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"UCB vs OpportunisticObs: Final Regret at T={T} "
        f"(mean +/- 1 std, {N_REPEATS} instances)",
        fontsize=13,
    )

    for ci, (ax, cc) in enumerate(zip(axes.flat, CASE_CONFIGS)):
        means_arr = [np.mean(final_regrets[ci][n]) for n in ALGO_NAMES]
        stds_arr = [np.std(final_regrets[ci][n]) for n in ALGO_NAMES]
        colors_arr = [COLORS[n] for n in ALGO_NAMES]

        x = np.arange(len(ALGO_NAMES))
        bars = ax.bar(x, means_arr, 0.5, yerr=stds_arr, capsize=6,
                      color=colors_arr, edgecolor="black", linewidth=0.8,
                      error_kw={"linewidth": 1.5})

        ax.set_title(cc["name"], fontsize=11)
        ax.set_ylabel("Final cumulative regret")
        ax.set_xticks(x)
        ax.set_xticklabels(ALGO_NAMES, fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)

        # Annotate bars with mean values
        for bar, m, s in zip(bars, means_arr, stds_arr):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 5,
                    f"{m:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("ucb_vs_opp_final.png", dpi=150)
    print(f"Saved ucb_vs_opp_final.png")
    plt.close(fig)

    # ==================================================================
    # Plot 3: Scatter — per-instance final regret (UCB vs Opp) (2x2)
    # ==================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Per-Instance Final Regret: UCB vs OpportunisticObs "
        f"({N_REPEATS} instances)",
        fontsize=13,
    )

    for ci, (ax, cc) in enumerate(zip(axes.flat, CASE_CONFIGS)):
        ucb_fr = final_regrets[ci]["UCB"]
        opp_fr = final_regrets[ci]["OpportunisticObs"]

        ax.scatter(ucb_fr, opp_fr, c="#2ca02c", edgecolors="black",
                   linewidths=0.5, s=40, alpha=0.7, zorder=3)

        # y = x line
        lo = min(ucb_fr.min(), opp_fr.min()) - 20
        hi = max(ucb_fr.max(), opp_fr.max()) + 20
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, alpha=0.5,
                label="y = x (tie)")

        ax.set_title(cc["name"], fontsize=11)
        ax.set_xlabel("UCB final regret")
        ax.set_ylabel("OpportunisticObs final regret")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # Count wins
        opp_wins = int(np.sum(opp_fr < ucb_fr))
        ucb_wins = int(np.sum(ucb_fr < opp_fr))
        ties = N_REPEATS - opp_wins - ucb_wins
        ax.text(0.98, 0.02,
                f"Opp wins: {opp_wins}  |  UCB wins: {ucb_wins}  |  ties: {ties}",
                transform=ax.transAxes, fontsize=8, ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="wheat", alpha=0.8))

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("ucb_vs_opp_scatter.png", dpi=150)
    print(f"Saved ucb_vs_opp_scatter.png")
    plt.close(fig)

    # ==================================================================
    # Results table
    # ==================================================================
    lines = []
    lines.append("=" * 100)
    lines.append("UCB vs OpportunisticObs — Randomized Comparison")
    lines.append("=" * 100)
    lines.append(f"T = {T},  N_REPEATS = {N_REPEATS},  MASTER_SEED = {MASTER_SEED}")
    lines.append("")

    for ci, cc in enumerate(CASE_CONFIGS):
        lines.append("-" * 100)
        lines.append(f"{cc['name']}  (K={cc['K']})")
        lines.append(f"  costs ~ U({cc['cost_low']}, {cc['cost_high']}),  "
                      f"means ~ U({cc['mean_low']}, {cc['mean_high']})")
        lines.append("")

        # Statistics table
        lines.append(
            f"  {'Algorithm':<20s}"
            f"{'Mean':>10s}{'Std':>10s}{'Var':>14s}"
            f"{'Min':>10s}{'Max':>10s}{'Median':>10s}"
        )
        lines.append(f"  {'-'*82}")
        for algo_name in ALGO_NAMES:
            fr = final_regrets[ci][algo_name]
            lines.append(
                f"  {algo_name:<20s}"
                f"{np.mean(fr):>10.1f}{np.std(fr):>10.1f}{np.var(fr):>14.1f}"
                f"{np.min(fr):>10.1f}{np.max(fr):>10.1f}{np.median(fr):>10.1f}"
            )
        lines.append("")

        # Pairwise comparison
        ucb_fr = final_regrets[ci]["UCB"]
        opp_fr = final_regrets[ci]["OpportunisticObs"]
        diff = ucb_fr - opp_fr  # positive => Opp is better

        opp_wins = int(np.sum(opp_fr < ucb_fr))
        ucb_wins = int(np.sum(ucb_fr < opp_fr))
        ties = N_REPEATS - opp_wins - ucb_wins

        # Paired t-test
        t_stat, p_val = sp_stats.ttest_rel(ucb_fr, opp_fr)

        lines.append(f"  Pairwise comparison (UCB regret - Opp regret):")
        lines.append(f"    Mean difference   : {np.mean(diff):>+10.1f}  "
                      f"(positive => OpportunisticObs better)")
        lines.append(f"    Std of difference : {np.std(diff):>10.1f}")
        lines.append(f"    OpportunisticObs wins : {opp_wins}/{N_REPEATS}")
        lines.append(f"    UCB wins              : {ucb_wins}/{N_REPEATS}")
        lines.append(f"    Ties                  : {ties}/{N_REPEATS}")
        lines.append(f"    Paired t-test         : t={t_stat:.3f},  p={p_val:.2e}")
        sig = "YES" if p_val < 0.05 else "NO"
        lines.append(f"    Significant (p<0.05)? : {sig}")
        lines.append("")

        # Regret at checkpoints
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

    with open("ucb_vs_opp_results.txt", "w") as f:
        f.write(table_text + "\n")
    print(f"\nSaved ucb_vs_opp_results.txt")


if __name__ == "__main__":
    main()
