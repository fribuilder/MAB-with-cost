"""
Parameter Analysis: When does OpportunisticObs beat UCB and vice versa?

For each of 50 random instances per case, records the instance parameters
(costs, means, gaps, etc.) alongside the final regret of both algorithms.
Then compares the parameter distributions for Opp-wins vs UCB-wins instances.

Produces:
  - param_analysis.png          : multi-panel figure comparing key parameters
  - param_analysis_results.txt  : detailed statistics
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

# ======================================================================
# Helpers
# ======================================================================

def generate_random_setting(case_config, rng):
    K = case_config["K"]
    costs = rng.uniform(case_config["cost_low"], case_config["cost_high"], size=K)
    means = rng.uniform(case_config["mean_low"], case_config["mean_high"], size=K)
    costs = np.clip(costs, 0.0, 1.0)
    means = np.clip(means, 0.0, 1.0)
    return costs, means


def compute_instance_features(costs, means):
    """Compute summary features of a bandit instance."""
    theta = means + costs
    i_star = np.argmin(theta)
    theta_star = theta[i_star]
    gaps = theta - theta_star  # Delta_i >= 0

    nonzero_gaps = gaps[gaps > 1e-12]
    H = np.sum(1.0 / nonzero_gaps) if len(nonzero_gaps) > 0 else 0.0

    return {
        "mean_cost": np.mean(costs),
        "max_cost": np.max(costs),
        "min_cost": np.min(costs),
        "std_cost": np.std(costs),
        "cost_range": np.max(costs) - np.min(costs),
        "mean_mean": np.mean(means),
        "std_mean": np.std(means),
        "mean_theta": np.mean(theta),
        "theta_star": theta_star,
        "min_gap": np.min(nonzero_gaps) if len(nonzero_gaps) > 0 else 0.0,
        "mean_gap": np.mean(nonzero_gaps) if len(nonzero_gaps) > 0 else 0.0,
        "max_gap": np.max(gaps),
        "H": H,
        "cost_to_gap_ratio": np.mean(costs) / (np.mean(nonzero_gaps) + 1e-12),
        "num_cheap_arms": int(np.sum(costs < np.mean(nonzero_gaps))) if len(nonzero_gaps) > 0 else 0,
        "frac_cheap_arms": float(np.mean(costs < np.mean(nonzero_gaps))) if len(nonzero_gaps) > 0 else 0.0,
    }


def run_both(K, costs, means, seed):
    """Run UCB and OpportunisticObs, return final regrets."""
    env1 = CostlyBanditEnv(K=K, costs=costs.tolist(), means=means.tolist(),
                           distribution="bernoulli", seed=seed)
    ucb = UCBCostly(env1, alpha=2.0)
    res_ucb = ucb.run(T)

    env2 = CostlyBanditEnv(K=K, costs=costs.tolist(), means=means.tolist(),
                           distribution="bernoulli", seed=seed)
    opp = OpportunisticObs(env2)
    res_opp = opp.run(T)

    return res_ucb["cumulative_regret"][-1], res_opp["cumulative_regret"][-1]


# ======================================================================
# Main
# ======================================================================

def main():
    master_rng = np.random.default_rng(MASTER_SEED)

    # Feature names to analyze
    feature_names = [
        "mean_cost", "max_cost", "min_cost", "std_cost", "cost_range",
        "mean_mean", "std_mean",
        "mean_theta", "theta_star",
        "min_gap", "mean_gap", "max_gap", "H",
        "cost_to_gap_ratio", "num_cheap_arms", "frac_cheap_arms",
    ]

    all_case_data = []

    for ci, cc in enumerate(CASE_CONFIGS):
        K = cc["K"]
        print(f"\n{'='*70}")
        print(f"Case {ci+1}: {cc['name']}  (K={K})")

        records = []
        for rep in range(N_REPEATS):
            costs, means = generate_random_setting(cc, master_rng)
            env_seed = int(master_rng.integers(0, 2**31))

            ucb_reg, opp_reg = run_both(K, costs, means, env_seed)
            features = compute_instance_features(costs, means)
            features["ucb_regret"] = ucb_reg
            features["opp_regret"] = opp_reg
            features["diff"] = ucb_reg - opp_reg  # positive => Opp better
            features["winner"] = "Opp" if opp_reg < ucb_reg else "UCB"
            records.append(features)

            if (rep + 1) % 10 == 0 or rep == 0:
                print(f"  Rep {rep+1}/{N_REPEATS}")

        all_case_data.append(records)

        # Quick count
        opp_wins = sum(1 for r in records if r["winner"] == "Opp")
        ucb_wins = N_REPEATS - opp_wins
        print(f"  Opp wins: {opp_wins},  UCB wins: {ucb_wins}")

    # ==================================================================
    # Analysis and text output
    # ==================================================================
    lines = []
    lines.append("=" * 110)
    lines.append("Parameter Analysis: OpportunisticObs-wins vs UCB-wins")
    lines.append("=" * 110)
    lines.append(f"T = {T},  N_REPEATS = {N_REPEATS},  MASTER_SEED = {MASTER_SEED}")
    lines.append("")

    # Key features to highlight
    key_features = [
        "mean_cost", "max_cost", "cost_range", "std_cost",
        "mean_gap", "min_gap", "H",
        "cost_to_gap_ratio", "frac_cheap_arms",
    ]

    for ci, cc in enumerate(CASE_CONFIGS):
        records = all_case_data[ci]
        opp_recs = [r for r in records if r["winner"] == "Opp"]
        ucb_recs = [r for r in records if r["winner"] == "UCB"]

        lines.append("-" * 110)
        lines.append(f"{cc['name']}  (K={cc['K']})")
        lines.append(f"  Opp wins: {len(opp_recs)}/{N_REPEATS},  "
                      f"UCB wins: {len(ucb_recs)}/{N_REPEATS}")
        lines.append("")

        if len(opp_recs) == 0 or len(ucb_recs) == 0:
            lines.append("  (One group is empty — cannot compare parameters.)")
            lines.append("")
            continue

        lines.append(
            f"  {'Feature':<24s}"
            f"{'Opp-wins mean':>14s}{'(std)':>10s}"
            f"{'UCB-wins mean':>14s}{'(std)':>10s}"
            f"{'Diff':>10s}{'p-value':>12s}{'Sig?':>6s}"
        )
        lines.append(f"  {'-'*98}")

        for feat in key_features:
            opp_vals = np.array([r[feat] for r in opp_recs])
            ucb_vals = np.array([r[feat] for r in ucb_recs])

            opp_mean = np.mean(opp_vals)
            opp_std = np.std(opp_vals)
            ucb_mean = np.mean(ucb_vals)
            ucb_std = np.std(ucb_vals)
            diff = opp_mean - ucb_mean

            # Welch's t-test (unequal variance)
            if len(opp_vals) >= 2 and len(ucb_vals) >= 2:
                t_stat, p_val = sp_stats.ttest_ind(opp_vals, ucb_vals,
                                                    equal_var=False)
            else:
                t_stat, p_val = 0.0, 1.0

            sig = "*" if p_val < 0.05 else ""
            if p_val < 0.01:
                sig = "**"
            if p_val < 0.001:
                sig = "***"

            lines.append(
                f"  {feat:<24s}"
                f"{opp_mean:>14.4f}{f'({opp_std:.4f})':>10s}"
                f"{ucb_mean:>14.4f}{f'({ucb_std:.4f})':>10s}"
                f"{diff:>+10.4f}{p_val:>12.4f}{sig:>6s}"
            )

        lines.append("")

        # Regret summary by group
        opp_ucb_reg = np.array([r["ucb_regret"] for r in opp_recs])
        opp_opp_reg = np.array([r["opp_regret"] for r in opp_recs])
        ucb_ucb_reg = np.array([r["ucb_regret"] for r in ucb_recs])
        ucb_opp_reg = np.array([r["opp_regret"] for r in ucb_recs])

        lines.append(f"  Regret summary by winner group:")
        lines.append(f"    When Opp wins ({len(opp_recs)} instances):")
        lines.append(f"      UCB regret:  mean={np.mean(opp_ucb_reg):.1f}, "
                      f"std={np.std(opp_ucb_reg):.1f}")
        lines.append(f"      Opp regret:  mean={np.mean(opp_opp_reg):.1f}, "
                      f"std={np.std(opp_opp_reg):.1f}")
        lines.append(f"      Avg savings: {np.mean(opp_ucb_reg - opp_opp_reg):.1f}")
        lines.append(f"    When UCB wins ({len(ucb_recs)} instances):")
        lines.append(f"      UCB regret:  mean={np.mean(ucb_ucb_reg):.1f}, "
                      f"std={np.std(ucb_ucb_reg):.1f}")
        lines.append(f"      Opp regret:  mean={np.mean(ucb_opp_reg):.1f}, "
                      f"std={np.std(ucb_opp_reg):.1f}")
        lines.append(f"      Avg savings: {np.mean(ucb_ucb_reg - ucb_opp_reg):.1f}")
        lines.append("")

    table_text = "\n".join(lines)
    print(f"\n{table_text}")
    with open("param_analysis_results.txt", "w") as f:
        f.write(table_text + "\n")
    print("Saved param_analysis_results.txt")

    # ==================================================================
    # Plot: key parameter distributions for Opp-wins vs UCB-wins
    # ==================================================================
    plot_features = [
        ("mean_cost", "Mean obs. cost"),
        ("cost_range", "Cost range (max-min)"),
        ("mean_gap", "Mean gap"),
        ("min_gap", "Min gap"),
        ("cost_to_gap_ratio", "Cost / Gap ratio"),
        ("frac_cheap_arms", "Frac. cheap arms"),
    ]

    fig, axes = plt.subplots(4, len(plot_features), figsize=(4 * len(plot_features), 14))
    fig.suptitle(
        "Parameter Distributions: Opp-wins (green) vs UCB-wins (blue)",
        fontsize=14, y=0.995,
    )

    for ci, cc in enumerate(CASE_CONFIGS):
        records = all_case_data[ci]
        opp_recs = [r for r in records if r["winner"] == "Opp"]
        ucb_recs = [r for r in records if r["winner"] == "UCB"]

        for fi, (feat, label) in enumerate(plot_features):
            ax = axes[ci, fi]
            opp_vals = [r[feat] for r in opp_recs]
            ucb_vals = [r[feat] for r in ucb_recs]

            bins = np.linspace(
                min(opp_vals + ucb_vals) - 1e-6,
                max(opp_vals + ucb_vals) + 1e-6,
                12,
            )

            if len(opp_vals) > 0:
                ax.hist(opp_vals, bins=bins, alpha=0.6, color="#2ca02c",
                        label=f"Opp wins ({len(opp_vals)})", edgecolor="black",
                        linewidth=0.5)
            if len(ucb_vals) > 0:
                ax.hist(ucb_vals, bins=bins, alpha=0.6, color="#1f77b4",
                        label=f"UCB wins ({len(ucb_vals)})", edgecolor="black",
                        linewidth=0.5)

            if ci == 0:
                ax.set_title(label, fontsize=9)
            if fi == 0:
                ax.set_ylabel(cc["name"], fontsize=9)

            ax.legend(fontsize=6, loc="upper right")
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.2)

    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig("param_analysis.png", dpi=150)
    print("Saved param_analysis.png")
    plt.close(fig)

    # ==================================================================
    # Plot 2: Scatter of regret difference vs key parameters
    # ==================================================================
    scatter_features = [
        ("mean_cost", "Mean obs. cost"),
        ("mean_gap", "Mean gap"),
        ("cost_to_gap_ratio", "Cost / Gap ratio"),
        ("frac_cheap_arms", "Frac. cheap arms"),
    ]

    fig, axes = plt.subplots(4, len(scatter_features),
                             figsize=(4 * len(scatter_features), 14))
    fig.suptitle(
        "Regret Difference (UCB - Opp) vs Instance Parameters\n"
        "Positive = OpportunisticObs better",
        fontsize=13, y=0.998,
    )

    for ci, cc in enumerate(CASE_CONFIGS):
        records = all_case_data[ci]
        diffs = np.array([r["diff"] for r in records])

        for fi, (feat, label) in enumerate(scatter_features):
            ax = axes[ci, fi]
            feat_vals = np.array([r[feat] for r in records])

            colors = ["#2ca02c" if d > 0 else "#1f77b4" for d in diffs]
            ax.scatter(feat_vals, diffs, c=colors, edgecolors="black",
                       linewidths=0.4, s=30, alpha=0.7)
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

            # Correlation
            if len(feat_vals) >= 3:
                r_val, p_val = sp_stats.pearsonr(feat_vals, diffs)
                ax.text(0.02, 0.98, f"r={r_val:.2f} (p={p_val:.3f})",
                        transform=ax.transAxes, fontsize=7, va="top",
                        bbox=dict(boxstyle="round,pad=0.2", fc="wheat", alpha=0.8))

            if ci == 0:
                ax.set_title(label, fontsize=9)
            if fi == 0:
                ax.set_ylabel(f"{cc['name']}\nRegret diff", fontsize=8)
            else:
                ax.set_ylabel("Regret diff", fontsize=8)

            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.2)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig("param_analysis_scatter.png", dpi=150)
    print("Saved param_analysis_scatter.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
