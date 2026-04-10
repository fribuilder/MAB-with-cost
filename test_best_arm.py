"""
Test: always pull the best arm (i_star) in CostlyBanditEnv.

Since E[instant_regret | play i*] = theta* - theta* = 0, the cumulative
regret is a zero-mean random walk — this confirms the environment's regret
accounting is correct.

Runs N_TRIALS independent repetitions and plots:
  - individual cumulative-regret trajectories (faint)
  - mean ± 1 std band across trials
  - a reference line at 0
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bandit_env import CostlyBanditEnv

# ======================================================================
# Settings
# ======================================================================

T        = 10_000   # time horizon
N_TRIALS = 20       # independent repetitions

# A hand-crafted 5-arm instance (same as bandit_env.py demo)
#   Arm:    0      1      2      3      4
#   mu_i:  0.3    0.5    0.2    0.6    0.4
#   p_i:   0.1    0.05   0.3    0.02   0.15
#   theta: 0.4    0.55   0.5    0.62   0.55   → best arm = 0
K     = 5
COSTS = [0.1, 0.05, 0.3, 0.02, 0.15]
MEANS = [0.3, 0.5,  0.2, 0.6,  0.4 ]

# ======================================================================
# Run
# ======================================================================

all_regrets = []   # shape will be (N_TRIALS, T)

for trial in range(N_TRIALS):
    env = CostlyBanditEnv(K=K, costs=COSTS, means=MEANS,
                          distribution="gaussian", seed=trial)

    best_arm = env.i_star
    regrets  = np.zeros(T)

    for t in range(T):
        result    = env.pull(best_arm)
        regrets[t] = result["cumulative_regret"]

    all_regrets.append(regrets)

    print(f"Trial {trial+1:>2d}/{N_TRIALS}  "
          f"best arm = {best_arm}  "
          f"theta* = {env.theta_star:.4f}  "
          f"final regret = {regrets[-1]:+.2f}")

all_regrets = np.array(all_regrets)   # (N_TRIALS, T)
mean_regret = all_regrets.mean(axis=0)
std_regret  = all_regrets.std(axis=0)

# ======================================================================
# Print summary
# ======================================================================

print(f"\n--- Environment info ---")
print(f"  K        = {K}")
print(f"  costs    = {COSTS}")
print(f"  means    = {MEANS}")
print(f"  theta    = {[round(m+c, 4) for m, c in zip(MEANS, COSTS)]}")
print(f"  best arm = {env.i_star}  (theta* = {env.theta_star:.4f})")
print(f"\n--- Regret summary (always play best arm) ---")
print(f"  Final regret mean : {mean_regret[-1]:+.3f}  (should be ≈ 0)")
print(f"  Final regret std  : {std_regret[-1]:.3f}")
print(f"  Max |regret| seen : {np.abs(all_regrets[:, -1]).max():.3f}")

# ======================================================================
# Plot
# ======================================================================

ts = np.arange(1, T + 1)

fig, ax = plt.subplots(figsize=(10, 5))

# individual trajectories
for r in all_regrets:
    ax.plot(ts, r, color="#1f77b4", alpha=0.15, linewidth=0.8)

# mean ± std band
ax.fill_between(ts, mean_regret - std_regret, mean_regret + std_regret,
                color="#1f77b4", alpha=0.25, label="mean ± 1 std")
ax.plot(ts, mean_regret, color="#1f77b4", linewidth=2, label="mean regret")

# zero reference
ax.axhline(0, color="black", linewidth=1.2, linestyle="--", label="0  (expected)")

ax.set_xlabel("Round  t", fontsize=12)
ax.set_ylabel("Cumulative regret", fontsize=12)
ax.set_title(
    f"Test: always pull best arm (arm {env.i_star}, θ* = {env.theta_star:.4f})\n"
    f"K={K},  T={T:,},  {N_TRIALS} trials  —  "
    f"expected regret = 0  (zero-mean random walk)",
    fontsize=11,
)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(1, T)
ax.xaxis.set_major_formatter(
    matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}")
)

fig.tight_layout()
out = "test_best_arm_regret.png"
fig.savefig(out, dpi=150)
print(f"\nSaved → {out}")
plt.close(fig)
