"""
Multi-Arm Bandit with Observation Costs.

Based on "Expert Advice with Costly Observations" (Shuo, Lev, Aadirupa).

Problem setting (stochastic, Section 3):
    - K arms, each with observation cost p_i in [0,1] and loss mean mu_i in [0,1].
    - theta_i := mu_i + p_i  (combined expected cost per round).
    - Each round the learner selects a subset S_t, observes losses, plays one arm I_t in S_t.
    - Instantaneous cost: l_t(I_t) + sum_{i in S_t} p_i.
    - Regret against best fixed arm i* = argmin_i theta_i.
"""

import numpy as np
from typing import List, Optional, Dict, Callable, Union


class CostlyBanditEnv:
    """Interactive multi-arm bandit environment with observation costs.

    Parameters
    ----------
    K : int
        Number of arms.
    costs : list of float
        Observation cost p_i for each arm. Must be in [0, 1].
    means : list of float
        Mean loss mu_i for each arm. Must be in [0, 1].
    distribution : str or list of str, optional
        Loss distribution for each arm. Supported: 'bernoulli' (default),
        'gaussian', 'beta'. A single string applies to all arms; a list
        specifies per-arm distributions.
    dist_params : dict or list of dict, optional
        Extra parameters for the loss distribution (e.g. {'std': 0.25} for
        Gaussian). A single dict applies to all arms.
    seed : int, optional
        Random seed for reproducibility.

    Attributes
    ----------
    theta : ndarray  — theta_i = mu_i + p_i
    i_star : int     — optimal arm index (argmin theta_i)
    theta_star : float — optimal combined cost
    gaps : ndarray   — Delta_i = theta_i - theta_star
    """

    def __init__(
        self,
        K: int,
        costs: List[float],
        means: List[float],
        distribution: Union[str, List[str]] = "bernoulli",
        dist_params: Union[None, dict, List[dict]] = None,
        seed: Optional[int] = None,
    ):
        assert K == len(costs) == len(means), "K, costs, means must have same length"
        self.K = K
        self.costs = np.asarray(costs, dtype=float)
        self.means = np.asarray(means, dtype=float)
        assert np.all((0 <= self.costs) & (self.costs <= 1)), "costs must be in [0,1]"
        assert np.all((0 <= self.means) & (self.means <= 1)), "means must be in [0,1]"

        # Distribution setup: per-arm
        if isinstance(distribution, str):
            self._distributions = [distribution] * K
        else:
            assert len(distribution) == K
            self._distributions = list(distribution)

        if dist_params is None:
            self._dist_params = [{}] * K
        elif isinstance(dist_params, dict):
            self._dist_params = [dist_params] * K
        else:
            assert len(dist_params) == K
            self._dist_params = list(dist_params)

        # Derived quantities
        self.theta = self.means + self.costs          # theta_i = mu_i + p_i
        self.i_star = int(np.argmin(self.theta))      # best arm
        self.theta_star = float(self.theta[self.i_star])
        self.gaps = self.theta - self.theta_star       # Delta_i

        # RNG
        self.rng = np.random.default_rng(seed)

        # State
        self.reset()

    # ------------------------------------------------------------------
    # Internal: sample a single loss from arm i
    # ------------------------------------------------------------------
    def _sample_loss(self, arm: int) -> float:
        mu = self.means[arm]
        dist = self._distributions[arm]
        params = self._dist_params[arm]

        if dist == "bernoulli":
            return float(self.rng.random() < mu)

        elif dist == "gaussian":
            std = params.get("std", 0.25)
            return float(np.clip(self.rng.normal(mu, std), 0.0, 1.0))

        elif dist == "beta":
            # Parameterize so that E[X] = mu.  Default concentration = 4.
            conc = params.get("concentration", 4.0)
            a = mu * conc
            b = (1.0 - mu) * conc
            if a <= 0 or b <= 0:
                return float(mu)  # degenerate
            return float(self.rng.beta(a, b))

        else:
            raise ValueError(f"Unknown distribution: {dist}")

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self):
        """Reset the environment to the beginning (t=0)."""
        self.t = 0
        self.cumulative_regret = 0.0
        self.total_loss = 0.0
        self.total_observation_cost = 0.0
        self.history: List[Dict] = []
        return self

    # ------------------------------------------------------------------
    # Main interfaces
    # ------------------------------------------------------------------
    def pull(self, arm: int) -> Dict:
        """Simplified single-arm interface (m=1).

        Equivalent to step(subset=[arm], played=arm).

        Parameters
        ----------
        arm : int
            Arm to observe and play.

        Returns
        -------
        dict with keys:
            loss            — realized loss of the played arm
            observation_cost — p_{arm}
            total_cost      — loss + observation_cost
            instant_regret  — total_cost - theta_star
            cumulative_regret
            t               — current round number
        """
        return self.step([arm], arm)

    def step(self, subset: List[int], played: int) -> Dict:
        """Full interface: observe a subset, play one arm.

        Parameters
        ----------
        subset : list of int
            Arm indices to observe (S_t).
        played : int
            Arm to play (must be in subset).

        Returns
        -------
        dict with keys:
            observed_losses  — {arm_index: loss} for all arms in subset
            loss             — realized loss of the played arm
            observation_cost — sum of p_i for i in subset
            total_cost       — loss + observation_cost
            instant_regret   — total_cost - theta_star
            cumulative_regret
            t                — current round number
        """
        assert played in subset, f"Played arm {played} must be in subset {subset}"
        assert all(0 <= a < self.K for a in subset), "Arm indices out of range"

        # Sample losses for all observed arms
        observed_losses = {a: self._sample_loss(a) for a in subset}

        loss = observed_losses[played]
        observation_cost = float(np.sum(self.costs[subset]))
        total_cost = loss + observation_cost

        # Pseudo-regret increment: E[total_cost] - theta_star
        # We track the noisy version whose expectation equals pseudo-regret.
        instant_regret = total_cost - self.theta_star

        self.t += 1
        self.cumulative_regret += instant_regret
        self.total_loss += loss
        self.total_observation_cost += observation_cost

        result = {
            "observed_losses": observed_losses,
            "loss": loss,
            "observation_cost": observation_cost,
            "total_cost": total_cost,
            "instant_regret": instant_regret,
            "cumulative_regret": self.cumulative_regret,
            "t": self.t,
        }
        self.history.append(result)
        return result

    # ------------------------------------------------------------------
    # Information
    # ------------------------------------------------------------------
    @property
    def info(self) -> Dict:
        """Return a summary of the environment parameters."""
        return {
            "K": self.K,
            "costs (p_i)": self.costs.tolist(),
            "means (mu_i)": self.means.tolist(),
            "theta (mu_i + p_i)": self.theta.tolist(),
            "i_star": self.i_star,
            "theta_star": self.theta_star,
            "gaps (Delta_i)": self.gaps.tolist(),
            "distributions": self._distributions,
        }

    def __repr__(self):
        return (
            f"CostlyBanditEnv(K={self.K}, "
            f"theta*={self.theta_star:.4f} at arm {self.i_star}, "
            f"t={self.t})"
        )


# ======================================================================
# UCB Algorithm for Costly Bandits  (minimizes theta_i = mu_i + p_i)
# ======================================================================

class UCBCostly:
    """UCB algorithm that minimizes theta_i = mu_i + p_i.

    Since p_i is known, the algorithm estimates mu_i via sample mean
    and constructs a Lower Confidence Bound (LCB) for theta_i:

        LCB_i(t) = mu_hat_i + p_i - sqrt(alpha * log(t) / N_i)

    At each round, pull the arm with the smallest LCB_i(t).
    Ties are broken uniformly at random.

    Parameters
    ----------
    env : CostlyBanditEnv
        The bandit environment to interact with.
    alpha : float, optional
        Exploration parameter (default 2, corresponding to standard UCB1).
    """

    def __init__(self, env: CostlyBanditEnv, alpha: float = 2.0):
        self.env = env
        self.K = env.K
        self.costs = env.costs.copy()
        self.alpha = alpha
        self.reset()

    def reset(self):
        """Reset algorithm state (also resets the environment)."""
        self.env.reset()
        self.N = np.zeros(self.K, dtype=int)       # pull counts
        self.mu_hat = np.zeros(self.K, dtype=float) # empirical mean losses
        self.sum_losses = np.zeros(self.K, dtype=float)
        self.t = 0
        return self

    def _lcb_index(self) -> np.ndarray:
        """Compute LCB index for each arm.  Lower is more optimistic."""
        indices = np.full(self.K, -np.inf)
        for i in range(self.K):
            if self.N[i] == 0:
                indices[i] = -np.inf  # force exploration
            else:
                bonus = np.sqrt(self.alpha * np.log(self.t) / self.N[i])
                indices[i] = self.mu_hat[i] + self.costs[i] - bonus
        return indices

    def select_arm(self) -> int:
        """Select next arm to pull according to LCB (minimization UCB)."""
        # Initialization: pull each arm once
        if self.t < self.K:
            return self.t

        indices = self._lcb_index()
        # Break ties randomly among arms with the smallest LCB
        min_val = np.min(indices)
        candidates = np.where(np.isclose(indices, min_val))[0]
        return int(self.env.rng.choice(candidates))

    def run(self, T: int, verbose: bool = False) -> Dict:
        """Run the UCB algorithm for T rounds.

        Parameters
        ----------
        T : int
            Number of rounds.
        verbose : bool
            Print progress every T/10 rounds.

        Returns
        -------
        dict with:
            cumulative_regret — array of cumulative regret over time
            arms_played       — array of arms played at each round
            mu_hat            — final empirical means
            N                 — final pull counts
        """
        regrets = np.zeros(T)
        arms_played = np.zeros(T, dtype=int)

        for t_idx in range(T):
            arm = self.select_arm()
            result = self.env.pull(arm)

            # Update statistics
            self.t += 1
            self.N[arm] += 1
            self.sum_losses[arm] += result["loss"]
            self.mu_hat[arm] = self.sum_losses[arm] / self.N[arm]

            regrets[t_idx] = self.env.cumulative_regret
            arms_played[t_idx] = arm

            if verbose and (t_idx + 1) % max(1, T // 10) == 0:
                print(
                    f"  t={t_idx+1:>6d}  "
                    f"regret={self.env.cumulative_regret:>8.1f}  "
                    f"N={self.N.tolist()}"
                )

        return {
            "cumulative_regret": regrets,
            "arms_played": arms_played,
            "mu_hat": self.mu_hat.copy(),
            "N": self.N.copy(),
        }


# ======================================================================
# EXP3 Algorithm for Costly Bandits  (minimizes theta_i = mu_i + p_i)
# ======================================================================

class EXP3Costly:
    """EXP3 algorithm adapted for costly bandits (minimises theta_i = mu_i + p_i).

    At each round t the algorithm:
      1. Computes mixed selection probabilities:
             q_i(t) = (1 - gamma) * w_i / sum_j w_j  +  gamma / K
      2. Draws arm I_t ~ q(·, t) and calls env.pull(I_t).
      3. Forms the loss estimate.  Because c_i is known it is added directly
         (no importance weighting needed for that part):
             hat_theta_i(t) = l_{I_t}(t) / q_{I_t}(t) * 1[i = I_t]  +  c_i
         This is unbiased for theta_i = mu_i + p_i and has lower variance than
         dividing the full (l + c) by q.
      4. Updates every arm's weight:
             log w_i <- log w_i  -  eta * hat_theta_i(t)
         i.e. all arms are down-weighted by their known cost each round, and
         the played arm is additionally down-weighted by its importance-weighted
         stochastic loss.

    Parameters
    ----------
    env : CostlyBanditEnv
        The bandit environment to interact with.
    eta : float, optional
        Learning rate for the exponential weight update.  Auto-tuned from T
        if not provided.
    gamma : float, optional
        Minimum per-arm exploration probability (mixed uniform component).
        Auto-tuned from T if not provided.
    T : int, optional
        Horizon used for auto-tuning eta and gamma (ignored if both are given).
    """

    def __init__(
        self,
        env: CostlyBanditEnv,
        eta: Optional[float] = None,
        gamma: Optional[float] = None,
        T: Optional[int] = None,
    ):
        self.env = env
        self.K = env.K
        self.costs = env.costs.copy()

        if eta is None or gamma is None:
            if T is None:
                raise ValueError(
                    "Provide T for auto-tuning, or supply both eta and gamma explicitly."
                )
            # Standard EXP3 tuning; losses l_i in [0,1], costs c_i in [0,1]
            auto_gamma = min(
                1.0,
                np.sqrt(self.K * np.log(self.K) / ((np.e - 1.0) * T)),
            )
            self.gamma = gamma if gamma is not None else auto_gamma
            self.eta = eta if eta is not None else self.gamma / self.K
        else:
            self.eta = eta
            self.gamma = gamma

        self.reset()

    def reset(self):
        """Reset algorithm state (also resets the environment)."""
        self.env.reset()
        # Store log-weights for numerical stability (log w_i; init = log(1) = 0)
        self.log_weights = np.zeros(self.K, dtype=float)
        self.t = 0
        return self

    def _probabilities(self) -> np.ndarray:
        """Compute the current mixed selection probability vector."""
        # Shift by max before exp to prevent overflow/underflow
        lw = self.log_weights - self.log_weights.max()
        w = np.exp(lw)
        return (1.0 - self.gamma) * (w / w.sum()) + self.gamma / self.K

    def select_arm(self) -> int:
        """Sample an arm according to the current EXP3 probabilities."""
        q = self._probabilities()
        return int(self.env.rng.choice(self.K, p=q))

    def run(self, T: int, verbose: bool = False) -> Dict:
        """Run EXP3 for T rounds.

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
            arms_played       — array of shape (T,) of arm indices played
            probabilities     — final selection probability vector
        """
        regrets = np.zeros(T)
        arms_played = np.zeros(T, dtype=int)

        for t_idx in range(T):
            # Compute q once; use the same vector for both arm selection and
            # the importance-weighted denominator (avoids any ambiguity).
            q = self._probabilities()
            arm = int(self.env.rng.choice(self.K, p=q))
            result = self.env.pull(arm)

            # Build combined update vector: known cost for all arms, plus the
            # importance-weighted stochastic loss for the played arm only.
            # hat_theta_i = c_i + (l_{arm}/q_{arm}) * 1[i=arm]
            # Combining into one subtraction avoids floating-point order-of-operations
            # drift that would occur with two separate in-place updates.
            loss_hat = result["loss"] / q[arm]
            update = self.costs.copy()
            update[arm] += loss_hat
            self.log_weights -= self.eta * update

            self.t += 1
            regrets[t_idx] = self.env.cumulative_regret
            arms_played[t_idx] = arm

            if verbose and (t_idx + 1) % max(1, T // 10) == 0:
                print(
                    f"  t={t_idx+1:>6d}  "
                    f"regret={self.env.cumulative_regret:>8.1f}  "
                    f"q={np.round(self._probabilities(), 3).tolist()}"
                )

        return {
            "cumulative_regret": regrets,
            "arms_played": arms_played,
            "probabilities": self._probabilities(),
        }


# ======================================================================
# Quick demo
# ======================================================================
if __name__ == "__main__":
    # Example: 5 arms
    #   Arm:     0      1      2      3      4
    #   mu_i:  0.3    0.5    0.2    0.6    0.4
    #   p_i:   0.1    0.05   0.3    0.02   0.15
    #   theta: 0.4    0.55   0.5    0.62   0.55
    #   Best arm: 0 with theta* = 0.4

    env = CostlyBanditEnv(
        K=5,
        costs=[0.1, 0.05, 0.3, 0.02, 0.15],
        means=[0.3, 0.5, 0.2, 0.6, 0.4],
        distribution="bernoulli",
        seed=42,
    )
    print("Environment:", env)
    print("Info:", env.info)
    print()

    T = 1000000

    # Run UCB
    ucb = UCBCostly(env, alpha=2.0)
    results_ucb = ucb.run(T=T, verbose=True)
    print(f"\n[UCB] Final cumulative regret: {results_ucb['cumulative_regret'][-1]:.1f}")
    print(f"Pull counts: {results_ucb['N'].tolist()}")
    print(f"Estimated mu: {np.round(results_ucb['mu_hat'], 3).tolist()}")
    print(f"True mu:      {env.means.tolist()}")
    print(f"True theta:   {env.theta.tolist()}")

    # Run EXP3
    print()
    # Create fresh environment for fair comparison
    env2 = CostlyBanditEnv(
        K=5,
        costs=[0.1, 0.05, 0.3, 0.02, 0.15],
        means=[0.3, 0.5, 0.2, 0.6, 0.4],
        distribution="bernoulli",
        seed=42,
    )
    exp3 = EXP3Costly(env2, T=T)
    print(f"EXP3 parameters: eta={exp3.eta}, gamma={exp3.gamma}")
    results_exp3 = exp3.run(T=T, verbose=True)
    print(f"\n[EXP3] Final cumulative regret: {results_exp3['cumulative_regret'][-1]:.1f}")
    print(f"Final probabilities: {np.round(results_exp3['probabilities'], 3).tolist()}")
    print(f"True theta:          {env2.theta.tolist()}")