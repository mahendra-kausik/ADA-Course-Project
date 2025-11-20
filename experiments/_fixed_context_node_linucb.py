from typing import Any, Callable, Optional

import numpy as np
from tqdm import tqdm

from _cond_int_cbn_mab import CondIntCBN_MAB


class FixedContextNodeLinUCB:
    """LinUCB for a single node with fixed discrete context.

    Features: one-hot encoding of the context variables (concatenated).
    We maintain independent linear models per arm (A, b) as in standard LinUCB.
    """

    def __init__(
        self,
        node: str,
        node_states: list[Any],
        context: dict,
        mab: CondIntCBN_MAB,
        reward_to_float_converter: Optional[Callable] = None,
        alpha: float = 1.0,
        lmbda: float = 1.0,
    ):
        self.node = node
        self.node_states = node_states
        self.context = context
        self.mab = mab
        self.reward_to_float_converter = reward_to_float_converter

        # Prepare feature mapping info for this node's context variables
        self.context_vars = mab.node_contexts[self.node]
        self.context_state_order = [mab.bn.states[var] for var in self.context_vars]
        self.feature_dim = sum(len(states) for states in self.context_state_order)

        self.alpha = float(alpha)
        self.lmbda = float(lmbda)

        self.n_arms = len(self.node_states)
        self._initialize_run()

    def _initialize_run(self):
        # For each arm maintain A (D x D) and b (D)
        self.A = [self.lmbda * np.eye(self.feature_dim) for _ in range(self.n_arms)]
        self.b = [np.zeros(self.feature_dim) for _ in range(self.n_arms)]

        self.selected_arms = []
        self.observed_rewards = []
        self.arm_reward_sums = np.zeros(self.n_arms)
        self.arm_pull_counts = np.zeros(self.n_arms)
        self.arm_expected_rewards = np.zeros(self.n_arms)
        self.cumulative_regrets = []
        self.best_arm = None
        self.optimal_expected_reward = None

    def _featurize(self, context: dict) -> np.ndarray:
        # One-hot concatenation in the order of self.context_vars
        x = np.zeros(self.feature_dim)
        idx = 0
        for var_states, var in zip(self.context_state_order, self.context_vars):
            state = context.get(var)
            # find index within var_states
            try:
                pos = var_states.index(state)
            except ValueError:
                # fallback: if state not found, leave zeros for that block
                pos = None
            if pos is not None:
                x[idx + pos] = 1.0
            idx += len(var_states)
        return x

    def _select_arm(self):
        x = self._featurize(self.context)
        scores = np.zeros(self.n_arms)
        for i in range(self.n_arms):
            A_inv = np.linalg.inv(self.A[i])
            theta = A_inv.dot(self.b[i])
            est = float(x.dot(theta))
            bonus = self.alpha * np.sqrt(float(x.dot(A_inv).dot(x)))
            scores[i] = est + bonus
        return int(np.argmax(scores))

    def _update(self, arm: int, reward: float, x: np.ndarray):
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
        self.arm_reward_sums[arm] += reward
        self.arm_pull_counts[arm] += 1

    def step(self):
        chosen = self._select_arm()
        intervention = {self.node: self.node_states[chosen]}
        raw = self.mab.sample_reward(
            do=intervention,
            context=self.context,
            state_to_float_converter=self.reward_to_float_converter,
        )[0]

        # convert reward
        try:
            reward = float(raw)
        except Exception:
            s = str(raw).strip().lower()
            if s in ("yes", "true", "1"):
                reward = 1.0
            elif s in ("no", "false", "0"):
                reward = 0.0
            else:
                raise ValueError(
                    f"Cannot convert sampled reward {raw!r} to float. Provide reward_to_float_converter."
                )

        reward = float(np.clip(reward, 0.0, 1.0))
        x = self._featurize(self.context)
        self._update(chosen, reward, x)

        self.selected_arms.append(chosen)
        self.observed_rewards.append(reward)

    def record_details(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            est = np.nan_to_num(self.arm_reward_sums / self.arm_pull_counts, nan=0.0, posinf=0.0, neginf=0.0)
        self.arm_expected_rewards = est
        self.best_arm = int(np.argmax(self.arm_expected_rewards))
        if self.optimal_expected_reward is None:
            self.optimal_expected_reward = float(self.arm_expected_rewards[self.best_arm])

        expected_rewards_of_selected = [self.arm_expected_rewards[a].item() for a in self.selected_arms]
        instant_regrets = [self.optimal_expected_reward - r for r in expected_rewards_of_selected]
        s = 0.0
        cum = []
        for ir in instant_regrets:
            s += ir
            cum.append(s)
        self.cumulative_regrets = cum

        history = {
            "selected_arms": self.selected_arms,
            "observed_rewards": self.observed_rewards,
            "cum_regrets": self.cumulative_regrets,
            "best_arm": self.best_arm,
            "arm_expected_rewards": self.arm_expected_rewards,
        }
        return history

    def run(self, n_rounds: int, fresh_start: bool = True):
        if fresh_start:
            self._initialize_run()
        for _ in tqdm(range(n_rounds)):
            self.step()
        return self.record_details()


if __name__ == "__main__":
    from pgmpy.utils import get_example_model
    from _utils import rowdf_to_dict

    bn = get_example_model("asia")
    mab = CondIntCBN_MAB(bn, target="dysp")
    node = "either"
    node_states = mab.bn.states[node]
    context_df = mab.bn.simulate(n_samples=1, show_progress=False)[mab.node_contexts[node]]
    context = rowdf_to_dict(context_df)

    lin = FixedContextNodeLinUCB(node, node_states, context, mab)
    h = lin.run(100)
    print("Total reward:", sum(h["observed_rewards"]))
