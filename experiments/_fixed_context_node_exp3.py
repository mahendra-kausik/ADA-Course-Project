from typing import Any, Callable, Optional

import numpy as np
from tqdm import tqdm

from _cond_int_cbn_mab import CondIntCBN_MAB


class FixedContextNodeEXP3:
    """EXP3 for a single node with fixed context in conditional intervention CBN-MAB.

    Matches the interface of `FixedContextNodeUCB` and `FixedContextNodeThompson`:
    - `run(n_rounds, fresh_start=True)` returns a history dict with keys
      `selected_arms`, `observed_rewards`, `cum_regrets`, `best_arm`, `arm_expected_rewards`.
    """

    def __init__(
        self,
        node: str,
        node_states: list[Any],
        context: dict,
        mab: CondIntCBN_MAB,
        reward_to_float_converter: Optional[Callable] = None,
        gamma: float = 0.07,
    ):
        self.node = node
        self.node_states = node_states
        self.context = context
        self.mab = mab
        self.reward_to_float_converter = reward_to_float_converter

        self.n_arms = len(self.node_states)

        # EXP3 hyperparameter: mixing/exploration parameter
        self.gamma = float(gamma)

        self._initialize_run()

    def _initialize_run(self):
        self.t = 0
        self.weights = np.ones(self.n_arms, dtype=float)
        self.probs = np.ones(self.n_arms, dtype=float) / self.n_arms

        self.selected_arms = []
        self.observed_rewards = []

        self.arm_reward_sums = np.zeros(self.n_arms)
        self.arm_expected_rewards = np.zeros(self.n_arms)
        self.cumulative_regrets = []
        self.best_arm = None
        self.optimal_expected_reward = None

    def _update_probs(self):
        w = self.weights
        w_sum = np.sum(w)
        if w_sum <= 0:
            # reset to uniform if numerical issue
            self.probs = np.ones(self.n_arms) / self.n_arms
        else:
            probs = (1 - self.gamma) * (w / w_sum) + self.gamma / self.n_arms
            # numerical safety
            probs = np.clip(probs, 1e-12, 1.0)
            probs = probs / np.sum(probs)
            self.probs = probs

    def _select_arm(self):
        self._update_probs()
        arm = np.random.choice(self.n_arms, p=self.probs)
        return int(arm)

    def _update(self, chosen_arm: int, reward: float):
        # reward is assumed in [0,1]
        p = self.probs[chosen_arm]
        # importance-weighted reward estimate
        x_hat = reward / p
        # learning rate (eta). Using standard choice eta = gamma / K
        eta = self.gamma / self.n_arms
        # weight update
        self.weights[chosen_arm] *= np.exp((eta * x_hat) / self.n_arms)

        # bookkeeping
        self.arm_reward_sums[chosen_arm] += reward

    def step(self):
        chosen = self._select_arm()
        intervention = {self.node: self.node_states[chosen]}

        raw_reward = self.mab.sample_reward(
            do=intervention,
            context=self.context,
            state_to_float_converter=self.reward_to_float_converter,
        )[0]

        # Convert reward to float robustly.
        # If raw_reward is already numeric, prefer that. Otherwise use provided converter if available.
        if isinstance(raw_reward, (int, float, np.floating, np.integer)):
            reward = float(raw_reward)
        elif self.reward_to_float_converter is not None:
            reward = float(self.reward_to_float_converter(raw_reward))
        else:
            try:
                reward = float(raw_reward)
            except Exception:
                # Common string encodings: map yes/no/true/false/0/1 -> 1/0
                s = str(raw_reward).strip().lower()
                if s in ("yes", "true", "1"):
                    reward = 1.0
                elif s in ("no", "false", "0"):
                    reward = 0.0
                else:
                    raise ValueError(
                        f"Cannot convert sampled reward {raw_reward!r} to float. "
                        f"Provide a `reward_to_float_converter` when constructing this EXP3 instance."
                    )

        # clamp reward to [0,1]
        reward = float(np.clip(reward, 0.0, 1.0))

        self._update(chosen, reward)

        self.selected_arms.append(chosen)
        self.observed_rewards.append(reward)

        self.t += 1

    def record_details(self):
        # estimated expected rewards per arm
        counts = np.bincount(np.array(self.selected_arms, dtype=int), minlength=self.n_arms)
        with np.errstate(divide="ignore", invalid="ignore"):
            est = np.nan_to_num(self.arm_reward_sums / counts, nan=0.0, posinf=0.0, neginf=0.0)
        self.arm_expected_rewards = est

        # best arm by empirical mean
        self.best_arm = int(np.argmax(self.arm_expected_rewards))

        if self.optimal_expected_reward is None:
            self.optimal_expected_reward = float(self.arm_expected_rewards[self.best_arm])

        # compute cumulative regrets
        expected_rewards_of_selected = [self.arm_expected_rewards[a].item() for a in self.selected_arms]
        instant_regrets = [self.optimal_expected_reward - r for r in expected_rewards_of_selected]
        # accumulate
        cum = []
        s = 0.0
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
    context_vars = mab.node_contexts[node]
    context_df = mab.bn.simulate(n_samples=1, show_progress=False)[context_vars]
    context = rowdf_to_dict(context_df)

    exp3 = FixedContextNodeEXP3(node, node_states, context, mab)
    h = exp3.run(200)
    print("Selected arms:", h["selected_arms"][:10])
    print("Total reward:", sum(h["observed_rewards"]))
