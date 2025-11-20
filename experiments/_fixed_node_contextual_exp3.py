from copy import deepcopy
from itertools import product as cartesian_product
from typing import Any, Callable, Optional

import numpy as np
from tqdm import tqdm

from _cond_int_cbn_mab import CondIntCBN_MAB
from _fixed_context_node_exp3 import FixedContextNodeEXP3
from _utils import rowdf_to_dict


class FixedNodeContextualEXP3:
    """Run uncoupled contextual EXP3 on a node: one EXP3 per discrete context.

    Mirrors FixedNodeContextualUCB API so CondIntEXP3 can use it analogously.
    """

    def __init__(
        self,
        node: str,
        mab: CondIntCBN_MAB,
        reward_to_float_converter: Optional[Callable] = None,
        gamma: float = 0.07,
    ):
        self.node = node
        self.bn_states: dict = mab.bn.states
        self.reward_to_float_converter = reward_to_float_converter
        self.context_sampler: Callable = mab.sample_context
        self.reward_sampler: Callable = mab.sample_reward

        self.context_vars: list[Any] = mab.node_contexts[self.node]
        self.context_states: list[dict] = self._construct_context_states(mab)

        self.n_contexts = len(self.context_states)

        self.exp3s: list[FixedContextNodeEXP3] = []
        for context in self.context_states:
            node_states = mab.bn.states[self.node]
            self.exp3s.append(
                FixedContextNodeEXP3(
                    self.node,
                    node_states,
                    context,
                    mab,
                    reward_to_float_converter=reward_to_float_converter,
                    gamma=gamma,
                )
            )

        self._initialize_run()

    def _initialize_run(self):
        for e in self.exp3s:
            e._initialize_run()
        self.total_pulls = 0
        self.contexts_idxs = []
        self.selected_arms = []
        self.observed_rewards = []
        self.cumulative_regrets = []
        self.best_policy = None

    def _step(self):
        context_df = self.context_sampler(self.node)
        context: dict[str, Any] = rowdf_to_dict(context_df)
        context_index: int = self.context_states.index(context)

        exp3 = self.exp3s[context_index]
        exp3.step()

        self.total_pulls += 1
        self.contexts_idxs.append(context_index)
        self.selected_arms.append(exp3.selected_arms[-1])
        self.observed_rewards.append(exp3.observed_rewards[-1])

    def record_details(self):
        for e in self.exp3s:
            e.record_details()

        # compute cumulative regrets
        for i in range(self.total_pulls):
            context_index = self.contexts_idxs[i]
            exp3 = self.exp3s[context_index]
            optimal_arm = exp3.best_arm
            pulled_arm = self.selected_arms[i]
            instant_regret = exp3.arm_expected_rewards[optimal_arm] - exp3.arm_expected_rewards[pulled_arm]
            if i == 0:
                cum_regret = instant_regret
            else:
                cum_regret = self.cumulative_regrets[-1] + instant_regret
            self.cumulative_regrets.append(cum_regret)

        # best policy: best arm for each context
        self.best_policy = np.zeros(self.n_contexts)
        for i in range(self.n_contexts):
            self.best_policy[i] = self.exp3s[i].best_arm

        history = {
            "sampled_contexts": self.contexts_idxs,
            "contexts list": self.context_states,
            "selected_arms": self.selected_arms,
            "observed_rewards": self.observed_rewards,
            "cum_regrets": self.cumulative_regrets,
            "best_policy": self.best_policy,
        }

        return history

    def run(self, n_rounds, fresh_start=True):
        if fresh_start:
            self._initialize_run()

        for _ in tqdm(range(n_rounds)):
            self._step()

        return self.record_details()

    def _construct_context_states(self, mab: CondIntCBN_MAB):
        state_lists: list[list] = [mab.bn.states[var] for var in self.context_vars]
        context_states_lsts = list(cartesian_product(*state_lists))
        context_states = [dict(zip(self.context_vars, states_list)) for states_list in context_states_lsts]
        return context_states


if __name__ == "__main__":
    from pgmpy.utils import get_example_model

    bn = get_example_model("asia")
    from _cond_int_cbn_mab import CondIntCBN_MAB

    mab = CondIntCBN_MAB(bn, target="dysp")
    node = "either"
    contextual_exp3 = FixedNodeContextualEXP3(node, mab)
    h = contextual_exp3.run(200)
    print("Observed rewards (first 10):", h["observed_rewards"][:10])
