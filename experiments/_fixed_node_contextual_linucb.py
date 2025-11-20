from copy import deepcopy
from itertools import product as cartesian_product
from typing import Any, Callable, Optional

import numpy as np
from tqdm import tqdm

from _cond_int_cbn_mab import CondIntCBN_MAB
from _fixed_context_node_linucb import FixedContextNodeLinUCB
from _utils import rowdf_to_dict


class FixedNodeContextualLinUCB:
    """Uncoupled contextual LinUCB: one LinUCB per discrete context for a node."""

    def __init__(
        self,
        node: str,
        mab: CondIntCBN_MAB,
        reward_to_float_converter: Optional[Callable] = None,
        alpha: float = 1.0,
        lmbda: float = 1.0,
    ):
        self.node = node
        self.bn_states: dict = mab.bn.states
        self.reward_to_float_converter = reward_to_float_converter
        self.context_sampler: Callable = mab.sample_context
        self.context_vars: list[Any] = mab.node_contexts[self.node]
        self.context_states: list[dict] = self._construct_context_states(mab)

        self.n_contexts = len(self.context_states)
        self.linucbs: list[FixedContextNodeLinUCB] = []
        for context in self.context_states:
            node_states = mab.bn.states[self.node]
            self.linucbs.append(
                FixedContextNodeLinUCB(
                    self.node,
                    node_states,
                    context,
                    mab,
                    reward_to_float_converter=reward_to_float_converter,
                    alpha=alpha,
                    lmbda=lmbda,
                )
            )

        self._initialize_run()

    def _initialize_run(self):
        for l in self.linucbs:
            l._initialize_run()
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

        lin = self.linucbs[context_index]
        lin.step()

        self.total_pulls += 1
        self.contexts_idxs.append(context_index)
        self.selected_arms.append(lin.selected_arms[-1])
        self.observed_rewards.append(lin.observed_rewards[-1])

    def record_details(self):
        for l in self.linucbs:
            l.record_details()

        for i in range(self.total_pulls):
            context_index = self.contexts_idxs[i]
            lin = self.linucbs[context_index]
            optimal_arm = lin.best_arm
            pulled_arm = self.selected_arms[i]
            instant_regret = lin.arm_expected_rewards[optimal_arm] - lin.arm_expected_rewards[pulled_arm]
            if i == 0:
                cum_regret = instant_regret
            else:
                cum_regret = self.cumulative_regrets[-1] + instant_regret
            self.cumulative_regrets.append(cum_regret)

        self.best_policy = np.zeros(self.n_contexts)
        for i in range(self.n_contexts):
            self.best_policy[i] = self.linucbs[i].best_arm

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
    c_lin = FixedNodeContextualLinUCB(node, mab)
    h = c_lin.run(100)
    print("Observed rewards (first 10):", h["observed_rewards"][:10])
