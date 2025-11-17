from itertools import product as cartesian_product
from typing import Any, Callable, Optional

import numpy as np
from tqdm import tqdm

from _cond_int_cbn_mab import CondIntCBN_MAB
from _fixed_context_node_thompson import FixedContextNodeThompson
from _utils import rowdf_to_dict


class FixedNodeContextualThompson:
    """Run contextual Thompson Sampling on a node of a conditional intervention CBN-MAB problem.
    
    For each context, maintains a separate Thompson Sampling instance.
    At each iteration, samples a context, then runs Thompson Sampling for that context.
    """

    def __init__(
        self,
        node: str,
        mab: CondIntCBN_MAB,
        reward_to_float_converter: Optional[Callable] = None,
    ):
        self.node = node
        self.bn_states: dict = mab.bn.states
        self.reward_to_float_converter = reward_to_float_converter
        
        self.context_sampler: Callable = mab.sample_context
        self.reward_sampler: Callable = mab.sample_reward
        
        self.context_vars: list[Any] = mab.node_contexts[self.node]
        self.context_states: list[dict] = self._construct_context_states()
        self.n_contexts = len(self.context_states)
        
        # Create Thompson Sampling instance for each context
        self.thompson_samplers: list[FixedContextNodeThompson] = []
        for context in self.context_states:
            node_states = mab.bn.states[self.node]
            self.thompson_samplers += [
                FixedContextNodeThompson(
                    self.node,
                    node_states,
                    context,
                    mab,
                    reward_to_float_converter=self.reward_to_float_converter,
                )
            ]
        
        self._initialize_run()

    def _initialize_run(self):
        for i in range(self.n_contexts):
            self.thompson_samplers[i]._initialize_run()
        
        self.total_pulls = 0
        self.contexts_idxs: list[int] = []
        self.selected_arms = []
        self.observed_rewards = []
        self.cumulative_regrets = []
        self.best_policy: dict[Any, Any] = None

    def _step(self):
        # Sample context for this round
        context_df = self.context_sampler(self.node)
        context: dict[str, Any] = rowdf_to_dict(context_df)
        context_index: int = self.context_states.index(context)
        
        # One Thompson Sampling step for this context
        ts = self.thompson_samplers[context_index]
        ts.step()
        
        # Update tracking
        self.total_pulls += 1
        self.contexts_idxs += [context_index]
        self.selected_arms += [ts.selected_arms[-1]]
        self.observed_rewards += [ts.observed_rewards[-1]]

    def record_details(self):
        # Record details in Thompson Sampling instances
        for ts in self.thompson_samplers:
            ts.record_details()

        # Compute cumulative regret
        for i in range(self.total_pulls):
            context_index = self.contexts_idxs[i]
            ts = self.thompson_samplers[context_index]
            optimal_arm = ts.best_arm
            pulled_arm_state = self.selected_arms[i]
            
            # Convert pulled arm state to index
            pulled_arm = ts.node_states.index(pulled_arm_state)
            
            instant_regret = (
                ts.arm_expected_rewards[optimal_arm]
                - ts.arm_expected_rewards[pulled_arm]
            )
            
            if i == 0:
                cum_regret = instant_regret
            else:
                cum_regret = self.cumulative_regrets[-1] + instant_regret
            
            self.cumulative_regrets += [cum_regret]

        # Best policy: best arm for each context
        self.best_policy = np.zeros(self.n_contexts)
        for i in range(len(self.context_states)):
            self.best_policy[i] = self.thompson_samplers[i].best_arm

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

        history = self.record_details()
        return history

    def _construct_context_states(self):
        state_lists: list[list] = [
            self.bn_states[var] for var in self.context_vars
        ]
        context_states_lsts: list[tuple] = list(cartesian_product(*state_lists))
        context_states: list[dict] = [
            dict(zip(self.context_vars, states_list))
            for states_list in context_states_lsts
        ]
        return context_states
