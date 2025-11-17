from typing import Any, Callable, Optional

import numpy as np
from tqdm import tqdm

from _cond_int_cbn_mab import CondIntCBN_MAB
from _utils import rowdf_to_dict


class FixedContextNodeThompson:
    """Thompson Sampling for a single node with fixed context in conditional intervention CBN-MAB.
    
    This is the lowest level: for a specific node and specific context, we have multiple
    actions (values to set the node to), and we use Thompson Sampling to select which action.
    """

    def __init__(
        self,
        node: str,
        node_states: list,
        context: dict,
        mab: CondIntCBN_MAB,
        reward_to_float_converter: Optional[Callable] = None,
    ):
        self.node = node
        self.node_states = node_states
        self.context = context
        self.mab = mab
        self.reward_to_float_converter = reward_to_float_converter

        self.n_arms = len(self.node_states)
        self._initialize_run()

    def _initialize_run(self):
        """Initialize tracking variables for a new run."""
        self.total_pulls = 0
        self.arm_pull_counts = np.zeros(self.n_arms)
        
        # For Thompson Sampling with Beta distribution
        # Beta(alpha, beta) - start with uniform prior Beta(1, 1)
        self.arm_successes = np.ones(self.n_arms)  # alpha parameter (successes + 1)
        self.arm_failures = np.ones(self.n_arms)   # beta parameter (failures + 1)
        
        self.arm_rewards = np.zeros(self.n_arms)  # Track total rewards for final statistics
        self.arm_expected_rewards = np.zeros(self.n_arms)
        
        self.selected_arms = []
        self.observed_rewards = []
        self.best_arm = None

    def _select_arm_thompson(self):
        """Select arm using Thompson Sampling.
        
        Sample from Beta distribution for each arm and pick the one with highest sample.
        """
        sampled_values = np.zeros(self.n_arms)
        
        for arm_index in range(self.n_arms):
            # Sample from Beta(alpha, beta) for this arm
            sampled_values[arm_index] = np.random.beta(
                self.arm_successes[arm_index],
                self.arm_failures[arm_index]
            )
        
        return np.argmax(sampled_values)

    def step(self):
        """Execute one step: select arm, observe reward, update beliefs."""
        # Select arm using Thompson Sampling
        arm_index = self._select_arm_thompson()
        arm = self.node_states[arm_index]

        # Sample reward
        reward_sample = self.mab.sample_reward(
            do={self.node: arm},
            context=self.context,
            state_to_float_converter=self.reward_to_float_converter,
        )
        reward = reward_sample[0]

        # Update statistics
        self.arm_pull_counts[arm_index] += 1
        self.arm_rewards[arm_index] += reward
        self.total_pulls += 1
        
        # Update Beta distribution parameters
        # Assume rewards are in [0, 1]
        self.arm_successes[arm_index] += reward
        self.arm_failures[arm_index] += (1 - reward)
        
        # Track history
        self.selected_arms.append(arm)
        self.observed_rewards.append(reward)

    def record_details(self):
        """Compute final statistics after run completes."""
        self.arm_expected_rewards = np.nan_to_num(
            self.arm_rewards / self.arm_pull_counts,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        self.best_arm = np.argmax(self.arm_expected_rewards).item()

    def run(self, n_rounds, fresh_start=True):
        """Run Thompson Sampling for specified number of rounds."""
        if fresh_start:
            self._initialize_run()

        for _ in tqdm(range(n_rounds)):
            self.step()

        self.record_details()

        history = {
            "selected_arms": self.selected_arms,
            "observed_rewards": self.observed_rewards,
            "arm_expected_rewards": self.arm_expected_rewards,
            "best_arm": self.best_arm,
        }

        return history
