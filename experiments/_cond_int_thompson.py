from itertools import accumulate
from typing import Any, Callable, Optional

import numpy as np
from tqdm import tqdm

from _c4_algo import C4_on_target
from _cond_int_cbn_mab import CondIntCBN_MAB
from _fixed_node_contextual_thompson import FixedNodeContextualThompson


class CondIntThompson:
    """
    Conditional Intervention Thompson Sampling algorithm.
    
    Uses Thompson Sampling to select which node to intervene on,
    then runs contextual Thompson Sampling on that node.
    """

    def __init__(
        self,
        mab: CondIntCBN_MAB,
        reward_to_float_converter: Optional[Callable] = None,
    ):
        self.mab = mab
        self.target = mab.target
        self.reward_to_float_converter = reward_to_float_converter

        # Initialize contextual Thompson Sampling for each candidate node
        self.candidate_nodes = list(self.mab.candidate_nodes)
        
        self.fixed_node_thompson: dict[Any, FixedNodeContextualThompson] = {}
        for node in self.candidate_nodes:
            print(f"Creating Thompson Samplers for node {node}")
            print(f"\tstates: {mab.bn.states[node]}")
            self.fixed_node_thompson[node] = FixedNodeContextualThompson(
                node, mab, reward_to_float_converter
            )

        self.n_nodes = len(self.candidate_nodes)
        self._initialize_run()

    def _initialize_run(self):
        for contextual_ts in self.fixed_node_thompson.values():
            contextual_ts._initialize_run()
        
        self.total_pulls = 0
        self.node_pull_counts = np.zeros(self.n_nodes)
        
        # Thompson Sampling with Beta distributions for nodes
        self.node_successes = np.ones(self.n_nodes)
        self.node_failures = np.ones(self.n_nodes)
        
        self.node_rewards = np.zeros(self.n_nodes)
        self.node_expected_rewards = np.zeros(self.n_nodes)
        
        self.selected_nodes = []
        self.selected_nodes_idxs = []
        self.optimal_expected_reward = None
        self.observed_rewards = []
        self.instant_regrets = []
        self.cumulative_regrets = []
        self.best_node_and_policy: tuple[Any, dict[Any, Any]]

    def _select_node_thompson(self):
        """Select a node using Thompson Sampling."""
        sampled_values = np.zeros(self.n_nodes)
        
        for node_index in range(self.n_nodes):
            # Sample from Beta distribution for this node
            sampled_values[node_index] = np.random.beta(
                self.node_successes[node_index],
                self.node_failures[node_index]
            )
        
        return np.argmax(sampled_values)

    def _step(self):
        # Select node using Thompson Sampling
        node_index = self._select_node_thompson()
        node = self.candidate_nodes[node_index]

        # Run one step of contextual Thompson Sampling for selected node
        contextual_ts = self.fixed_node_thompson[node]
        contextual_ts._step()

        # Get reward from last step
        reward = contextual_ts.observed_rewards[-1]

        # Update node-level Thompson Sampling
        self.node_pull_counts[node_index] += 1
        self.node_rewards[node_index] += reward
        self.node_successes[node_index] += reward
        self.node_failures[node_index] += (1 - reward)
        
        self.total_pulls += 1
        self.selected_nodes.append(node)
        self.selected_nodes_idxs.append(node_index)
        self.observed_rewards.append(reward)

    def _record_details(self):
        # Record details in contextual Thompson Sampling instances
        for contextual_ts in self.fixed_node_thompson.values():
            contextual_ts.record_details()

        # Find best node and policy
        self.node_expected_rewards = np.nan_to_num(
            self.node_rewards / self.node_pull_counts,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        
        self.expected_rewards = [
            self.node_expected_rewards[i].item() for i in self.selected_nodes_idxs
        ]
        
        best_node_index = np.argmax(self.node_expected_rewards).item()
        best_node = self.candidate_nodes[best_node_index]
        best_policy = self.fixed_node_thompson[best_node].best_policy
        
        self.best_node_and_policy = (best_node, best_policy)

        # Compute cumulative regret
        if self.optimal_expected_reward is None:
            self.optimal_expected_reward = self.node_expected_rewards[best_node_index]

        self.instant_regrets = self.optimal_expected_reward - self.expected_rewards
        assert np.all(
            self.instant_regrets >= -0.001
        ), "Instant regret should never be negative."
        self.cumulative_regrets = list(accumulate(self.instant_regrets))

        history = {
            "selected_nodes": self.selected_nodes,
            "observed_rewards": self.observed_rewards,
            "instant_regrets": self.instant_regrets,
            "cumulative_regrets": self.cumulative_regrets,
            "best_node_and_policy": self.best_node_and_policy,
            "node_expected_rewards": self.node_expected_rewards,
        }

        return history

    def run(self, n_rounds: int, fresh_start: bool = True):
        """Run Conditional Intervention Thompson Sampling for specified rounds."""
        if fresh_start:
            self._initialize_run()

        for _ in tqdm(range(n_rounds)):
            self._step()

        history = self._record_details()
        return history


# Example usage
if __name__ == "__main__":
    from pgmpy.utils import get_example_model

    bn = get_example_model("asia")

    def yes_is_zero_converter(s: str):
        if s == "yes":
            return 0
        elif s == "no":
            return 1
        else:
            raise ValueError(
                "Reward to convert must be yes or no if one uses this converter."
            )

    mab_bf = CondIntCBN_MAB(bn, target="dysp")
    mab_mgiss = CondIntCBN_MAB(
        bn, target="dysp", search_space_reduction_func=C4_on_target
    )
    
    cond_thompson_bf = CondIntThompson(mab_bf, reward_to_float_converter=yes_is_zero_converter)
    cond_thompson_mgiss = CondIntThompson(
        mab_mgiss, reward_to_float_converter=yes_is_zero_converter
    )

    n_rounds = 1000
    history_bf = cond_thompson_bf.run(n_rounds)
    print("Total Reward:", sum(history_bf["observed_rewards"]))
    print("Cumulative Regret:", history_bf["cumulative_regrets"][-1])

    history_mgiss = cond_thompson_mgiss.run(n_rounds)
    print("Total Reward:", sum(history_mgiss["observed_rewards"]))
    print("Cumulative Regret:", history_mgiss["cumulative_regrets"][-1])

    from matplotlib.pyplot import legend, plot, show, title

    title("Cumulative Regret Curves - Thompson Sampling")
    plot(history_bf["cumulative_regrets"], label="Brute-force")
    plot(history_mgiss["cumulative_regrets"], label="mGISS")
    legend()
    try:
        show()
    except RuntimeError as e:
        print(e)
