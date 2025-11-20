from typing import Any, Callable, Optional

import numpy as np
from tqdm import tqdm

from _c4_algo import C4_on_target
from _cond_int_cbn_mab import CondIntCBN_MAB
from _fixed_node_contextual_linucb import FixedNodeContextualLinUCB


class CondIntLinUCB:
    """Top-level orchestrator for Conditional-Intervention LinUCB.

    Uses per-node FixedNodeContextualLinUCB instances and selects nodes using
    a simple UCB-style node selector (same logic as CondIntUCB) to keep
    behaviour comparable.
    """

    def __init__(self, mab: CondIntCBN_MAB, reward_to_float_converter: Optional[Callable] = None, alpha: float = 1.0, lmbda: float = 1.0):
        self.mab = mab
        self.target = mab.target
        self.reward_to_float_converter = reward_to_float_converter

        self.candidate_nodes = list(self.mab.candidate_nodes)
        self.fixed_node_linucbs: dict[Any, FixedNodeContextualLinUCB] = {}
        for node in self.candidate_nodes:
            print(f"Creating LinUCBs for node {node}")
            self.fixed_node_linucbs[node] = FixedNodeContextualLinUCB(node, mab, reward_to_float_converter=reward_to_float_converter, alpha=alpha, lmbda=lmbda)

        self.n_nodes = len(self.candidate_nodes)

        self._initialize_run()

    def _initialize_run(self):
        for contextual_lin in self.fixed_node_linucbs.values():
            contextual_lin._initialize_run()
        self.total_pulls = 0
        self.node_pull_counts = np.zeros(self.n_nodes)
        self.node_rewards = np.zeros(self.n_nodes)
        self.node_expected_rewards = np.zeros(self.n_nodes)

        self.selected_nodes = []
        self.selected_nodes_idxs = []
        self.optimal_expected_reward = None
        self.observed_rewards = []
        self.instant_regrets = []
        self.cumulative_regrets = []
        self.best_node_and_policy = None

    def _update_ucb_score(self, node_index):
        if self.node_pull_counts[node_index] == 0:
            return np.inf
        avg_reward = self.node_rewards[node_index] / self.node_pull_counts[node_index]
        return avg_reward + np.sqrt(2 * np.log(self.total_pulls + 1) / self.node_pull_counts[node_index])

    def _select_node(self):
        ucb_scores = [self._update_ucb_score(i) for i in range(self.n_nodes)]
        return int(np.argmax(ucb_scores))

    def _step(self):
        node_index = self._select_node()
        node = self.candidate_nodes[node_index]

        contextual_lin = self.fixed_node_linucbs[node]
        contextual_lin._step()

        reward = contextual_lin.observed_rewards[-1]

        self.node_pull_counts[node_index] += 1
        self.node_rewards[node_index] += reward
        self.total_pulls += 1
        self.selected_nodes.append(node)
        self.selected_nodes_idxs.append(node_index)
        self.observed_rewards.append(reward)

    def _record_details(self):
        for contextual_lin in self.fixed_node_linucbs.values():
            contextual_lin.record_details()

        self.node_expected_rewards = np.nan_to_num(self.node_rewards / self.node_pull_counts, nan=0.0, posinf=0.0, neginf=0.0)
        self.expected_rewards = np.array([self.node_expected_rewards[i].item() for i in self.selected_nodes_idxs])

        best_node_index = int(np.argmax(self.node_expected_rewards))
        best_node = self.candidate_nodes[best_node_index]
        best_policy = self.fixed_node_linucbs[best_node].best_policy
        self.best_node_and_policy = (best_node, best_policy)

        if self.optimal_expected_reward is None:
            self.optimal_expected_reward = float(self.node_expected_rewards[best_node_index])

        # elementwise instant regrets and cumulative regrets
        self.instant_regrets = list(self.optimal_expected_reward - self.expected_rewards)
        self.cumulative_regrets = list(np.cumsum(self.instant_regrets))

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
        if fresh_start:
            self._initialize_run()
        for _ in tqdm(range(n_rounds)):
            self._step()
        return self._record_details()


if __name__ == "__main__":
    from pgmpy.utils import get_example_model

    bn = get_example_model("asia")
    mab = CondIntCBN_MAB(bn, target="dysp")
    cond_lin = CondIntLinUCB(mab)
    h = cond_lin.run(200)
    print("Total reward:", sum(h["observed_rewards"]))
