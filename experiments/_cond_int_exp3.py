from typing import Any, Callable, Optional

import numpy as np
from tqdm import tqdm

from _c4_algo import C4_on_target
from _cond_int_cbn_mab import CondIntCBN_MAB
from _fixed_node_contextual_exp3 import FixedNodeContextualEXP3


class CondIntEXP3:
    """Top-level conditional-intervention EXP3 over nodes.

    For each candidate node we maintain a FixedNodeContextualEXP3 instance. At each
    round we sample a node according to node-level EXP3 probabilities, run one step
    of that node's contextual EXP3, then update the node-level EXP3 weights with
    the observed reward.
    """

    def __init__(
        self,
        mab: CondIntCBN_MAB,
        reward_to_float_converter: Optional[Callable] = None,
        gamma: float = 0.07,
    ):
        self.mab = mab
        self.target = mab.target
        self.reward_to_float_converter = reward_to_float_converter

        self.candidate_nodes = list(self.mab.candidate_nodes)
        self.fixed_node_exp3s: dict[Any, FixedNodeContextualEXP3] = {}

        for node in self.candidate_nodes:
            print(f"Creating EXP3s for node {node}")
            self.fixed_node_exp3s[node] = FixedNodeContextualEXP3(
                node, mab, reward_to_float_converter=reward_to_float_converter, gamma=gamma
            )

        self.n_nodes = len(self.candidate_nodes)
        self.gamma = float(gamma)

        self._initialize_run()

    def _initialize_run(self):
        for contextual_exp3 in self.fixed_node_exp3s.values():
            contextual_exp3._initialize_run()

        self.t = 0
        self.node_weights = np.ones(self.n_nodes, dtype=float)
        self.node_probs = np.ones(self.n_nodes, dtype=float) / self.n_nodes

        self.selected_nodes = []
        self.selected_nodes_idxs = []
        self.observed_rewards = []
        self.instant_regrets = []
        self.cumulative_regrets = []
        self.node_expected_rewards = np.zeros(self.n_nodes)
        self.node_reward_sums = np.zeros(self.n_nodes)
        self.node_pull_counts = np.zeros(self.n_nodes)
        self.best_node_and_policy = None
        self.optimal_expected_reward = None

    def _update_node_probs(self):
        w = self.node_weights
        w_sum = np.sum(w)
        if w_sum <= 0:
            self.node_probs = np.ones(self.n_nodes) / self.n_nodes
        else:
            probs = (1 - self.gamma) * (w / w_sum) + self.gamma / self.n_nodes
            probs = np.clip(probs, 1e-12, 1.0)
            probs = probs / np.sum(probs)
            self.node_probs = probs

    def _select_node(self):
        self._update_node_probs()
        node_idx = int(np.random.choice(self.n_nodes, p=self.node_probs))
        return node_idx

    def _update_node_weights(self, node_idx: int, reward: float):
        p = self.node_probs[node_idx]
        x_hat = reward / p
        eta = self.gamma / self.n_nodes
        self.node_weights[node_idx] *= np.exp((eta * x_hat) / self.n_nodes)

        # bookkeeping
        self.node_reward_sums[node_idx] += reward
        self.node_pull_counts[node_idx] += 1

    def _step(self):
        node_idx = self._select_node()
        node = self.candidate_nodes[node_idx]

        contextual_exp3 = self.fixed_node_exp3s[node]
        contextual_exp3._step()

        reward = contextual_exp3.observed_rewards[-1]

        self._update_node_weights(node_idx, reward)

        # tracking
        self.t += 1
        self.selected_nodes.append(node)
        self.selected_nodes_idxs.append(node_idx)
        self.observed_rewards.append(reward)

    def _record_details(self):
        for contextual_exp3 in self.fixed_node_exp3s.values():
            contextual_exp3.record_details()

        # node expected rewards
        with np.errstate(divide="ignore", invalid="ignore"):
            self.node_expected_rewards = np.nan_to_num(
                self.node_reward_sums / self.node_pull_counts, nan=0.0, posinf=0.0, neginf=0.0
            )

        expected_rewards = [self.node_expected_rewards[i].item() for i in self.selected_nodes_idxs]

        best_node_index = int(np.argmax(self.node_expected_rewards))
        best_node = self.candidate_nodes[best_node_index]
        best_policy = self.fixed_node_exp3s[best_node].best_policy
        self.best_node_and_policy = (best_node, best_policy)

        if self.optimal_expected_reward is None:
            self.optimal_expected_reward = float(self.node_expected_rewards[best_node_index])

        # regrets
        self.instant_regrets = [self.optimal_expected_reward - r for r in expected_rewards]
        s = 0.0
        cum = []
        for ir in self.instant_regrets:
            s += ir
            cum.append(s)
        self.cumulative_regrets = cum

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
    mab_bf = CondIntCBN_MAB(bn, target="dysp")
    cond_exp3 = CondIntEXP3(mab_bf)
    h = cond_exp3.run(200)
    print("Total reward:", sum(h["observed_rewards"]))
