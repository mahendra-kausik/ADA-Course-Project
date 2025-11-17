import concurrent.futures
import argparse
from datetime import datetime
import pickle
import numpy as np
import matplotlib.pyplot as plt
import logging

from pgmpy.global_vars import logger
# Reduce pgmpy info/warning noise (floating point adjustments)
logger.setLevel(logging.ERROR)

from pgmpy.utils import get_example_model

from _c4_algo import C4_on_target
from _cond_int_cbn_mab import CondIntCBN_MAB
from _cond_int_thompson import CondIntThompson
from _utils import most_common_list_element


MAX_WORKERS = 2
DATASETS_TARGETS_DCT = {
    # "asia": "dysp",
    "sachs": "Akt"
}


def generate_reward_converter(bn, target):
    target_states: list = bn.states[target]
    n = len(target_states)
    if n < 2:
        raise ValueError("Target should have at least 2 possible states.")
    state_value_dict = {state: i / (n - 1) for i, state in enumerate(target_states)}
    return RewardConverter(state_value_dict)


class RewardConverter:
    def __init__(self, state_value_dict: callable):
        self.state_value_dict = state_value_dict

    def __call__(self, state):
        return self.state_value_dict[state]


def single_run(run_number, N_RUNS, dataset, target, N_ROUNDS, node_selection_method: str):
    """Worker function: construct MAB + Thompson inside the worker to avoid pickling."""
    assert node_selection_method in ("bf", "mgiss")
    print(f"\n==Run {run_number}/{N_RUNS} for dataset {dataset} target {target} [{node_selection_method}]==")

    # Build BN and reward converter inside worker
    bn = get_example_model(dataset)
    reward_conv = generate_reward_converter(bn, target)

    if node_selection_method == "bf":
        mab = CondIntCBN_MAB(bn, target=target, verbose_search_space=True)
    else:
        mab = CondIntCBN_MAB(bn, target=target, search_space_reduction_func=C4_on_target, verbose_search_space=True)

    cond_thompson = CondIntThompson(mab, reward_to_float_converter=reward_conv)

    history = cond_thompson.run(N_ROUNDS)
    print("Total Reward:", sum(history["observed_rewards"]))
    print("Cumulative Regret:", history["cumulative_regrets"][-1])

    return {node_selection_method: history}


def main(n_runs: int, n_rounds: int, max_workers: int):
    for name, target in DATASETS_TARGETS_DCT.items():
        print(f"\n\n=== Dataset: {name}; Target: {target} ===")

        # Build small MABs in main process to get node counts (for plotting/labels)
        bn_for_counts = get_example_model(name)
        mab_bf_counts = CondIntCBN_MAB(bn_for_counts, target=target, verbose_search_space=False)
        n_nodes_bf = len(mab_bf_counts.candidate_nodes)
        mab_mgiss_counts = CondIntCBN_MAB(bn_for_counts, target=target, search_space_reduction_func=C4_on_target, verbose_search_space=False)
        n_nodes_mgiss = len(mab_mgiss_counts.candidate_nodes)
        mGISS_fraction = round(n_nodes_mgiss / n_nodes_bf, 2) if n_nodes_bf > 0 else 0
        # Free up small objects
        del mab_bf_counts, mab_mgiss_counts, bn_for_counts

        # Brute-force
        histories_bf = []
        print("Starting brute-force Thompson runs")
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(single_run, run, n_runs, name, target, n_rounds, "bf") for run in range(n_runs)]
            try:
                for future in concurrent.futures.as_completed(futures):
                    res = future.result()
                    histories_bf.append(res["bf"])
            except KeyboardInterrupt:
                print("KeyboardInterrupt detected — shutting down executor and cancelling remaining runs.")
                # Cancel remaining futures and stop waiting
                executor.shutdown(wait=False, cancel_futures=True)
                raise

        # mGISS
        histories_mgiss = []
        print("Starting mGISS Thompson runs")
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(single_run, run, n_runs, name, target, n_rounds, "mgiss") for run in range(n_runs)]
            try:
                for future in concurrent.futures.as_completed(futures):
                    res = future.result()
                    histories_mgiss.append(res["mgiss"])
            except KeyboardInterrupt:
                print("KeyboardInterrupt detected — shutting down executor and cancelling remaining runs.")
                executor.shutdown(wait=False, cancel_futures=True)
                raise

        # Aggregate cumulative regrets
        cum_regrets_array_bf = np.array([h["cumulative_regrets"] for h in histories_bf])
        averaged_cum_regrets_bf = np.mean(cum_regrets_array_bf, axis=0)

        cum_regrets_array_mgiss = np.array([h["cumulative_regrets"] for h in histories_mgiss])
        averaged_cum_regrets_mgiss = np.mean(cum_regrets_array_mgiss, axis=0)

        # Probability-of-(most-common)-best-node (keeps same semantics as UCB runner)
        bf_sel_nodes = np.array([h["selected_nodes"] for h in histories_bf])
        bf_best_node = most_common_list_element([h["best_node_and_policy"][0] for h in histories_bf])
        bf_mask = bf_sel_nodes == bf_best_node
        bf_probs_best_node = bf_mask.mean(axis=0)

        mgiss_sel_nodes = np.array([h["selected_nodes"] for h in histories_mgiss])
        mgiss_best_node = most_common_list_element([h["best_node_and_policy"][0] for h in histories_mgiss])
        mgiss_mask = mgiss_sel_nodes == mgiss_best_node
        mgiss_probs_best_node = mgiss_mask.mean(axis=0)

        # Save results
        timestamp = datetime.now().strftime("%d_%H_%M_%S")
        with open(f"./Results/condthompson_histories_{name}_{n_runs}runs_{n_rounds}rounds_{timestamp}.pkl", "wb") as handle:
            pickle.dump({"bf": histories_bf, "mgiss": histories_mgiss}, handle)

        with open(f"./Results/condthompson_metrics_{name}_{n_runs}runs_{n_rounds}rounds_{timestamp}.pkl", "wb") as handle:
            pickle.dump({
                "avg_cumulative_regrets_bf": averaged_cum_regrets_bf,
                "avg_cumulative_regrets_mgiss": averaged_cum_regrets_mgiss,
                "probs_best_node_bf": bf_probs_best_node,
                "probs_best_node_mgiss": mgiss_probs_best_node,
            }, handle)

        # Plot (labels mirror run_cond_int_ucb_on_bnlearn_datasets.py)
        plt.figure(figsize=(5, 7))
        fig, axs = plt.subplots(2, 1, figsize=(4, 6))
        fig.suptitle(f"{name} dataset ({n_nodes_bf} nodes) - Thompson")

        axs[0].plot(averaged_cum_regrets_bf, label=f"Brute-force ({n_nodes_bf} nodes)", color="red")
        axs[0].plot(averaged_cum_regrets_mgiss, label=f"mGISS (fraction: {mGISS_fraction})", color="darkblue")
        axs[0].legend(frameon=False, loc="lower right")
        axs[0].set_ylabel("Cumulative Regret")
        axs[0].tick_params(axis="x", labelbottom=False)
        axs[0].spines["top"].set_visible(False)
        axs[0].spines["right"].set_visible(False)

        axs[1].plot(bf_probs_best_node, label=f"Brute-force ({n_nodes_bf} nodes)", color="red")
        axs[1].plot(mgiss_probs_best_node, label=f"mGISS (fraction: {mGISS_fraction})", color="darkblue")
        axs[1].set_xlabel("Rounds")
        axs[1].set_ylabel("Probability of Best Node")
        axs[1].legend(frameon=False, loc="lower right")
        axs[1].spines["top"].set_visible(False)
        axs[1].spines["right"].set_visible(False)

        plt.tight_layout()
        plt.savefig(f"./Images/condts_results_{name}_{n_runs}runs_{n_rounds}rounds_{timestamp}.png")
        try:
            plt.show()
        except RuntimeError:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_runs", type=int, default=2)
    parser.add_argument("--n_rounds", type=int, default=200)
    parser.add_argument("--max_workers", type=int, default=2)
    args = parser.parse_args()
    main(args.n_runs, args.n_rounds, args.max_workers)
