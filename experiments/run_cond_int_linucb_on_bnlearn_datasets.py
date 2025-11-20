import concurrent.futures
import logging
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import NDArray
from pgmpy.global_vars import logger
from pgmpy.utils import get_example_model

from _c4_algo import C4_on_target
from _cond_int_cbn_mab import CondIntCBN_MAB
from _cond_int_linucb import CondIntLinUCB
from _utils import get_node_with_most_ancestors, most_common_list_element

logger.setLevel(logging.ERROR)  # No warnings from pgmpy, only errors

MAX_WORKERS = 2

DATASETS_TARGETS_DCT = {
    # "asia": "dysp",
    "sachs": "Akt",
}

N_RUNS = 5
N_ROUNDS = 500


def generate_reward_converter(bn, target):
    target_states: list = bn.states[target]
    n = len(target_states)
    if n < 2:
        raise ValueError("Target should have at least 2 possible states.")
    state_value_dict = {state: i / (n - 1) for i, state in enumerate(target_states)}
    return RewardConverter(state_value_dict)


class RewardConverter:
    def __init__(self, state_value_dict: Callable):
        self.state_value_dict = state_value_dict

    def __call__(self, state: Any):
        return self.state_value_dict[state]


reward_converters = {}
for name, target in DATASETS_TARGETS_DCT.items():
    bn = get_example_model(name)
    reward_converters[name] = generate_reward_converter(bn, target)

del bn


def single_run(run_number, N_RUNS, dataset, target, N_ROUNDS, cond_lin_instance, node_selection_method: str):
    assert node_selection_method in ("bf", "mgiss")
    print(f"\n\n==Run {run_number}/{N_RUNS} for dataset {dataset} and target {target} [{node_selection_method}]==")
    results = {}
    history = cond_lin_instance.run(N_ROUNDS)
    print("Total Reward:", sum(history["observed_rewards"]))
    print("Cumulative Regret:", history["cumulative_regrets"][-1])
    results[node_selection_method] = history
    return results


if __name__ == "__main__":
    for name, target in DATASETS_TARGETS_DCT.items():
        print(f"\n\n=== Dataset: {name}; Target: {target}===")
        bn = get_example_model(name)

        # === Brute-force ===
        print("\nCreating cond int mab using brute force")
        mab_bf = CondIntCBN_MAB(bn, target=target, verbose_search_space=True)

        print("\nCreating cond int LinUCB instance using brute force")
        cond_lin_bf = CondIntLinUCB(mab_bf, reward_to_float_converter=reward_converters[name])
        n_nodes_bf = len(mab_bf.candidate_nodes)

        histories_bf = []

        print(f"Starting parallel execution for brute-force method on {MAX_WORKERS} workers.")
        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = []
            for run in range(N_RUNS):
                future = executor.submit(
                    single_run,
                    run,
                    N_RUNS,
                    name,
                    target,
                    N_ROUNDS,
                    cond_lin_bf,
                    "bf",
                )
                futures.append(future)
                print(f"Run {run} has been submitted to the executor.")

            for future in concurrent.futures.as_completed(futures):
                history = future.result()
                histories_bf.append(history["bf"])
        print("Parallelized execution completed for brute-force method.")

        del mab_bf
        del cond_lin_bf

        # === mGISS ===
        print("\nCreating cond int mab using mGISS")
        mab_mgiss = CondIntCBN_MAB(bn, target=target, search_space_reduction_func=C4_on_target, verbose_search_space=True)
        print("\nCreating cond int LinUCB instance using mGISS")
        cond_lin_mgiss = CondIntLinUCB(mab_mgiss, reward_to_float_converter=reward_converters[name])
        n_nodes_mgiss = len(mab_mgiss.candidate_nodes)

        mGISS_fraction = round(n_nodes_mgiss / n_nodes_bf, 2)

        histories_mgiss = []

        print(f"Starting parallel execution for mgiss method on {MAX_WORKERS} workers.")
        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = []
            for run in range(N_RUNS):
                future = executor.submit(
                    single_run,
                    run,
                    N_RUNS,
                    name,
                    target,
                    N_ROUNDS,
                    cond_lin_mgiss,
                    "mgiss",
                )
                futures.append(future)
                print(f"Run {run} has been submitted to the executor.")

            for future in concurrent.futures.as_completed(futures):
                history = future.result()
                histories_mgiss.append(history["mgiss"])
        print("Parallelized execution completed for mgiss method.")

        del mab_mgiss
        del cond_lin_mgiss

        # Get average cumulative regret curves
        cum_regrets_array_bf = np.array([history["cumulative_regrets"] for history in histories_bf])
        averaged_cum_regrets_bf = np.mean(cum_regrets_array_bf, axis=0)

        cum_regrets_array_mgiss = np.array([history["cumulative_regrets"] for history in histories_mgiss])
        averaged_cum_regrets_mgiss = np.mean(cum_regrets_array_mgiss, axis=0)

        bf_sel_nodes: NDArray = np.array([history["selected_nodes"] for history in histories_bf])
        bf_best_node = most_common_list_element([history["best_node_and_policy"][0] for history in histories_bf])
        bf_mask = bf_sel_nodes == bf_best_node
        bf_probs_best_arm = bf_mask.mean(axis=0)

        mgiss_sel_nodes: NDArray = np.array([history["selected_nodes"] for history in histories_mgiss])
        mgiss_best_node = most_common_list_element([history["best_node_and_policy"][0] for history in histories_mgiss])
        mgiss_mask = mgiss_sel_nodes == mgiss_best_node
        mgiss_probs_best_arm = mgiss_mask.mean(axis=0)

        import pickle
        from datetime import datetime
        import os
        import matplotlib.pyplot as plt

        timestamp = datetime.now().strftime("%d_%H_%M_%S")

        # Ensure output dirs
        os.makedirs("./Results", exist_ok=True)
        os.makedirs("./Images", exist_ok=True)

        with open(f"./Results/condlinucb_histories_{name}_{N_RUNS}runs_{N_ROUNDS}rounds_{timestamp}.pkl", "wb") as handle:
            pickle.dump({"bf": histories_bf, "mgiss": histories_mgiss}, handle)

        with open(f"./Results/condlinucb_metrics_{name}_{N_RUNS}runs_{N_ROUNDS}rounds_{timestamp}.pkl", "wb") as handle:
            pickle.dump({
                "avg_cumulative_regrets_bf": averaged_cum_regrets_bf,
                "avg_cumulative_regrets_mgiss": averaged_cum_regrets_mgiss,
                "probs_best_arm_bf": bf_probs_best_arm,
                "probs_best_arm_mgiss": mgiss_probs_best_arm,
            }, handle)

        # Plot
        plt.rcParams.update({
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "lines.linewidth": 1.5,
        })

        fig, axs = plt.subplots(2, 1, figsize=(4, 6))
        fig.suptitle(f"{name} dataset ({len(bn.nodes)} nodes) with target '{target}' - LinUCB")

        axs[0].plot(averaged_cum_regrets_bf, label=f"Brute-force ({n_nodes_bf} nodes)", color="purple")
        axs[0].plot(averaged_cum_regrets_mgiss, label=f"mGISS (fraction: {mGISS_fraction})", color="magenta")
        axs[0].legend(frameon=False, loc="lower right")
        axs[0].set_ylabel("Cumulative Regret")
        axs[0].tick_params(axis="x", labelbottom=False)
        axs[0].spines["top"].set_visible(False)
        axs[0].spines["right"].set_visible(False)

        axs[1].plot(bf_probs_best_arm, label=f"Brute-force ({n_nodes_bf} nodes)", color="purple")
        axs[1].plot(mgiss_probs_best_arm, label=f"mGISS (fraction: {mGISS_fraction})", color="magenta")
        axs[1].set_xlabel("Rounds")
        axs[1].set_ylabel("Probability of Best Arm")
        axs[1].spines["top"].set_visible(False)
        axs[1].spines["right"].set_visible(False)

        plt.tight_layout()
        fig.subplots_adjust(wspace=0.3)

        with open(f"./Images/condlinucb_results_{name}_{N_RUNS}runs_{N_ROUNDS}rounds_{timestamp}.pkl", "wb") as handle:
            pickle.dump(fig, handle)
        plt.savefig(f"./Images/condlinucb_results_{name}_{N_RUNS}runs_{N_ROUNDS}rounds_{timestamp}.png")

        try:
            plt.show()
        except RuntimeError as e:
            print(e)
