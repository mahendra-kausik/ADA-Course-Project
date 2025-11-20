"""
Compare MAB algorithms on bnlearn datasets.
Tests both algorithms with brute-force and mGISS search spaces.
"""

import concurrent.futures
import logging
from typing import Any, Callable

import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray
from pgmpy.global_vars import logger
from pgmpy.utils import get_example_model

from _c4_algo import C4_on_target
from _cond_int_cbn_mab import CondIntCBN_MAB
from _cond_int_thompson import CondIntThompson
from _cond_int_ucb import CondIntUCB
from _cond_int_exp3 import CondIntEXP3
from _cond_int_linucb import CondIntLinUCB
from _utils import most_common_list_element

logger.setLevel(logging.ERROR)

MAX_WORKERS = 2

# Dataset and targets
DATASETS_TARGETS_DCT = {
    # "asia": "dysp",
    "sachs": "Akt",
    # "alarm": "PVSAT",            # PVSat - pulmonary venous oxygen saturation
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


def single_run(
    run_number,
    N_RUNS,
    dataset,
    target,
    N_ROUNDS,
    algorithm_instance,
    method_name: str,
):
    print(f"\n==Run {run_number}/{N_RUNS} for {dataset} [{method_name}]==")
    history = algorithm_instance.run(N_ROUNDS)
    print(f"Total Reward: {sum(history['observed_rewards'])}")
    print(f"Cumulative Regret: {history['cumulative_regrets'][-1]}")
    return history


if __name__ == "__main__":
    for name, target in DATASETS_TARGETS_DCT.items():
        print(f"\n\n{'='*60}")
        print(f"Dataset: {name}; Target: {target}")
        print('='*60)
        
        bn = get_example_model(name)

        # === UCB Brute-Force ===
        print("\n--- UCB Brute-Force ---")
        mab_ucb_bf = CondIntCBN_MAB(bn, target=target, verbose_search_space=True)
        cond_ucb_bf = CondIntUCB(mab_ucb_bf, reward_to_float_converter=reward_converters[name])
        n_nodes_bf = len(mab_ucb_bf.candidate_nodes)

        histories_ucb_bf = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(single_run, run, N_RUNS, name, target, N_ROUNDS, cond_ucb_bf, "UCB-BF")
                for run in range(N_RUNS)
            ]
            for future in concurrent.futures.as_completed(futures):
                histories_ucb_bf.append(future.result())

        del mab_ucb_bf, cond_ucb_bf

        # === UCB mGISS ===
        print("\n--- UCB mGISS ---")
        mab_ucb_mgiss = CondIntCBN_MAB(
            bn, target=target, search_space_reduction_func=C4_on_target, verbose_search_space=True
        )
        cond_ucb_mgiss = CondIntUCB(mab_ucb_mgiss, reward_to_float_converter=reward_converters[name])
        n_nodes_mgiss = len(mab_ucb_mgiss.candidate_nodes)

        histories_ucb_mgiss = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(single_run, run, N_RUNS, name, target, N_ROUNDS, cond_ucb_mgiss, "UCB-mGISS")
                for run in range(N_RUNS)
            ]
            for future in concurrent.futures.as_completed(futures):
                histories_ucb_mgiss.append(future.result())

        del mab_ucb_mgiss, cond_ucb_mgiss

        # === Thompson Sampling Brute-Force ===
        print("\n--- Thompson Sampling Brute-Force ---")
        mab_ts_bf = CondIntCBN_MAB(bn, target=target, verbose_search_space=True)
        cond_ts_bf = CondIntThompson(mab_ts_bf, reward_to_float_converter=reward_converters[name])

        histories_ts_bf = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(single_run, run, N_RUNS, name, target, N_ROUNDS, cond_ts_bf, "TS-BF")
                for run in range(N_RUNS)
            ]
            for future in concurrent.futures.as_completed(futures):
                histories_ts_bf.append(future.result())

        del mab_ts_bf, cond_ts_bf

        # === Thompson Sampling mGISS ===
        print("\n--- Thompson Sampling mGISS ---")
        mab_ts_mgiss = CondIntCBN_MAB(
            bn, target=target, search_space_reduction_func=C4_on_target, verbose_search_space=True
        )
        cond_ts_mgiss = CondIntThompson(mab_ts_mgiss, reward_to_float_converter=reward_converters[name])

        histories_ts_mgiss = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(single_run, run, N_RUNS, name, target, N_ROUNDS, cond_ts_mgiss, "TS-mGISS")
                for run in range(N_RUNS)
            ]
            for future in concurrent.futures.as_completed(futures):
                histories_ts_mgiss.append(future.result())

        del mab_ts_mgiss, cond_ts_mgiss

        # === EXP3 Brute-Force ===
        print("\n--- EXP3 Brute-Force ---")
        mab_exp3_bf = CondIntCBN_MAB(bn, target=target, verbose_search_space=True)
        cond_exp3_bf = CondIntEXP3(mab_exp3_bf, reward_to_float_converter=reward_converters[name])

        histories_exp3_bf = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(single_run, run, N_RUNS, name, target, N_ROUNDS, cond_exp3_bf, "EXP3-BF")
                for run in range(N_RUNS)
            ]
            for future in concurrent.futures.as_completed(futures):
                histories_exp3_bf.append(future.result())

        del mab_exp3_bf, cond_exp3_bf

        # === EXP3 mGISS ===
        print("\n--- EXP3 mGISS ---")
        mab_exp3_mgiss = CondIntCBN_MAB(
            bn, target=target, search_space_reduction_func=C4_on_target, verbose_search_space=True
        )
        cond_exp3_mgiss = CondIntEXP3(mab_exp3_mgiss, reward_to_float_converter=reward_converters[name])

        histories_exp3_mgiss = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(single_run, run, N_RUNS, name, target, N_ROUNDS, cond_exp3_mgiss, "EXP3-mGISS")
                for run in range(N_RUNS)
            ]
            for future in concurrent.futures.as_completed(futures):
                histories_exp3_mgiss.append(future.result())

        del mab_exp3_mgiss, cond_exp3_mgiss

        # === LinUCB Brute-Force ===
        print("\n--- LinUCB Brute-Force ---")
        mab_lin_bf = CondIntCBN_MAB(bn, target=target, verbose_search_space=True)
        cond_lin_bf = CondIntLinUCB(mab_lin_bf, reward_to_float_converter=reward_converters[name])

        histories_lin_bf = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(single_run, run, N_RUNS, name, target, N_ROUNDS, cond_lin_bf, "LinUCB-BF")
                for run in range(N_RUNS)
            ]
            for future in concurrent.futures.as_completed(futures):
                histories_lin_bf.append(future.result())

        del mab_lin_bf, cond_lin_bf

        # === LinUCB mGISS ===
        print("\n--- LinUCB mGISS ---")
        mab_lin_mgiss = CondIntCBN_MAB(
            bn, target=target, search_space_reduction_func=C4_on_target, verbose_search_space=True
        )
        cond_lin_mgiss = CondIntLinUCB(mab_lin_mgiss, reward_to_float_converter=reward_converters[name])

        histories_lin_mgiss = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(single_run, run, N_RUNS, name, target, N_ROUNDS, cond_lin_mgiss, "LinUCB-mGISS")
                for run in range(N_RUNS)
            ]
            for future in concurrent.futures.as_completed(futures):
                histories_lin_mgiss.append(future.result())

        del mab_lin_mgiss, cond_lin_mgiss

        # === Compute Averages ===
        avg_regrets_ucb_bf = np.mean([h["cumulative_regrets"] for h in histories_ucb_bf], axis=0)
        avg_regrets_ucb_mgiss = np.mean([h["cumulative_regrets"] for h in histories_ucb_mgiss], axis=0)
        avg_regrets_ts_bf = np.mean([h["cumulative_regrets"] for h in histories_ts_bf], axis=0)
        avg_regrets_ts_mgiss = np.mean([h["cumulative_regrets"] for h in histories_ts_mgiss], axis=0)
        avg_regrets_exp3_bf = np.mean([h["cumulative_regrets"] for h in histories_exp3_bf], axis=0)
        avg_regrets_exp3_mgiss = np.mean([h["cumulative_regrets"] for h in histories_exp3_mgiss], axis=0)
        avg_regrets_lin_bf = np.mean([h["cumulative_regrets"] for h in histories_lin_bf], axis=0)
        avg_regrets_lin_mgiss = np.mean([h["cumulative_regrets"] for h in histories_lin_mgiss], axis=0)

        mGISS_fraction = round(n_nodes_mgiss / n_nodes_bf, 2)

        # === Plotting ===
        plt.figure(figsize=(10, 6))
        plt.plot(avg_regrets_ucb_bf, label=f"UCB Brute-force ({n_nodes_bf} nodes)", color="red", linestyle="-")
        plt.plot(avg_regrets_ucb_mgiss, label=f"UCB mGISS (fraction: {mGISS_fraction})", color="darkred", linestyle="--")
        plt.plot(avg_regrets_ts_bf, label=f"Thompson BF ({n_nodes_bf} nodes)", color="blue", linestyle="-")
        plt.plot(avg_regrets_ts_mgiss, label=f"Thompson mGISS (fraction: {mGISS_fraction})", color="darkblue", linestyle="--")
        plt.plot(avg_regrets_exp3_bf, label=f"EXP3 BF ({n_nodes_bf} nodes)", color="green", linestyle="-")
        plt.plot(avg_regrets_exp3_mgiss, label=f"EXP3 mGISS (fraction: {mGISS_fraction})", color="darkgreen", linestyle="--")
        plt.plot(avg_regrets_lin_bf, label=f"LinUCB BF ({n_nodes_bf} nodes)", color="purple", linestyle="-")
        plt.plot(avg_regrets_lin_mgiss, label=f"LinUCB mGISS (fraction: {mGISS_fraction})", color="magenta", linestyle="--")
        
        plt.title(f"Cumulative Regret: {name} dataset ({len(bn.nodes)} nodes), target='{target}'")
        plt.xlabel("Rounds")
        plt.ylabel("Cumulative Regret")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        # Save
        plt.savefig(f"Images/compare_{name}_{N_RUNS}runs_{N_ROUNDS}rounds.png", dpi=300)
        print(f"\nPlot saved to Images/compare_{name}_{N_RUNS}runs_{N_ROUNDS}rounds.png")
        
        try:
            plt.show()
        except RuntimeError as e:
            print(e)

        print(f"\n{'='*60}")
        print(f"SUMMARY for {name}:")
        print(f"  UCB BF final regret: {avg_regrets_ucb_bf[-1]:.2f}")
        print(f"  UCB mGISS final regret: {avg_regrets_ucb_mgiss[-1]:.2f}")
        print(f"  Thompson BF final regret: {avg_regrets_ts_bf[-1]:.2f}")
        print(f"  Thompson mGISS final regret: {avg_regrets_ts_mgiss[-1]:.2f}")
        print(f"  EXP3 BF final regret: {avg_regrets_exp3_bf[-1]:.2f}")
        print(f"  EXP3 mGISS final regret: {avg_regrets_exp3_mgiss[-1]:.2f}")
        print(f"  LinUCB BF final regret: {avg_regrets_lin_bf[-1]:.2f}")
        print(f"  LinUCB mGISS final regret: {avg_regrets_lin_mgiss[-1]:.2f}")
        print(f"  mGISS fraction: {mGISS_fraction}")
        print('='*60)
