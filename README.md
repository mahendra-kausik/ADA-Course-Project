# Accelerating Optimal Decision-Making in Causal Systems using Minimal Graph-Based Search Spaces

This repository contains the code used to evaluate methods for reducing the search space of candidate interventions in causal Bayesian networks. The goal is to accelerate decision-making (intervention selection) by identifying a minimal set of nodes to test (mGISS) and then comparing contextual bandit algorithms (UCB and Thompson sampling) operating on the reduced search spaces.

## Table of Contents
- [Installation](#installation)
- [Repository Structure](#repository-structure)
- [Key Features](#key-features)
- [Results](#results)

## Installation
To set up the environment, run:
```sh
pip install -r requirements.txt
```

## Repository Structure
```
├── experiments
│   ├── Images                                                          # Generated plot images (do not commit large generated images)
│   │   ├── conducb_results_asia_5runs_500rounds_17_21_10_51.png        # UCB results figure for 'asia'
│   │   ├── conducb_results_sachs_5runs_500rounds_17_21_10_51.png       # UCB results figure for 'sachs'
│   │   ├── condts_results_asia_5runs_500rounds_17_21_47_16.png         # Thompson results figure for 'asia'
│   │   ├── condts_results_sachs_5runs_500rounds_17_21_47_16.png        # Thompson results figure for 'sachs'
│   │   ├── mGISS_fractions_histograms.png                              # Histogram summarizing mGISS fractions for Random Graphs
│   │   ├── mGISS_realworld_fractions.png                               # Histogram summarizing mGISS fractions for Real-World Graphs
│   │   ├── comparison_ucb_vs_thompson_asia_5runs_500rounds.png         # Combined comparison figure
│   │   ├── comparison_ucb_vs_thompson_sachs_5runs_500rounds.png        # Combined comparison figure
│   │   ├── comparison_ucb_vs_thompson_alarm_5runs_500rounds.png        # Combined comparison figure
│   ├── mgiss_for_random_graphs.py                                      # Evaluate C4 on random graphs
│   ├── mgiss_for_real_world_graphs.py                                  # Evaluate C4 on bnlearn real-world models
│   ├── run_cond_int_ucb_on_bnlearn_datasets.py                         # Run Conditional Intervention UCB on bnlearn datasets
│   ├── run_cond_int_thompson_on_bnlearn_datasets.py                    # Run Conditional Intervention Thompson on bnlearn datasets
│   ├── compare_ucb_vs_thompson.py                                      # Compare both algorithms and produce summary plots
├── Pipfile                                                             # Pipenv manifest (optional)
├── Pipfile.lock                                                        # Locked pipenv dependencies
├── requirements_dev.txt                                                # Dev/test dependencies
└── requirements.txt                                                    # Runtime dependencies
```

## Key Features
- **Minimal Search Space Computation**: Implements the C4 algorithm to compute the minimal set of nodes (mGISS) worth testing for conditional interventions.
- **Evaluation on Real-World and Synthetic Graphs**: Scripts to assess the reduction in search space and algorithm performance across bnlearn datasets and synthetic graphs.
- **Conditional Causal Bandits**: Integrates mGISS with contextual bandit strategies (UCB and Thompson sampling) and reports cumulative regret and selection metrics.

## Results
The results include:
- Reduction in search space on real-world and synthetic graphs.
- Performance of conditional causal bandit algorithms using the reduced search space (cumulative regret comparisons and selection probabilities).

