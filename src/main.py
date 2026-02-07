#!/usr/bin/env python3

"""
main.py

This module evaluates optimization methods and generates data on optimal
values for each step in the process. It compares the methods 'safeoptmc' and
'cosbo' across different scenarios and budgets, providing the optimization
values for each configuration.

The random exploration strategy is implemented by indicating the method
'safeoptmc' and a random seed with the argument '--seed'. This strategy will
not be performed unless a 'seed' is indicated.
"""

import argparse
from typing import List

from config import Config
from localsimulator import LocalSimulator
from optimizer import Optimizer
from utils import (get_csv_files, get_initial_point, get_scenarios,
                   save_results, setup_logger)

logger = setup_logger(__name__)


def parse_arguments() -> argparse.Namespace:
    text = "Run optimization methods for specific scenario and traffic volume"
    parser = argparse.ArgumentParser(description=text)
    parser.add_argument("method", choices=["safeoptmc", "cosbo"],
                        help="Optimization method to use")
    parser.add_argument("--scenario", type=int, required=True,
                        choices=range(1, 6), help="Scenario number (1-5)")
    parser.add_argument("--traffic", type=int, required=True,
                        choices=range(1, 4), help="Traffic volume level (1-3)")
    parser.add_argument("--start", type=int, required=False,
                        choices=range(1, 12), help="Starting point (1-11)")
    parser.add_argument("--seed", type=int, required=False,
                        choices=range(0, 10), help="Seed number (0-9)")
    return parser.parse_args()


def run_optimization(config: Config, method: str, scenario: List[List[float]],
                     map_num: int, level: int, initial_x_id: int,
                     seed: int = None) -> List[List[float]]:
    """
    Run the specified optimization method on the given scenario.

    Parameters
    ----------
    config: Configuration class object with system parameters
    method: Optimization method name (safeoptmc or cosbo)
    scenario: List of scenario parameters
    map_num: Map number identifier
    level: Traffic level identifier
    seed: Random seed for random exploration method

    Returns
    -------
    optims, estim_vals: Optimization results and estimation values
    """
    simulator = LocalSimulator()
    volume = config.TRAFFIC_VOLUMES[level-1]
    scenario_config = (scenario, volume, map_num, level, initial_x_id)
    eng = simulator.set_scenario(scenario_config)

    optimizer = Optimizer(method, config, eng, simulator)

    initial_x = get_initial_point(initial_x_id-1)

    optims = []
    logger.info(f"Starting optimization for map {map_num}-{level}")
    if method == "safeoptmc":
        if seed is not None:
            logger.info(f"Seed value is {seed}")
            optims, estim_vals = optimizer.optimize_safeoptmc(scenario_config,
                                                              initial_x, seed)
        else:
            optims, estim_vals = optimizer.optimize_safeoptmc(scenario_config,
                                                              initial_x)
    elif method == "cosbo":
        # Define set of collaborators based on starting point
        starting_point = "11"
        corr_files, current_file = get_csv_files(
            config.CORR_DIR, f"{config.ACTION_CORR}*",
            f"{config.ACTION_CORR}{map_num}-{level}-s{starting_point}.csv")
        opt_files, _ = get_csv_files(
            config.OPT_DIR, f"{config.ACTION_SHORT}*",
            f"{config.ACTION_SHORT}{map_num}-{level}-s{starting_point}.csv",
            exclude_current=True)
        optims, estim_vals = optimizer.optimize_cosbo(
            scenario_config, current_file, corr_files, opt_files, initial_x)

    return optims, estim_vals


def main():
    args = parse_arguments()
    config = Config()

    try:
        scenario = get_scenarios(config.SCENARIO_FILE, args.scenario)

        optims, estimation_values = run_optimization(
            config, args.method, scenario, args.scenario, args.traffic,
            args.start, args.seed)
        optims_file = config.get_output_file(
            config.ACTION_SHORT, args.method, args.scenario, args.traffic,
            args.start, args.seed, optims=True)
        estims_file = config.get_output_file(
            config.ACTION_SHORT, args.method, args.scenario, args.traffic,
            args.start, args.seed)

        save_results(optims, optims_file)
        save_results(estimation_values, estims_file)

    except Exception as e:
        logger.exception(f"An error occurred: {e}")
        return 1
    return 0


if __name__ == "__main__":
    exit(main())
