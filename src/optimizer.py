"""
optimizer.py

This module calls the optimization methods.
Returns the optimal value.
"""

from typing import Dict, List, Tuple

import numpy as np

from cosbo import CoSBO
from safeoptmc import SafeOptMC
from utils import linearly_spaced_combinations


class Optimizer:
    """
    Handles optimization method selection and execution.

    Parameters
    ----------
    method: Name of the optimization method to use
    config: Configuration object with system parameters
    eng: Filename of simulator data
    simulator: Simulator object for evaluating objective functions
    """
    def __init__(self, method, config, eng, simulator):
        self.method = method
        self.config = config
        self.eng = eng
        self.simulator = simulator
        self.safeopt_mc = SafeOptMC(
            simulator, linearly_spaced_combinations(self.config.X, 1000),
            self.config.get_fmin())

    def optimize_safeoptmc(self, scenario_config: Tuple[Dict, float, int, int],
                           initial_x: np.ndarray, seed: int = None
                           ) -> Tuple[List, List]:
        """
        Run optimization using the SafeOpt-MC algorithm.

        Parameters
        ----------
        scenario_config: Configuration of the scenario
        seed: Random seed for random exploration method

        Returns
        -------
        optims, estimation_values: Optimization results and estimated values
        """
        scenario_name = (f"{scenario_config[2]}-{scenario_config[3]}"
                         f"-s{scenario_config[4]}")
        if seed:
            plot_file_rndexp = self.config.get_plot_file_rndexp(
                self.method, scenario_name, seed)
            return self.safeopt_mc.optim(
                self.eng,
                self.config.END_BUDGET,
                initial_x,
                self.config.ACTION_TYPE,
                plot_file_rndexp,
                seed
            )
        else:
            return self.safeopt_mc.optim(
                self.eng,
                self.config.END_BUDGET,
                initial_x,
                self.config.ACTION_TYPE,
                self.config.get_plot_file(self.method, scenario_name)
            )

    def optimize_cosbo(self, scenario_config: Tuple[Dict, float, int, int],
                       current_file: str, corr_files: List[str],
                       opt_files: List[str], initial_x: np.ndarray
                       ) -> Tuple[List[float], List[float]]:
        """
        Run optimization using the CoSBO algorithm.

        Parameters
        ----------
        scenario_config: Configuration of the scenario
        current_file: File containing current agent's data
        corr_files: Files containing correlation data
        opt_files: Files containing optimization data

        Returns
        -------
        optims, estimation_values: Optimization results and estimated values
        """
        scenario_name = (f"{scenario_config[2]}-{scenario_config[3]}"
                         f"-s{scenario_config[4]}")
        cosbo = CoSBO(self.simulator)
        return cosbo.optim(self.eng, self.config.END_BUDGET,
                           initial_x, current_file, corr_files,
                           opt_files, self.config.ACTION_TYPE, self.method,
                           scenario_name)
