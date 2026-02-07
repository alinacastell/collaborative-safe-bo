"""
localsimulator.py

This module handles the simulation of specific scenarios and provides
functions to compute various performance metrics.
"""

import os
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from config import Config
from utils import setup_logger

logger = setup_logger(__name__)


class LocalSimulator:
    """
    Calls local simulator files and computes performance metrics.
    """
    def __init__(self):
        logger.info("Initializing LocalSimulator")
        self.config = Config()
        with open(self.config.SCALING_FILE, 'r') as f:
            self.scale_values = json.load(f)

    def set_scenario(self, scenario: Tuple[Dict, float, int, int, int]) -> str:
        """
        Choose scenario from the local simulator files.

        Parameters
        ----------
        scenario: Contains the position of the base stations, traffic volume,
                  map number, and level.

        Returns
        -------
        A filename string pointing to a scenario 'csv' file.
        """
        _, _, map_id, volume_id, _ = scenario
        filename = (
            f"../simulator_data/{self.config.ACTION_TYPE}"
            f"_{self.config.SAFE_MEAS}_map{map_id}_level{volume_id}.csv"
        )

        logger.info(f"The local simulator filename is: {filename}")
        return filename

    def generate_objective_function(
            self, eng, action_type: str
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate objective function for plotting purposes.

        Parameters
        ----------
        eng: Filename of simulator data
        action_type: Type of action (tilt or beamwidth)

        Returns
        -------
        x_axis, performance_results, safety_results: Function values
        """
        # Select and calculate the appropriate performance and safety functions
        if action_type not in ["tilt", "beamwidth"]:
            raise ValueError("Invalid action type. Use 'tilt' or 'beamwidth'.")

        logger.info("Getting CSV file to plot objective function...")
        logger.info(f"Eng is {eng}")

        directory = Path(self.config.SIMULATOR_DIR)
        if not directory.is_dir():
            raise ValueError(f"Directory does not exist: {directory}")

        eng_path = Path(eng)
        if not eng_path.is_absolute():
            filepath = directory / eng_path
        else:
            filepath = eng_path

        logger.info(f"Extracting data from simulator file: {filepath}")
        try:
            df = pd.read_csv(filepath, header=0)
        except pd.errors.EmptyDataError:
            logger.error(f"Simulator data file is empty: {filepath}")

        parameter_set, performance_fun, safety_fun = (
            df.iloc[:, i].to_numpy() for i in range(3)
            )
        return parameter_set, performance_fun, safety_fun

    def objective(self, eng: str, action: np.ndarray, action_type: str
                  ) -> np.ndarray:
        """
        Evaluate the objective and safety functions based on the given action,
        scenario configuration and filename of simulator data.

        Parameters
        ----------
        eng: Filename of simulator data
        action: Action value to evaluate (np.array of shape = (2,),
         where action[0]: float)
        action_type: Type of action (tilt or beamwidth)

        Returns
        -------
        results: Array containing performance and safety function values
        """
        logger.info("Querying local simulator...")

        # Select and calculate the appropriate performance and safety functions
        if action_type not in ["tilt", "beamwidth"]:
            raise ValueError("Invalid action type. Use 'tilt' or 'beamwidth'.")

        directory = Path(self.config.SIMULATOR_DIR)
        if not directory.is_dir():
            raise ValueError(f"Directory does not exist: {directory}")

        eng_path = Path(eng)
        if not eng_path.is_absolute():
            filepath = directory / eng_path
        else:
            filepath = eng_path

        logger.info(f"Extracting data from simulator file: {filepath}")
        try:
            df = pd.read_csv(filepath, header=0)
        except pd.errors.EmptyDataError:
            logger.error(f"Simulator data file is empty: {filepath}")
        if df.shape[0] < 300 or df.shape[1] < 3:
            logger.error(f"Unexpected CSV format in file: {filepath}")
            raise ValueError(f"Unexpected CSV format")

        # Retrieve y value from dataframe corresponding to x value from action
        logger.info(f"Shape of x action is: {action.shape}")
        x_value = action[0]

        y_perf_value = np.interp(
            x_value, df.iloc[:, 0].values, df.iloc[:, 1].values)
        y_safe_value = np.interp(
            x_value, df.iloc[:, 0].values, df.iloc[:, 2].values)

        if isinstance(y_perf_value, np.ndarray):
            y_perf_value = y_perf_value[0]
            y_safe_value = y_safe_value[0]

        return np.array([[y_perf_value, y_safe_value]])
