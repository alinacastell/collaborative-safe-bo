"""
utils.py

This module provides utility functions for the evaluator and optimization
methods modules.
"""

import glob
import json
import logging
import os
from typing import List, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import Config


def setup_logger(name):
    logging.basicConfig(level=logging.INFO)
    return logging.getLogger(name)


logger = setup_logger(__name__)


def get_scenarios(filename: str, scenario_num: int) -> List[List[float]]:
    try:
        with open(filename) as file:
            data = json.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(f"Scenario file '{filename}' not found.")

    if scenario_num is not None:
        mapname = f"map{scenario_num}"
        if mapname not in data:
            raise ValueError(f"Scenario {scenario_num} not found in the\
                             configuration file.")
        return data[mapname]
    else:
        return ValueError("Scenario number must be specified to retrieve a\
                          single scenario.")


def get_initial_point(start_idx: int) -> np.ndarray:
    start_float = Config.RND_INITIAL_X[start_idx]
    return np.array([[start_float]])


def get_csv_files(directory: str, prefix: str, current: str,
                  exclude_current=False) -> Tuple[List[str], str]:
    """
    Retrieve CSV files matching a specific pattern.

    Parameters
    ----------
    directory: The directory to search in.
    prefix: The prefix of the CSV files to match.
    current: The current file to exclude if exclude_current is True.
    exclude_current: Whether to exclude the current file from the results.

    Returns:
    list: A sorted list of matching CSV file paths.
    """
    logger.info("Getting CSV files...")

    if not os.path.isdir(directory):
        raise ValueError(f"Directory does not exist: {directory}")

    pattern = os.path.join(directory, f"{prefix}*.csv")
    current_path = os.path.join(directory, current)

    matching_files = set(glob.glob(pattern))
    logger.info(f"current path is {current_path}")

    if current_path in matching_files:
        matching_files.remove(current_path)
        current_file = current_path if not exclude_current else None
        logger.info(f"current file is {current_file}")
    else:
        current_file = None

    return sorted(matching_files), current_file


def get_collaborator_values(collaborator: str, collaborator_idxs: List[int]
                            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract specific values from a collaborator CSV file based on given
    indices.

    Parameters
    ----------
    collaborator (str): Path to the collaborator CSV file.
    collaborator_idxs (List[int]): List of indices to extract.

    Returns:
    Tuple[np.ndarray, np.ndarray, np.ndarray]: A tuple containing:
        - x values
        - y performance values
        - y safety values
    """
    logger.info(f"Extracting values from collaborator file: {collaborator}")
    try:
        df = pd.read_csv(collaborator, header=None)
    except FileNotFoundError:
        logger.error(f"Collaborator file not found: {collaborator}")
        raise
    except pd.errors.EmptyDataError:
        logger.error(f"Collaborator file is empty: {collaborator}")
        raise ValueError("Collaborator file is empty")
    if df.shape[0] < 3 or df.shape[1] < 3:
        logger.error(f"Unexpected CSV format in file: {collaborator}")
        raise ValueError("CSV file does not have the expected format")

    x_vals = df.iloc[1, 1::2].to_numpy()
    y_vals = df.iloc[2, 1:].to_numpy()

    y_perf = y_vals[::2]
    y_safe = y_vals[1::2]

    collaborator_idxs = np.array(collaborator_idxs)

    return (x_vals[collaborator_idxs],
            y_perf[collaborator_idxs],
            y_safe[collaborator_idxs])


def get_performance_data(filenames: Union[str, List[str]]
                         ) -> List[Tuple[int, np.ndarray]]:
    """
    Retrieve performance data from CSV files.

    Parameters
    ----------
        filenames (List[str]): List of CSV file paths to process.

    Returns:
        List[Tuple[int, np.ndarray]]: A list of tuples, each containing:
            - int: The index of the file in the input list.
            - np.ndarray: The performance values extracted from the file.

    Raises:
        FileNotFoundError: If any of the input files do not exist.
        ValueError: If any CSV file is not in the expected format.
    """
    logger.info(f"Retrieving performance data from {len(filenames)} files")
    # Convert single filename to a list for consistent processing
    if isinstance(filenames, str):
        filenames = [filenames]
    perf_functions = []
    for i, filename in enumerate(filenames):
        try:
            df = pd.read_csv(filename, header=None)
        except FileNotFoundError:
            logger.error(f"File not found: {filename}")
            raise
        except pd.errors.EmptyDataError:
            logger.error(f"File is empty: {filename}")
            raise ValueError(f"File is empty: {filename}")
        if df.shape[0] < 3 or df.shape[1] < 2:
            logger.error(f"Unexpected CSV format in file: {filename}")
            raise ValueError(f"Unexpected CSV format in file: {filename}")

        y_perf = df.iloc[2, 1::2].to_numpy()
        perf_functions.append((i, y_perf))

    logger.info(f"Retrieved performance data from {len(filenames)} files")
    return perf_functions


def equalize_list_len(list1, list2):
    """Equalizes the lengths of two lists by shortening the longer one."""
    if len(list1) != len(list2):
        min_length = min(len(list1), len(list2))
        list1 = list1[:min_length]
        list2 = list2[:min_length]
        logger.info(f"Equalized length of lists to length {min_length}.")
    return list1, list2


def _plot_collaborator_data(ax, gpX, Y, zorder):
    ax.plot(gpX[1:11], Y[1:11], 'x', color='darkorange', markersize=8, mew=3,
            linestyle='None', zorder=zorder)


def _plot_current_data(ax, gpX, Y, n, zorder):
    ax.plot(gpX[n-1], Y[n-1], 'rx', markersize=8, mew=2,
            linestyle='None', zorder=zorder)


def _plot_gp_model(gp, ax, bound_min, bound_max):
    gp.plot(ax=ax, legend=False, fixed_inputs=[(1, gp.X[0, 1])],
            resolution=500, plot_limits=[bound_min, bound_max])


def _plot_objective_function(ax, objective_x, objective_fx, zorder):
    if objective_x is not None and objective_fx is not None:
        ax.plot(objective_x, objective_fx, 'lightslategrey',
                linewidth=2, alpha=0.7, zorder=zorder)


def _plot_safe_region(ax, safe_region, gpX):
    if safe_region is not None:
        bound_min, bound_max = Config.X[0][0], Config.X[0][1]
        full_range = np.linspace(bound_min, bound_max, len(safe_region))
        x_min, x_max = gpX.min(), gpX.max()

        mask = (full_range >= x_min) & (full_range <= x_max)
        x_range = full_range[mask]
        safe_region_subset = safe_region[mask]

        ax.fill_between(x_range, 0.0, 0.2, where=safe_region_subset,
                        color='limegreen', alpha=0.6,
                        label='Estimated safe region S')


def _set_labels_and_limits(ax, filename):
    # Define bounds inside function to modifiy limits if needed
    bound_min, bound_max = Config.X[0][0], Config.X[0][1] - Config.PLOT_LIM

    if "safe/" in filename:
        fmin = Config.get_fmin()[1]
        plt.axhline(y=fmin, color='dimgrey', linestyle='--')
        plt.ylabel("Proportion of users with good signal (RSRP > -130dB)")
    else:
        plt.ylabel("Scaled Average Throughput per user (Mbps)"
                   if "bw" not in filename else
                   "Scaled proportion of users with good signal and few"
                   " interference")

    plt.xlabel("Antennas Beamwidth (deg)" if "bw" in filename
               else "Antennas Tilt (deg)")
    ax.set_xlim(bound_min, bound_max)
    ax.set_ylim(0.0, 1.2)


def _modify_gp_plot(ax, gpX, Y):
    mean_line = ax.get_lines()[-1]
    mean_line.set_color("dodgerblue")
    mean_line.set_linewidth(3.5)
    mean_line.set_alpha(0.8)
    mean_line.set_zorder(3)

    conf_fill = ax.collections[-1]
    conf_fill.set_facecolor("dodgerblue")
    conf_fill.set_alpha(0.1)
    conf_fill.set_zorder(1)

    ax.scatter(gpX, Y, color="black", marker="x", s=70, linewidths=2, zorder=5)


def plot(gp, filename: str, objective_x: np.ndarray[np.float64] = None,
         objective_fx: np.ndarray[np.float64] = None,
         safe_region: np.ndarray[bool] = None):

    fig, ax = plt.subplots(figsize=(10, 6))
    bound_min, bound_max = Config.X[0][0], Config.X[0][1]
    gpX = gp.X[:, 0:1] if gp.X.shape[1] > 1 else gp.X
    n = len(gpX)

    _plot_objective_function(ax, objective_x, objective_fx, zorder=2)

    if gp.X.shape[1] > 1:
        _plot_gp_model(gp, ax, bound_min, bound_max)
    else:
        plot_lim = [bound_min, bound_max]
        gp.plot(ax=ax, plot_limits=plot_lim, legend=False, resolution=500)

    _modify_gp_plot(ax, gpX, gp.Y)

    if gp.X.shape[1] > 1:
        _plot_collaborator_data(ax, gpX, gp.Y, zorder=6)

    _plot_current_data(ax, gpX, gp.Y, n, zorder=5)
    _plot_safe_region(ax, safe_region, gpX)
    _set_labels_and_limits(ax, filename)

    # Finalize and save the plot
    plt.tight_layout()
    # plt.legend()
    plt.savefig(filename)
    logger.info(f"Figure saved in {filename}")
    plt.close(fig)


def plot_collab(gp, filename: str, objective_x: np.ndarray[np.float64] = None,
                objective_fx: np.ndarray[np.float64] = None,
                safe_region: np.ndarray[bool] = None):
    fig, ax = plt.subplots(figsize=(10, 6))

    gpX = gp.X[:, 0:1] if gp.X.shape[1] > 1 else gp.X
    n = len(gpX)
    bound_min, bound_max = Config.X[0][0], Config.X[0][1]

    _plot_objective_function(ax, objective_x, objective_fx, zorder=2)
    _plot_gp_model(gp, ax, bound_min, bound_max)
    logger.info(f"SIZES ARE {gp.X.shape} AND {gp.Y.shape}, {gp.X}")
    gp_X = gp.X[:, 0].reshape(-1, 1)
    logger.info(f"SIZES ARE {gp_X.shape} AND {gp.Y.shape}, {gp_X}")

    _modify_gp_plot(ax, gpX, gp.Y)
    _plot_collaborator_data(ax, gpX, gp.Y, zorder=6)

    _plot_current_data(ax, gpX, gp.Y, n, zorder=5)
    _plot_safe_region(ax, safe_region, gpX)
    _set_labels_and_limits(ax, filename)

    # Finalize and save the plot
    plt.tight_layout()
    # plt.legend()
    plt.savefig(filename)
    logger.info(f"Figure saved in {filename}")
    plt.close(fig)


def linearly_spaced_combinations(bounds: Tuple[float], num_samples: int
                                 ) -> np.ndarray:
    """
    Return 2-D array with all linearly spaced combinations with the bounds.

    Parameters
    ----------
    bounds: The bounds for the variables, [(x1_min, x1_max), ...]
    num_samples: Number of samples to use for every dimension. Can be a
        constant if the same number should be used for all, or an array to
        fine-tune precision. Total number of data points is
        num_samples ** len(bounds).

    Returns
    -------
    combinations: A 2-d arrray. If d = len(bounds) and l = prod(num_samples)
        then it is of size l x d, that is, every row contains one combination
        of inputs.
    """
    num_vars = len(bounds)

    num_samples = [num_samples] * num_vars

    if len(bounds) == 1:
        return np.linspace(bounds[0][0], bounds[0][1], num_samples[0])[:, None]

    # Create linearly spaced test inputs
    inputs = [np.linspace(b[0], b[1], n) for b, n in zip(bounds,
                                                         num_samples)]

    # Convert to 2-D array
    return np.array([x.ravel() for x in np.meshgrid(*inputs)]).T


def save_results(results: List[List[float]], output_file: str):
    """
    Save optimization results to a CSV file.

    Parameters
    ----------
    results: List of optimization results
    output_file: Path to output CSV file
    """
    pd.DataFrame(results).T.to_csv(output_file, index=True)
    logger.info(f"Results saved to {output_file}")
