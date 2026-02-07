"""
cosbo.py

CoSBO algorithm that initializes optimization process with a collaborative
approach using data from a set of known collaborator functions.
Then, continues optimizing using the SafeOpt-MC algorithm.
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple

import GPy
import numpy as np
from scipy.stats import pearsonr

from config import Config
from globalstate import GlobalState
from localsimulator import LocalSimulator
from safeoptmc import SafeOptMC
from utils import (equalize_list_len, get_collaborator_values,
                   get_performance_data, linearly_spaced_combinations, plot,
                   setup_logger)

logger = setup_logger(__name__)


class CoSBO:
    """
    CoSBO algorithm that performs optimization with SafeOpt-MC using
    collaborator data during the initial steps of the process.

    Parameters
    ----------
    simulator: Simulator object to evaluate objective functions
    """
    def __init__(self, simulator: LocalSimulator):
        self.simulator = simulator
        self.config = Config()
        self.global_state = GlobalState()
        self.safe_opt_mc = SafeOptMC(
            simulator, linearly_spaced_combinations(self.config.X, 1000),
            self.config.get_fmin(), num_contexts=1, beta=2)
        self.context = np.array([[1.]])

    def _initialize_global_state(self, gps):
        """Initialize global state variables."""
        dummy_point = np.zeros((1, gps[0].input_dim))
        scaling = [gpm.kern.Kdiag(dummy_point)[0] for gpm in gps]
        scaling = np.sqrt(np.asarray(scaling))
        y_global = np.concatenate([gps[0].Y]+[gp.Y for gp in gps[1:]], axis=1)
        self.global_state.initialize(gps[0].X, y_global, scaling)

    def _set_context(self, correlation: float = None):
        """
        Set the context based on the correlation value or default.

        Parameters
        ----------
        correlation: Correlation value to use as context

        Returns
        -------
        context: The set context value
        """
        if correlation:
            self.context = np.array([[correlation]])
        else:
            self.context = np.array([[1.]])
        return self.context

    def get_top_correlated_indices(self, main_file: Tuple[int, List[float]],
                                   collaborator_file: Tuple[int, List[float]],
                                   top_n: int = 10) -> List[int]:
        """
        Find indices of points with highest correlation contribution.

        Parameters
        ----------
        main_file: Tuple containing main agent's data
        collaborator_file: Tuple containing collaborator's data
        top_n: Number of top correlated indices to return

        Returns
        -------
        indices, correlation: Most correlated indices and overall correlation
                              value
         """
        x, y = main_file[0][1], collaborator_file[1]
        correlation, _ = pearsonr(x, y)
        logger.info(f"Maxium correlation is {correlation}")

        # SAVE WEAK CORRELATION
        # filename = "weakcorrvalues-tl.csv"
        # if not os.path.isfile(filename):
        #     with open(filename, "w") as fp:
        #         df = pd.DataFrame({'CorrelationValues':[correlation]})
        # else:
        #     logger.info("The file exists")
        #     df = pd.read_csv(filename, header=0)
        #     df.loc[len(df), 'CorrelationValues'] = correlation
        #     logger.info(f"The dataframe now is {df}")
        # df.to_csv(filename, index=False)

        x_mean, y_mean = np.mean(x), np.mean(y)
        x_std, y_std = np.std(x), np.std(y)

        contributions = (x - x_mean) * (y - y_mean) / (x_std*y_std*(len(x)-1))
        pairs = list(zip(range(len(x)), contributions))
        sorted_pairs = sorted(pairs, key=lambda p: abs(p[1]), reverse=True)

        return [index for index, _ in sorted_pairs[:top_n]], correlation

    def select_best_collaborator(self, main_file: str,
                                 collaborator_files: List[str]
                                 ) -> Tuple[int, List[int]]:
        """
        Selects the best collaborator based on the level of correlation between
        the performance values of the collaborators and the main agent.

        Parameters
        ----------
        main_file: Filename of main agent's data
        collaborator_files: List of filenames for collaborator data

        Returns
        -------
        best_idx, top_idxs, best_corr: Index of the most correlated
            collaborator, top indices, correlation value
        """
        logger.info("Selecting best collaborator...")

        # Main agent's performance function
        f = get_performance_data(main_file)

        # Read files used to obtain the best collaborator
        collaborators = get_performance_data(collaborator_files)

        # If most correlated collaborators maximum=True
        maximum = True
        if maximum:
            max_corr, best_idx = -np.inf, 1
            for idx, vals in collaborators:
                current_corr, _ = pearsonr(f[0][1], vals)
                logger.info(f"Pearson correlation: {current_corr:.4f}")
                if current_corr > max_corr:
                    max_corr = current_corr
                    best_idx = idx
        else:
            min_corr, best_idx = np.inf, 1
            for idx, vals in collaborators:
                current_corr, _ = pearsonr(f[0][1], vals)
                logger.info(f"Pearson correlation: {current_corr:.4f}")
                if current_corr < min_corr:
                    min_corr = current_corr
                    best_idx = idx

        top_idxs, best_corr = self.get_top_correlated_indices(
                              f, collaborators[best_idx])
        return best_idx, top_idxs, best_corr

    def select_collab_from_file(self, main_file: str,
                                collaborator_files: List[str]
                                ) -> Tuple[int, List[int]]:

        collab_id = 10
        collaborator_file = collaborator_files[collab_id]

        # Main agent's performance function
        f = get_performance_data(main_file)
        # Read files used to obtain the best collaborator
        collaborator = get_performance_data(collaborator_file)

        top_idxs, best_corr = self.get_top_correlated_indices(
                              f, (collab_id, collaborator[0][1]))

        return collab_id, top_idxs, best_corr

    def _add_collaborator_observations(self, gps, collab_x, collab_f, collab_g,
                                       trials):
        """
        Add observations from collaborator to the GP models.

        Parameters
        ----------
        gps: List of GP models to update
        collab_x: Input parameters from collaborator
        collab_f: Performance observations from collaborator
        collab_g: Safety observations from collaborator
        trials: List to store trial data

        Returns
        -------
        trials: Updated list of optimization data
        """
        for param, (f_obs, g_obs) in zip(collab_x[0],
                                         zip(collab_f[0], collab_g[0])):
            param = np.atleast_2d(param)
            obs = np.atleast_2d([f_obs, g_obs])
            self.safe_opt_mc.add_new_point(gps, param, obs, self.context)

            # Store estimated values
            trials.extend([(param, obs[0, 0]), (param, obs[0, 1])])
        return trials

    def initialize_gp_from_collaborator(
            self, eng, initial_x: np.ndarray, action_type: str,
            collab_inputs: np.ndarray, collab_performance: np.ndarray,
            collab_safety: np.ndarray, corr: float
            ) -> List[GPy.models.GPRegression]:
        """
        Initialize Gaussian Processes (GPs) using data from a collaborator.

        Parameters
        ----------
        eng: Filename of simulator data to get y-axis measures
        initial_x: Initial safe point
        action_type: Type of action (tilt or beamwidth)
        collab_inputs: Input parameter values from collaborator
        collab_performance: Performance values from collaborator
        collab_safety: Safety values from collaborator
        corr: Correlation value to use as context

        Returns
        -------
        gps, trials: Initialized GP models and optimization data
        """
        logger.info("Initializing GPs...")

        # Ensure 2d np arrays
        collab_x = np.atleast_2d(collab_inputs)
        collab_f = np.atleast_2d(collab_performance)
        collab_g = np.atleast_2d(collab_safety)
        ini_x = np.atleast_2d(initial_x)

        # Define Kernels
        k_parameters = GPy.kern.RBF(
            input_dim=1, variance=.5, lengthscale=1.0, active_dims=[0])
        k_context = GPy.kern.RBF(
            input_dim=1, variance=.5, lengthscale=1.0, active_dims=[1],
            name='context')
        k2_parameters = k_parameters.copy()
        kernel = k_parameters * k_context
        kernel2 = k2_parameters * k_context

        # Measurement noise
        noise_var, noise_var2 = 0.01 ** 2, 1e-5

        # Evaluate initial safe point with default context
        x = np.hstack([ini_x, self.context])
        f_x = self.simulator.objective(eng, initial_x, action_type)
        y, y2 = f_x[:, 0, None], f_x[:, 1, None]

        # Gaussian Process model of performance and safety functions
        gp = GPy.models.GPRegression(x, y, kernel, noise_var=noise_var)
        gp2 = GPy.models.GPRegression(x, y2, kernel2, noise_var=noise_var2)
        gps = [gp, gp2]

        # Store initial estimated values
        trials = []
        trials.extend([(initial_x[0, 0], y[0, 0]),
                       (initial_x[0, 0], y2[0, 0])])

        self._initialize_global_state(gps=gps)

        # Add observations from the collaborator to the GPs
        self._set_context(corr)
        trials = self._add_collaborator_observations(gps, collab_x, collab_f,
                                                     collab_g, trials)
        self._set_context()
        return gps, trials

    def optim(self, eng, budget: int, initial_x: np.ndarray, main_file_correlation: str,
              files_correlation: List[str], files_optimization: List[str],
              action_type: str, method: str, name: str
              ) -> Tuple[List[float], List[float]]:
        """
        Optimize the main objective function using the best collaborator's data

        Parameters
        ----------
        eng: Filename of simulator data to get y-axis measures
        budget: Budget for optimization iterations.
        initial_x: Initial safe point
        main_file_correlation: Filename for main agent's correlation data
        files_correlation: Filenames for collaborators' correlation data
        files_optimization: Filenames for optimization data
        action_type: Type of action (tilt or beamwidth)
        method: Method name for output files
        name: Name for output files

        Returns
        -------
        result, estimation_values: Optimization results and estimated values
        """
        logger.info("Generating objective function for plotting purposes")
        obj_x, obj_f, obj_f_safe = self.simulator.generate_objective_function(
            eng, action_type)

        files_correlation, files_optimization = equalize_list_len(
            files_correlation, files_optimization)
        collab_file, collab_idxs, best_corr = self.select_best_collaborator(
            main_file_correlation, files_correlation)

        collab = files_optimization[collab_file]
        x_vals, f_vals, g_vals = get_collaborator_values(collab, collab_idxs)

        # Initialize GP with observations from best collaborator
        gps, trials = self.initialize_gp_from_collaborator(
            eng, initial_x, "coverage", action_type, x_vals,
            f_vals, g_vals, best_corr)

        logger.info(f"INITIAL X POINT IS: {initial_x}")

        # Create "safe" dir if it does not exist
        Path("safe/static/cosbo").mkdir(parents=True, exist_ok=True)

        # Plot initial GP
        filename = self.config.get_plot_file(method, name, collab)
        plot(gps[0], filename, obj_x, obj_f, self.safe_opt_mc.S)

        result, estimation_values = self.safe_opt_mc.safe_opt(
            eng, gps, budget, trials, action_type,
            filename, obj_x, obj_f, obj_f_safe, context=self._set_context())

        # Plot final GP
        plot(gps[0], filename, obj_x, obj_f, self.safe_opt_mc.S)
        safe_filename = str(Path("../safe") / Path(filename).relative_to(".."))
        plot(gps[1], safe_filename, obj_x, obj_f_safe, self.safe_opt_mc.S)
        return result, estimation_values
