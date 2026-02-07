"""
safeoptmc.py

This module provides the SafeOpt-MC algorithm for safe optimization and the
implementation of a random exploration strategy based on the original work
from SafeOpt at:

    https://github.com/befelix/SafeOpt

This script uses parts of the algorithm logic from that repository.

Note: all data generated from the random exploration strategy is saved
locally as 'safeoptmc', a change of name should be done only after
postprocessing the file.
"""
from pathlib import Path
from typing import Dict, List, Tuple

import GPy
import numpy as np

from config import Config
from globalstate import GlobalState
from localsimulator import LocalSimulator
from utils import plot, setup_logger

logger = setup_logger(__name__)


class SafeOptMC:
    """
    Implements the SafeOpt-MC algorithm for safe optimization.


    Parameters
    ----------
    simulator:
        Simulator object for evaluating the objective function
    parameter_set:
        Set of parameters to optimize over
    fmin:
        Minimum safe threshold for each safety constraint
    num_contexts:
        Number of context variables
    beta:
        Exploration-exploitation trade-off parameter
    threshold:
        Threshold for expanding the safe set
    """
    def __init__(self, simulator: LocalSimulator, parameter_set, fmin,
                 num_contexts=0, beta=2, threshold=0.5):
        self.simulator = simulator
        self.global_state = GlobalState()
        self.config = Config()

        self.fmin = fmin
        self.num_contexts = num_contexts
        self.beta = beta
        self.threshold = threshold

        if self.num_contexts > 0:
            context_shape = (parameter_set.shape[0], self.num_contexts)
            self.inputs = np.hstack((parameter_set,
                                     np.zeros(context_shape,
                                              dtype=parameter_set.dtype)))
            self.parameter_set = self.inputs[:, :-self.num_contexts]
        else:
            self.inputs = self.parameter_set = parameter_set

        # Initialize sets
        self.Q = np.empty((self.inputs.shape[0], 2 * len(self.fmin)),
                          dtype=np.float64)
        self.S = np.zeros(self.inputs.shape[0], dtype=bool)
        self.E = self.S.copy()
        self.M = self.S.copy()

    @property
    def context(self):
        """Return the current context variables."""
        if self.num_contexts:
            return self.inputs[0, -self.num_contexts:]

    @context.setter
    def context(self, context):
        """
        Set the current context and update confidence intervals.

        Parameters
        ----------
        context: ndarray
            New context that should be applied to the input parameters
        """
        if self.num_contexts:
            if context is None:
                raise ValueError("Need to provide value for context.")
            self.inputs[:, -self.num_contexts:] = context

    def _initialize_global_state(self, gps):
        """Initialize global state variables."""
        dummy_point = np.zeros((1, gps[0].input_dim))
        scaling = [gpm.kern.Kdiag(dummy_point)[0] for gpm in gps]
        scaling = np.sqrt(np.asarray(scaling))
        y_global = np.concatenate([gps[0].Y]+[gp.Y for gp in gps[1:]], axis=1)
        self.global_state.initialize(gps[0].X, y_global, scaling)

    def _add_context(self, x, context):
        """
        Add the context to a vector.

        Parameters
        ----------
        x: Input vector
        context: Context to add

        Returns
        -------
        x_extended: Input vector with added context
        """
        context = np.atleast_2d(context)
        num_contexts = context.shape[1]
        x = np.array([x])
        x2 = np.empty((x.shape[0], x.shape[1] + num_contexts),
                      dtype=np.float64)
        x2[:, :x.shape[1]] = x
        x2[:, x.shape[1]:] = context
        return x2

    def add_point(self, gp: GPy.models.GPRegression, x: np.ndarray,
                  y: np.ndarray, context: np.ndarray = None
                  ) -> GPy.models.GPRegression:
        """Add a new data point to the existing GP model."""
        if context is not None:
            x = self._add_context(x, context)
        gp.set_XY(np.vstack([gp.X, x]), np.vstack([gp.Y, y]))

    def add_new_point(self, GP: List[GPy.models.GPRegression], x: np.ndarray,
                      y: np.ndarray, context: np.ndarray = None
                      ) -> List[GPy.models.GPRegression]:
        """
        Add a new function observation to the GP models.

        Parameters
        ----------
        GP: The list of GP models that a new point should be added to.
        x: Input point in the x axis
        y: Observation from the objective function
        context: Context for the point (optional)

        Returns
        -------
        GP: List of updated GP models
        """
        x = np.atleast_2d(x)  # shape (1, 1)
        y = np.atleast_2d(y)  # shape (1, 2)

        if self.num_contexts:
            x = self._add_context(x, context)

        for i, gp in enumerate(GP):
            notnan = ~np.isnan(y[:, i])
            if np.any(notnan):
                gp = self.add_point(gp, x[notnan, :], y[notnan, [i]])
        self.global_state.update(x, y)

    def _remove_last_data_point(self, gp: GPy.models.GPRegression
                                ) -> GPy.models.GPRegression:
        """
        Remove from our existing data but maintain the same model

        Parameters
        ----------
        gp: The gp that the last data point should be removed from
        """
        gp.set_XY(gp.X[:-1, :], gp.Y[:-1, :])

    def remove_last_data_point(self, gps: List[GPy.models.GPRegression]
                               ) -> List[GPy.models.GPRegression]:
        """Remove the data point that was last added to the GP."""
        last_y = self.global_state._y[-1]
        for gp, yi in zip(gps, last_y):
            if not np.isnan(yi):
                gp.set_XY(gp.X[:-1, :], gp.Y[:-1, :])
        self.global_state._x = self.global_state._x[:-1, :]
        self.global_state._y = self.global_state._y[:-1, :]
        return gps

    def update_confidence_intervals(self, GP: List[GPy.models.GPRegression],
                                    context: np.ndarray = None) -> np.ndarray:
        """
        Recompute the confidence intervals using the posterior prediction of
        the GP model.

        Parameters
        ----------
        GP: The list of GP models
        context: Current context (optional)

        Returns
        ----------
        Q: Updated confidence intervals
        """
        # Update context to current setting
        self.context = context

        for i in range(len(GP)):
            # Evaluate acquisition function
            mean, var = GP[i].predict_noiseless(self.inputs)
            mean = mean.mean(axis=1) if mean.shape[1] > 1 else mean.squeeze()
            std_dev = np.sqrt(var.squeeze())

            # Update confidence intervals: lower and upper
            self.Q[:, 2 * i] = mean - self.beta * std_dev
            self.Q[:, 2 * i + 1] = mean + self.beta * std_dev

    def compute_sets(self, GP: List[GPy.models.GPRegression]
                     ) -> Tuple[np.ndarray]:
        """
        Compute the safe set of points, maximizers, and expanders based on
        current confidence bounds.

        Parameters
        ----------
        GP: The list of GP models

        Returns
        ----------
        S, M, E: Updated safe set, maximizers, and expanders
        """
        # Safe set
        self.S[:] = np.all(self.Q[:, ::2] > self.fmin, axis=1)

        # Confidence intervals
        lower, upper = self.Q[:, :2].T

        # Initialize M and E to False
        if not np.any(self.S):
            self.M[:] = False
            self.E[:] = False
            return

        logger.info("Computing sets...")

        # Potential maximizers
        # Points with safe uppper bound above the best, safe lower bound
        self.M[:] = False
        self.M[self.S] = upper[self.S] >= np.max(lower[self.S])

        # Maximum width (variance) in M
        max_var = np.max(upper[self.M] - lower[self.M])
        w_max = max_var / self.global_state.scaling[0]

        # Potential expanders
        # Skip values in M and those with width <= w_max or the threshold
        self.E[:] = False
        lower = self.Q[:, ::2]
        upper = self.Q[:, 1::2]

        scaling = self.global_state.scaling[0]
        threshold_beta = self.threshold * self.beta
        s = np.logical_and(self.S, ~self.M)
        s[s] = (np.max((upper[s, :] - lower[s, :]) / scaling, axis=1) > w_max)
        s[s] = np.any(upper[s, :] - lower[s, :] > threshold_beta, axis=1)

        # If no points with wide enough variance (w_max)
        if not np.any(s):
            logger.warning("No points with enough wmax!")
            return

        # Set of safe expanders
        E_safe = np.zeros(np.count_nonzero(s), dtype=bool)

        # Sort element with largest variance first
        sort_index = np.max(upper[s, :] - lower[s, :], axis=1).argsort()[::-1]

        for index in sort_index:
            # Check if expander for all GPs
            for i, gp in enumerate(GP):
                # Skip evlauation if 'no' safety constraint
                if self.fmin[i] == -np.inf:
                    continue

                # Add safe point with its max possible value to the gp
                self.add_point(gp, x=self.parameter_set[s, :][index, :],
                               y=upper[s, i][index], context=self.context)

                # Prediction of previously unsafe points based on that
                mean2, var2 = gp.predict_noiseless(self.inputs[~self.S])

                # Remove fake data point from the GP again (return to plot)
                self._remove_last_data_point(gp)
                mean2 = mean2.squeeze()
                var2 = var2.squeeze()
                l2 = mean2 - self.beta * np.sqrt(var2)

                # If any unsafe lower bound is suddenly above fmin then
                # the point is an expander
                E_safe[index] = np.any(l2 >= self.fmin[i])

                # Break if one safety GP is not an expander
                if not E_safe[index]:
                    break

            # Since we sorted by uncertainty and only the most
            # uncertain element gets picked by SafeOpt anyways, we can
            # stop after we found the first one: E_safe is at most one point
            if E_safe[index]:
                break

        self.E[s] = E_safe

    def get_next_point(self) -> np.ndarray:
        """Get the next point to evaluate based on the current sets."""
        if not np.any(self.S):
            raise EnvironmentError("There are no safe points to evaluate.")

        # Get lower and upper bounds
        lower = self.Q[:, ::2]
        upper = self.Q[:, 1::2]

        ME = np.logical_or(self.M, self.E)
        v = np.max(upper[ME]-lower[ME] / self.global_state.scaling[0], axis=1)
        x = self.inputs[ME, :][np.argmax(v), :]

        if self.num_contexts:
            return x[:-self.num_contexts]
        else:
            return x

    def initialize_gp(
            self, eng, initial_x: np.ndarray, action_type: str
            ) -> Tuple[List[GPy.models.GPRegression], float, float, float]:
        """
        Initialize the GP models for performance and safety functions.

        Parameters
        ----------
        eng: Filename of simulator data to get y-axis measures
        initial_x: Initial safe point
        action_type: Type of action

        Returns
        ----------
        gps, ini_x, y, y2: Initialized GPs and initial measurements
        """
        logger.info("Initializing GPs...")

        # Define Kernel
        kernel = GPy.kern.RBF(
            input_dim=1, variance=.5, lengthscale=1.0, ARD=True)
        kernel2 = kernel.copy()

        # Measurement noise
        noise_var, noise_var2 = 0.01 ** 2, 1e-5

        # Evaluate initial safe point on objective and safety functions
        ini_x = np.atleast_2d(initial_x)
        f_x = self.simulator.objective(eng, initial_x, action_type)
        y, y2 = f_x[:, 0, None], f_x[:, 1, None]

        # Gaussian Process model of performance and safety functions
        gp = GPy.models.GPRegression(ini_x, y, kernel, noise_var=noise_var)
        gp2 = GPy.models.GPRegression(ini_x, y2, kernel2, noise_var=noise_var2)
        gps = [gp, gp2]

        self._initialize_global_state(gps=gps)

        return gps, ini_x[0, 0], y[0, 0], y2[0, 0]

    def safe_opt(self, eng, GP: List[GPy.models.GPRegression],
                 end_budget: int, trials: List, action_type: str, filename: str,
                 obj_x: np.ndarray, obj_f: np.ndarray, obj_f_safe: np.ndarray,
                 context: np.ndarray = None
                 ) -> Tuple[List[float], List[float]]:
        """
        Perform safe optimization using the SafeOpt-MC algorithm.

        Parameters
        ----------
        eng: Filename of simulator data to get y-axis measures
        GP: a List of two instances of GPy.models.GPRegression for the
            performance and safety functions
        end_budget: Optimization budget
        trials: List to store optimization x-axis and y-axis points for main
            and safety function
        action_type: Type of action ("beamwidth" or "tilt" parameters)
        filename: Filename for saving plots
        obj_x, obj_f, obj_f_safe: Objective and safety functions data
        context: Current context (optional)

        Results
        ----------
        optims, trials: Optimization results and data
        """
        logger.info("Starting SafeOpt...")

        plot(GP[0], f"{filename}-b0", obj_x, obj_f, safe_region=self.S)
        safe_filename = str(Path("../safe") / Path(f"{filename}-b0").relative_to(".."))
        plot(GP[1], safe_filename, obj_x, obj_f_safe, self.S)

        optims = []
        optim_value = -np.inf
        for i in range(end_budget):
            logger.info(f"Budget number: {i}")
            # Update confidence intervals
            self.update_confidence_intervals(GP, context=context)

            # Compute safe sets
            self.compute_sets(GP)

            # Predict next value
            next_x = self.get_next_point()

            # Evaluate on performance function
            meas_y = self.simulator.objective(eng, next_x, action_type)

            # Update GP with newly predicted value
            self.add_new_point(GP, next_x, meas_y, context=context)
            trials.extend([(next_x[0], meas_y[0][0]),
                           (next_x[0], meas_y[0][1])])

            if i+1 == 1 or i+1 == 5 or i+1 == 10:
                logger.info(f"Saving function figures in {filename}-b{i+1}")
                plot(GP[0], f"{filename}-b{i+1}", obj_x, obj_f, self.S)
                safe_filename = str(Path("../safe") / Path(f"{filename}-b{i+1}").relative_to(".."))
                plot(GP[1], safe_filename, obj_x, obj_f_safe, self.S)

            # Update max value
            optim_value = max(optim_value, meas_y[0, 0])
            logger.info(f"For budget {i} optimization value: {optim_value}")
            optims.append(optim_value)

        return optims, trials

    def random_exploration(self, eng, GP: List[GPy.models.GPRegression],
                           end_budget: int, trials: List, action_type: str,
                           seed: int, context: np.ndarray = None
                           ) -> Tuple[List[float], List[float]]:
        """
        Perform optimization using random exploration.

        Parameters
        ----------
        eng: Filename of simulator data to get y-axis measures
        GP: a List of two instances of GPy.models.GPRegression for the
            performance and safety functions
        end_budget: Optimization budget
        trials: List to store optimization x-axis and y-axis points for main
            and safety function
        action_type: Type of action ("beamwidth" or "tilt" parameters)
        seed: Random seed for random exploration method
        context: Current context (optional)

        Results
        ----------
        optims, trials: Optimization results and data
        """
        logger.info("Starting Random Exploration...")

        np.random.seed(seed)
        low = self.config.X[0][0]
        high = self.config.X[0][1]
        x_pool = np.random.uniform(low=low, high=high, size=1000)
        np.random.shuffle(x_pool)

        optims = []
        optim_value = -np.inf
        for i in range(end_budget):
            logger.info(f"Budget number: {i}")

            # Get next random value
            next_x = x_pool[i]
            next_x = np.atleast_2d(next_x)

            # Evaluate on performance function
            meas_y = self.simulator.objective(eng, next_x, action_type)

            # Update GP with new value
            self.add_new_point(GP, next_x, meas_y, context=context)
            trials.extend([(next_x[0], meas_y[0][0]),
                           (next_x[0], meas_y[0][1])])

            # Update max value
            optim_value = max(optim_value, meas_y[0, 0])
            logger.info(f"For budget {i} optimization value: {optim_value}")
            optims.append(optim_value)

        return optims, trials

    def optim(self, eng, budget: int, initial_x: np.ndarray, 
              action_type: str, filename: str, seed: int = None
              ) -> Tuple[List[float], List[float]]:
        """
        Perform optimization using SafeOpt-MC or Random exploration.

        Parameters
        ----------
        eng: Filename of simulator data to get y-axis measures
        budget: Optimization budget
        initial_x: Initial x-axis safe point
        safe_meas: Safety measure
        action_type: Type of action ("beamwidth" or "tilt" parameters)
        filename: Filename for saving plots
        seed: Random seed for random exploration method

        Returns
        ----------
        optims, estimation_values: Optimization results and estimated values
        """
        logger.info("Generating objective function for plotting purposes")
        obj_x, obj_f, obj_f_safe = self.simulator.generate_objective_function(
            eng, action_type)

        # Initialize performance and safe GPs
        gps, initial_x, fobj, fsafe = self.initialize_gp(
            eng, initial_x, action_type)

        logger.info(f"INITIAL X POINT IS: {initial_x}")

        # Create "safe" dir if it does not exist
        Path("../safe/static/safeoptmc").mkdir(parents=True, exist_ok=True)

        # Store initial estimated values
        trials = [(initial_x, fobj), (initial_x, fsafe)]
        if seed is not None:
            optims, estimation_values = self.random_exploration(
                eng, gps, budget, trials, action_type, seed)
        else:
            optims, estimation_values = self.safe_opt(
                eng, gps, budget, trials, action_type, filename, obj_x, obj_f, obj_f_safe)

        # Plot fully estimated GP
        plot(gps[0], filename, obj_x, obj_f, safe_region=self.S)
        safe_filename = str(Path("../safe") / Path(filename).relative_to(".."))
        plot(gps[1], safe_filename, obj_x, obj_f_safe, safe_region=self.S)

        return optims, estimation_values
