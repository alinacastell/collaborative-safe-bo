"""
global_state.py

Module that initializes and updates global variables when adding or removing
points from the GP model used on both algorithms, SafeOptMc and CoSBO.
This entire module is based on the original work from SafeOpt at:

    https://github.com/befelix/SafeOpt
"""

import numpy as np


class GlobalState:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(GlobalState, cls).__new__(cls)
            cls._instance._x = None
            cls._instance._y = None
            cls._instance.scaling = None
        return cls._instance

    def initialize(self, x, y, scaling):
        self._x = x
        self._y = y
        self.scaling = scaling

    def update(self, x, y):
        if self._x is None:
            self._x = x
            self._y = y
        else:
            self._x = np.concatenate((self._x, x), axis=0)
            self._y = np.concatenate((self._y, y), axis=0)

    def scaling_initialized(self):
        return self.scaling is not None


global_state = GlobalState()
