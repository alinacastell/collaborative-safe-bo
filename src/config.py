"""
config.py

File to store constants.
These constants are adjustable and new ones can be added.
"""

import re
from pathlib import Path
from typing import List, Tuple

import numpy as np


class Config:
    # Directories
    CORR_DIR: str = "../data/safeoptmc/"
    OPT_DIR: str = "../data/safeoptmc/"
    SIMULATOR_DIR: str = "../simulator_data/"

    # Scenario configuration
    SCENARIO_FILE: str = "../simulator_config/scenarios.json"
    SCALING_FILE: str = "../simulator_config/scaling_config.json"
    TRAFFIC_VOLUMES: List[float] = [5e7, 15e7, 25e7]

    # List of random starting points x
    RND_INITIAL_BW: List[float] = [
        58.22395132, 63.61211454, 33.52769224, 53.90406306, 42.67916749,
        49.70563625, 23.16586246, 77.97849928, 73.55185773, 49.7106939, 35.0]
    RND_INITIAL_TL: List[float] = [
        1.48415589, 10.07439854, 4.54572461, 4.92460281, 7.17080349,
        1.41840667, 8.82444384, 9.44948362, 5.41469144,  0.81929254, 7.0]

    # Optimization parameters
    END_BUDGET: int = 60
    SAFE_MEAS: str = "coverage"
    # Adjust to change optimization action
    ACTION_TYPE: str = "beamwidth"   # "beamwidth" or "tilt"
    ACTION_SHORT: str = "bw"    # "bw" or "tl"
    ACTION_CORR: str = "tl"     # "tl" or "bw" (opposite to action_short)
    X: List[Tuple[float, float]] = [(10.0, 80.0)]  # (10.0,80.0) or (0.0,20.0)
    PLOT_LIM: int = 0  # 35 or 5
    RND_INITIAL_X: List[float] = RND_INITIAL_BW  # _BW or _TL

    @classmethod
    def get_fmin(cls) -> List[float]:
        """Set safety threshold value"""
        return [-np.inf, 0.4] if cls.ACTION_TYPE == "tilt" else [-np.inf, 0.4]

    @classmethod
    def get_output_file(cls, action_short: str, method: str, map_num: str,
                        volume: str, start_point: int, seed: str = None,
                        optims: bool = False) -> str:
        if optims and seed:
            dir = "../data/optims_random_exploration"
            Path(dir).mkdir(parents=True, exist_ok=True)
            return (f"{dir}/{method}-{action_short}"
                    f"{map_num}-{volume}-s{start_point}-seed{seed}.csv")
        elif optims:
            dir = "../data/optims"
            Path(dir).mkdir(parents=True, exist_ok=True)
            return (f"{dir}/{method}-{action_short}{map_num}-{volume}"
                    f"-s{start_point}.csv")
        else:
            dir = f"../data/{method}"
            Path(dir).mkdir(parents=True, exist_ok=True)
            return (f"{dir}/{action_short}{map_num}-{volume}"
                    f"-s{start_point}.csv")

    @classmethod
    def get_plot_file(cls, method: str, name: str, collab: str = None,
                      seed: int = None) -> str:
        dir = f"../static/{method}"
        Path(dir).mkdir(parents=True, exist_ok=True)
        if not collab:
            if seed is not None:
                return f"{dir}/{Config.ACTION_SHORT}{name}"
            return f"{dir}/{Config.ACTION_SHORT}{name}"
        else:
            # Extract the numbers from the strings
            num = re.search(r'(\d+-\d+)', collab.split('/')[-1]).group(0)
            filename = f"{name}-collab{num}"
            return f"{dir}/{Config.ACTION_SHORT}{filename}"

    @classmethod
    def get_plot_file_rndexp(cls, method: str, name: str, seed: int) -> str:
        dir = "../static/random_exploration"
        Path(dir).mkdir(parents=True, exist_ok=True)
        return f"{dir}/{Config.ACTION_SHORT}{name}-seed{seed}"
