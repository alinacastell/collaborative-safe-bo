"""
postprocessing.py

Module used to post-process the optimization output data.
The data from the 'random exploration' strategy will be processed as if it
were the 'safeoptmc' method. After post-processing, the name of the generated
file (csv) will have to be changed to 'random-exploration'.
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

from utils import setup_logger

logger = setup_logger(__name__)


class PostProcessor:
    """
    A class for post-processing optimization output data.

    This class merges multiple CSV files containing optimization results,
    calculates averages across all scenarios, and saves the consolidated
    data to a new CSV file.

    Parameters
    ----------
    directory: Path to the directory containing optimization result files.
    method: The optimization method used ("safeoptmc", "cosbo").
    action: The action that was optimized ("bw", "tl").
    """

    def __init__(self, directory, method, action):
        self.directory = directory
        self.method = method
        self.action = action
        # self.pattern = f'{method}-{action}*-seed*.csv'
        self.pattern = f'{method}-{action}*'
        self.output = f'{action}-{method}.csv'
        # self.output = f'{action}-random-exploration.csv'

    def merge_files(self):
        files = glob.glob(os.path.join(self.directory, self.pattern))
        if not files:
            print(f"No files found matching pattern: {self.pattern}")
            return

        merged_data = []
        for file in sorted(files):
            df = pd.read_csv(file, index_col=0)
            merged_data.append(df.iloc[0].values)

        merged_df = pd.DataFrame(merged_data)

        # Calculate average and append it to the dataframe
        average_row = merged_df.mean()
        new_row = [merged_df, average_row.to_frame().T]
        merged_df = pd.concat(new_row, ignore_index=True)

        # Set index and column names
        len_cols, len_df = len(merged_df.columns), len(merged_df)
        merged_df.columns = [f"Budget {i}" for i in range(len_cols)]
        merged_df.index = [f"Map {i+1}" for i in range(len_df-1)] + ["Average"]
        merged_df.index.name = "Map/Average"

        # Save merged dataframe to csv
        output_path = os.path.join(self.directory, self.output)
        merged_df.to_csv(output_path)
        logger.info(f"Merged file saved as: {output_path}")

    def process_all(self):
        self.merge_files()


def parse_arguments() -> argparse.Namespace:
    text = "Post-process output data from optimization"
    parser = argparse.ArgumentParser(description=text)
    parser.add_argument("method", choices=["safeoptmc", "cosbo"],
                        help="Optimization method to use")
    parser.add_argument("action", choices=["bw", "tl"],
                        help="Action to optimize")
    return parser.parse_args()


def main():
    args = parse_arguments()

    try:
        directory = "data/optims"
        processor = PostProcessor(directory, args.method, args.action)
        processor.process_all()
        logger.info("Post-processing completed.")

    except Exception as e:
        logger.exception(f"An error occurred {e}")
        return 1
    return 0


if __name__ == "__main__":
    main()
