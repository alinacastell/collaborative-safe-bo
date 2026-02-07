"""
resultplotter.py

Module for plotting the averaged optimal results of all methods and actions.
The plots generated correspond to the quantitative results or evaluation
comparison between methods. The x-axis of the resulting plot represents the
number of evaluations (budget), while the y-axis represents the evaluation
value (optimal point).

Note that before running this module, the data generated from the
'postprocessing.py' module is needed.
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from utils import setup_logger

logger = setup_logger(__name__)


class ResultPlotter:
    """
    A class for plotting optimization results with confidence intervals.

    This class reads data from CSV files, processes it, and creates plots
    comparing different optimization methods and actions, by comparing the
    average optimal value for all maps and every budget.

    Parameters
    ----------
    directory: Path to the directory containing optimal result CSV files.
    action: The action to optimize ("bw", "tl", or "both").
    output_file: Name of the output plot file.
    plot_type: Type of plot to generate ("std", "lenscales", or "weak").
    """
    def __init__(self, directory: str, action: str, output_file: str,
                 plot_type: str = "std"):
        """Initialization, see `ResultPlotter`."""
        self.directory = directory
        self.actions = ["bw", "tl"] if action == "both" else [action]
        self.output_file = output_file

        if plot_type == "std":
            # self.methods = ['safeoptmc', 'cosbo']
            self.methods = ['random-exploration', 'safeoptmc', 'cosbo']
            self.colors = {
                'safeoptmc': "orange",
                'cosbo': "skyblue",
                'random-exploration': "palevioletred"
            }
        elif plot_type == "lenscales":
            self.methods = [
                'random-exploration', 'safeoptmc', 'safeoptmc-lenscale05',
                'safeoptmc-lenscale4'
                ]
            self.colors = {
                'safeoptmc': "orange",
                'safeoptmc-lenscale05': "darkgoldenrod",
                'safeoptmc-lenscale4': "dodgerblue",
                'random-exploration': "palevioletred"
            }
        elif plot_type == "weak":
            self.methods = ['random-exploration', 'safeoptmc', 'cosbo-weak']
            self.colors = {
                'safeoptmc': "orange",
                'cosbo-weak': "skyblue",
                'random-exploration': "palevioletred"
            }

    def get_file_path(self, method, action):
        """Generate the file path for a given method and action."""
        if method == 'cosbo-weak':
            method = 'cosbo'
        return os.path.join(self.directory, f"{action}-{method}.csv")

    def read_data(self, file_path):
        """Read data from a CSV file."""
        try:
            df = pd.read_csv(file_path, index_col=0)
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except pd.errors.EmptyDataError:
            logger.error(f"File is empty: {file_path}")
            raise ValueError(f"File is empty: {file_path}")
        return df

    def plot_results(self, title: str):
        """
        Create and save a plot of the optimization results.

        This method reads data for each method and action, calculates average,
        minimum, and maximum values, and plots them with confidence intervals.
        The resulting plot is saved as an image file.
        """
        plt.figure(figsize=(10, 6))

        for method in self.methods:
            for action in self.actions:
                file_path = self.get_file_path(method, action)
                df = self.read_data(file_path)
                logger.info(f"Filepath is {file_path}")

                if df is not None:
                    if method == 'safeoptmc':
                        label_name = 'SafeOpt-MC'
                    elif method == 'cosbo':
                        label_name = 'CoSBO'
                    else:
                        label_name = 'Unsafe random'

                    data_rows = df.drop('Average', axis=0)
                    melted_df = data_rows.melt(
                        var_name='Budget', value_name='Optimal Value')
                    melted_df['Method'] = f"{method}-{action}"
                    logger.info(f"Shape of melted df{melted_df}")

                    # Plot using Seaborn
                    sns.lineplot(data=melted_df, x='Budget', y='Optimal Value',
                                 label=label_name,
                                 estimator="median",
                                 color=self.colors[method],
                                 errorbar=('pi', 50))
                    # errorbar=('ci',95)) ('pi',50)) ('sd'))

        plt.title(title)
        plt.xlabel('Budget Number')
        plt.ylabel('Optimal Scaled Value')
        plt.legend()
        plt.grid()

        ax = plt.gca()

        plt.xlim(0.0, 59.0)

        ticks = range(0, 60, 10)
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticks)

        short = '_'
        short += ''.join(self.actions)
        output_file = self.output_file
        plt.savefig(os.path.join(self.directory, output_file))
        plt.close()
        logger.info(f"Plot saved as {output_file}")


def parse_arguments() -> argparse.Namespace:
    text = "Plot output data from optimization"
    parser = argparse.ArgumentParser(description=text)
    parser.add_argument("action", choices=["bw", "tl", "both"],
                        help="Action to optimize")
    return parser.parse_args()


def main():
    args = parse_arguments()

    try:
        # Modify to working directory
        directory = "data/optims"
        output_file = f'average_budget_comparison_{args.action}_pi.png'
        plot_type = "std"
        # Possible modifications
        # 'with beta 10 and lengthscale 4')
        # 'with weakly performing collaborator')
        # Lengthscale Comparison with SafeOpt-MC
        # Optimization Method Comparison #with beta 10')
        param = "electrical Tilt" if args.action == "tl" \
                else "Horizontal Beamwidth"
        title = f'Optimization Method Comparison of {param} parameter'
        plotter = ResultPlotter(directory, args.action, output_file, plot_type)
        plotter.plot_results(title)
        logger.info("Plot optimization results.")

    except Exception as e:
        logger.exception(f"An error occurred {e}")
        return 1
    return 0


if __name__ == "__main__":
    main()
