# ==========================================
# IMPORTS & DEPENDENCIES
# ==========================================
import matplotlib.pyplot as plt
import scipy.stats as stats
import pandas as pd
import numpy as np

from constants import PLOT_CONFIGS

# ==========================================
# VISUALIZATION FUNCTIONS
# ==========================================
def plot_histograms(df, bins=30, figsize=(12, 8), title=None, plot_configs=None, save=False):
    """
    Plots histograms for a DataFrame's columns. Adapts to single or multiple columns
    and supports a grid layout for multiple variables.

    Args:
        df (pd.DataFrame or pd.Series): DataFrame or Series containing the data.
        bins (int): Number of bins for the histograms.
        figsize (tuple): Size of the figure.
        title (str): Overall title for the plot (optional).
        plot_configs (dict): Optional plot configuration dictionary for each column.
                             Uses global PLOT_CONFIGS if not provided.
    """
    # ------------------------------------------
    # 1. Configuration Setup
    # ------------------------------------------
    if plot_configs is None:
        plot_configs = PLOT_CONFIGS

    # ------------------------------------------
    # 2. Single Column / Series Plotting
    # ------------------------------------------
    if isinstance(df, pd.Series) or df.shape[1] == 1:
        # Determine the column name properly
        column = df.columns[0] if isinstance(df, pd.DataFrame) else df.name
        
        # Calculate statistical metrics (Skewness and Kurtosis) ignoring NaN values
        skewness = stats.skew(df.dropna())
        kurtosis = stats.kurtosis(df.dropna(), fisher=False)

        # Initialize the figure
        plt.figure(figsize=figsize)
        
        # Plot the histogram
        plt.hist(df.dropna(), bins=bins, color=plot_configs[column]["color"], alpha=0.7, edgecolor="black")
        
        # Set plot aesthetics: title, labels, legends, and grid
        plt.title(plot_configs[column]["title"], fontsize=12)
        plt.xlabel(plot_configs[column]["label"])
        plt.ylabel("Frequency")
        plt.legend([f"Skewness: {skewness:.2f}\nKurtosis: {kurtosis:.2f}"], loc="upper right", fontsize=10)
        plt.grid(True)
        
        # Set overall figure title if provided
        if title is not None:
            plt.title(title, fontsize=16, fontweight="bold")
            
        # Adjust layout and render
        plt.tight_layout()
        plt.show()
        
    # ------------------------------------------
    # 3. Multiple Columns Plotting (Grid Layout)
    # ------------------------------------------
    else:
        # Calculate grid dimensions dynamically based on the number of columns
        num_cols = df.shape[1]
        rows = int(np.ceil(np.sqrt(num_cols)))
        cols_in_row = int(np.ceil(num_cols / rows))

        # Create subplots grid
        fig, axes = plt.subplots(rows, cols_in_row, figsize=figsize)
        
        # Set overall figure title if provided
        if title is not None:
            fig.suptitle(title, fontsize=16)
            
        # Flatten the axes array for easy iteration
        axes = axes.flatten()

        # Iterate through columns and plot each one sequentially
        for idx, col in enumerate(df.columns):
            # Calculate statistical metrics for the current column
            skewness = stats.skew(df[col].dropna())
            kurtosis = stats.kurtosis(df[col].dropna(), fisher=False)

            # Plot histogram on the corresponding subplot axis
            axes[idx].hist(df[col].dropna(), bins=bins, color=plot_configs[col]["color"], alpha=0.7, edgecolor="black")
            
            # Set subplot aesthetics: title, labels, legends, and grid
            axes[idx].set_title(plot_configs[col]["title"], fontsize=12)
            axes[idx].set_xlabel(plot_configs[col]["label"])
            axes[idx].set_ylabel("Frequency")
            axes[idx].grid(True)
            axes[idx].legend([f"Skewness: {skewness:.2f}\nKurtosis: {kurtosis:.2f}"], loc="upper right", fontsize=10)

        # Hide any unused subplots (if num_cols < total grid spots)
        for idx in range(num_cols, len(axes)):
            axes[idx].axis("off")

        # Adjust layout and save the figure if required
        plt.tight_layout()
        if save:
            fig.savefig(f"plots/" + title)
            
        # Render the multi-plot grid
        plt.show()
        