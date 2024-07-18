#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 4/1/24 at 17:35:24

@author: jalcibar
"""
import matplotlib.pyplot as plt
import seaborn as sns
# %% imports
import tensorflow as tf
import tensorflow_probability as tfp

tfd = tfp.distributions
tfpl = tfp.layers
print(f"TF version {tf.__version__}")
print(f"TFP version {tfp.__version__}")


def plot_weight_posteriors(names, qm_vals, qs_vals, save_fig_path, fname):
    """
    Save a PNG plot with distributions of weight means and stddevs.

    Args:
      names: A Python `iterable` of `str` variable names.
      qm_vals: A Python `iterable`, the same length as `names`,
        whose elements are Numpy `array`s, of any shape, containing
        posterior means of weight variables.
      qs_vals: A Python `iterable`, the same length as `names`,
        whose elements are Numpy `array`s, of any shape, containing
        posterior standard deviations of weight variables.
      save_fig_path: The directory path where the figure will be saved.
      fname: The file name for the saved figure.
    """
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(12, 6))

    # Plotting distribution of weight means using KDE with filled area
    for n, qm in zip(names, qm_vals):
        sns.kdeplot(qm.reshape([-1]), ax=axs[0], fill=True, label=n)  # Added fill=True
    axs[0].set_title('Weight Means')
    # axs[0].set_xlim([-1.5, 1.5])
    axs[0].legend()

    # Plotting distribution of weight stddevs using KDE with filled area
    for n, qs in zip(names, qs_vals):
        sns.kdeplot(qs.reshape([-1]), ax=axs[1], fill=True)  # Added fill=True
    axs[1].set_title('Weight Stddevs')
    # axs[1].set_xlim([0, 2.])

    plt.tight_layout()
    plt.savefig(f"{save_fig_path}/{fname}.png")  # Save the figure to the specified path
    plt.close(fig)  # Close the plot to free up memory