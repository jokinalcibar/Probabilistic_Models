#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 4/1/24 at 17:40:18

@author: jalcibar
"""
# %% imports
import tensorflow as tf
import tensorflow_probability as tfp
import seaborn as sns
from matplotlib import pyplot as plt
import numpy as np

tfd = tfp.distributions
tfpl = tfp.layers
print(f"TF version {tf.__version__}")
print(f"TFP version {tfp.__version__}")


# %% heldout prediction
def plot_heldout_prediction(input_vals, probs,
                            fname, n=10, title=''):
    """Save a PNG plot visualizing posterior uncertainty on heldout data.

  Args:
    input_vals: A `float`-like Numpy `array` of shape
      `[num_heldout] + IMAGE_SHAPE`, containing heldout input images.
    probs: A `float`-like Numpy array of shape `[num_monte_carlo,
      num_heldout, num_classes]` containing Monte Carlo samples of
      class probabilities for each heldout sample.
    fname: Python `str` filename to save the plot to.
    n: Python `int` number of datapoints to vizualize.
    title: Python `str` title for the plot.
  """
    pass
