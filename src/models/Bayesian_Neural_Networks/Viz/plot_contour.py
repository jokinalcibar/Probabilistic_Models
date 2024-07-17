#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 4/1/24 at 17:31:05

@author: jalcibar
"""

# %% imports
import tensorflow as tf
import tensorflow_probability as tfp
from matplotlib import pyplot as plt
import seaborn as sns
import numpy as np

tfd = tfp.distributions
tfpl = tfp.layers
print(f"TF version {tf.__version__}")
print(f"TFP version {tfp.__version__}")

# %% plot 3D contour

# Mean and covariance for a 3-dimensional distribution
mu_3d = [0.0, 0.0, 0.0]  # Mean of the distribution
sigma_3d = [1.0, 2.0, 3.0]  # Standard deviations for the diagonal covariance matrix

# Define the distribution
normal_diag_3d = tfd.MultivariateNormalDiag(loc=mu_3d, scale_diag=sigma_3d)
# Choose a z-value for the 2D cross-section
z_value = 10.0

# Generate a grid of points for x and y
x_3d, y_3d = np.meshgrid(np.linspace(-5, 5, 100), np.linspace(-5, 5, 100))

# Create a 3D grid by repeating the z_value
z_3d = np.full_like(x_3d, z_value)

# Stack the grids to pass to the distribution
xyz_3d = np.stack((x_3d, y_3d, z_3d), axis=-1)

# Evaluate the PDF on the grid for the slice
pdf_3d = normal_diag_3d.prob(xyz_3d)

# Plot the PDF slice
plt.contourf(x_3d, y_3d, pdf_3d)
plt.colorbar()
plt.title(f'PDF of 2D Cross-Section of 3D Multivariate Normal Distribution at z={z_value}')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()
# %% plot dimensions
samples = normal_diag_3d.sample(10000)

num_dimensions = samples.shape[1]  # Get the number of dimensions
# Create a colormap
cmaps = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'Greys', 'Purples', 'Blues', 'Greens', 'Oranges', 'Reds',
         'YlOrBr', 'YlOrRd', 'OrRd', 'PuRd', 'RdPu', 'BuPu', 'GnBu', 'PuBu', 'YlGnBu', 'PuBuGn', 'BuGn', 'YlGn',
         'binary', 'gist_yarg', 'gist_gray', 'gray', 'bone', 'pink', 'spring', 'summer', 'autumn', 'winter', 'cool',
         'Wistia', 'hot', 'afmhot', 'gist_heat', 'copper', 'PiYG', 'PRGn', 'BrBG', 'PuOr', 'RdGy', 'RdBu', 'RdYlBu',
         'RdYlGn', 'Spectral', 'coolwarm', 'bwr', 'seismic', 'twilight', 'twilight_shifted', 'hsv', 'Pastel1',
         'Pastel2', 'Paired', 'Accent', 'Dark2', 'Set1', 'Set2', 'Set3', 'tab10', 'tab20', 'tab20b', 'tab20c', 'flag',
         'prism', 'ocean', 'gist_earth', 'terrain', 'gist_stern', 'gnuplot', 'gnuplot2', 'CMRmap', 'cubehelix', 'brg',
         'gist_rainbow', 'rainbow', 'jet', 'turbo', 'nipy_spectral', 'gist_ncar']

for cmap_name in cmaps:
    cmap = plt.get_cmap(cmap_name)
    # Generate a linear space and apply the colormap
    colors = cmap(np.linspace(0, 1, num_dimensions))

    # Plot the KDE for each dimension
    for i in range(num_dimensions):
        sns.kdeplot(samples[:, i].numpy(), color=colors[i], bw_adjust=0.5, label=f'Dim {i + 1}')

    plt.title('Density Estimates for Each Dimensions')
    plt.xlabel('Capacity')
    plt.ylabel('Probability Density')
    # plt.legend()
    plt.show()
