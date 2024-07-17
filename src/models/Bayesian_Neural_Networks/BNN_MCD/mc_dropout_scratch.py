#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 6/24/24 at 10:43:30

@author: jalcibar
"""

import matplotlib.pyplot as plt
import numpy as np
# %% imports
import tensorflow as tf
import tensorflow_datasets as tfds
import pandas as pd

# %% Create training and evaluation datasets
dataset = pd.read_csv(dataset_path)


# %% Create a NN

def create_mcdropout_model(input_dim, hidden_dim, p):
    model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(input_dim,)),
        tf.keras.layers.Dense(hidden_dim, activation="sigmoid"),
        tf.keras.layers.Dropout(p),
        tf.keras.layers.Dense(units=1)
    ])
    return model


# %% create model
mc_model = create_mcdropout_model(11, 32, 0.5)

# %% Compile
num_epochs = 500
learning_rate = 0.001
mse_loss = tf.keras.losses.MeanSquaredError()
mc_model.compile(
    optimizer=tf.keras.optimizers.RMSprop(learning_rate=learning_rate),
    loss=mse_loss,
    metrics=[tf.keras.metrics.RootMeanSquaredError()],
)
# %% Train
mc_model.fit(train_dataset, epochs=num_epochs, validation_data=test_dataset)
_, rmse = mc_model.evaluate(train_dataset, verbose=0)
print(f"Train RMSE: {round(rmse, 3)}")

_, rmse = mc_model.evaluate(test_dataset, verbose=0)
print(f"Test RMSE: {round(rmse, 3)}")

# %% Evaluate
samples = 10
examples, targets = list(test_dataset.unbatch().shuffle(batch_size * 10).batch(samples))[0]


def compute_predictions_with_uncertainty(model, examples, iterations=100):
    predictions = []
    for _ in range(iterations):
        predictions.append(model(examples, training=True).numpy())
    predictions = np.concatenate(predictions, axis=1)

    prediction_mean = np.mean(predictions, axis=1)
    prediction_std = np.std(predictions, axis=1)

    return predictions, prediction_mean, prediction_std


def display_predictions(prediction_mean, prediction_std, targets):
    for idx in range(samples):
        print(
            f"Prediction: {prediction_mean[idx]:.2f} ± {prediction_std[idx]:.2f} - "
            f"Actual: {targets[idx].numpy():.2f}"
        )


predictions, prediction_mean, prediction_std = compute_predictions_with_uncertainty(mc_model, examples)
display_predictions(prediction_mean, prediction_std, targets)

# %% Boxplot
plt.figure(figsize=(12, 6))
plt.boxplot(predictions.T)
plt.plot(range(1, samples + 1), targets, 'r.', alpha=0.8)
plt.title('Predictions with Uncertainty')
plt.xlabel('Sample')
plt.ylabel('Prediction')
plt.show()


# %% Prediction Boundaries Visualization
def plot_prediction_boundaries(feature_index1, feature_index2):
    # Generate a grid of points
    x1 = np.linspace(0, 1, 100)
    x2 = np.linspace(0, 1, 100)
    X1, X2 = np.meshgrid(x1, x2)

    # Create input data for the model
    X = np.zeros((10000, 11))
    X[:, feature_index1] = X1.ravel()
    X[:, feature_index2] = X2.ravel()

    # Plot the results
    plt.figure(figsize=(12, 5))

    plt.subplot(121)
    plt.contourf(X1, X2, prediction_mean.reshape(100, 100), levels=20, cmap='viridis')
    plt.colorbar(label='Prediction')
    plt.xlabel(FEATURE_NAMES[feature_index1])
    plt.ylabel(FEATURE_NAMES[feature_index2])
    plt.title('Prediction Mean')

    plt.subplot(122)
    plt.contourf(X1, X2, prediction_std.reshape(100, 100), levels=20, cmap='viridis')
    plt.colorbar(label='Uncertainty')
    plt.xlabel(FEATURE_NAMES[feature_index1])
    plt.ylabel(FEATURE_NAMES[feature_index2])
    plt.title('Prediction Uncertainty')

    plt.tight_layout()
    plt.show()


# Plot prediction boundaries for two selected features
plot_prediction_boundaries(0, 10)  # Using 'fixed acidity' and 'alcohol' features
