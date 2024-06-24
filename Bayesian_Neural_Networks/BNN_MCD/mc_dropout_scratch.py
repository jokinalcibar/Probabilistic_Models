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

# %% Create training and evaluation datasets
FEATURE_NAMES = [
    "fixed acidity", "volatile acidity", "citric acid",
    "residual sugar", "chlorides", "free sulfur dioxide",
    "total sulfur dioxide", "density", "pH",
    "sulphates", "alcohol",
]


def process_data(x, y):
    x_transform = tf.stack([tf.cast(x[f], tf.float32) for f in FEATURE_NAMES], 0)
    return x_transform, tf.cast(y, tf.float32)  # cast y (integer) as a float


def get_train_and_test_splits(train_size, batch_size=1):
    dataset = (
        tfds.load(name="wine_quality", as_supervised=True, split="train")
        .map(process_data)
        .cache()
    )
    # We shuffle with a buffer the same size as the dataset.
    train_dataset = dataset.take(train_size).shuffle(buffer_size=train_size).batch(batch_size)
    test_dataset = dataset.skip(train_size).batch(batch_size)

    return train_dataset, test_dataset


dataset_size = 4898
batch_size = 256
train_size = int(dataset_size * 0.85)
M = int(train_size / batch_size)
train_dataset, test_dataset = get_train_and_test_splits(train_size, batch_size)


# %%

def create_mcdropout_model(input_dim, hidden_dim, p):
    inputs = tf.keras.layers.Input(shape=(input_dim,))

    # Create a hidden layer with deterministic weights using the Dense layer.
    features = tf.keras.layers.Dense(hidden_dim, activation="sigmoid")(inputs)
    features = tf.keras.layers.Dropout(p)(features, training=True)
    # The output is deterministic: a single point estimate.
    outputs = tf.keras.layers.Dense(units=1)(features)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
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


def compute_predictions(model, iterations=100):
    predicted = []
    for _ in range(iterations):
        predicted.append(model(examples).numpy())
    predicted = np.concatenate(predicted, axis=1)
    return predicted


def display_predictions(predictions, targets):
    prediction_mean = np.mean(predictions, axis=1).tolist()
    prediction_min = np.min(predictions, axis=1).tolist()
    prediction_max = np.max(predictions, axis=1).tolist()
    prediction_range = (np.max(predictions, axis=1) - np.min(predictions, axis=1)).tolist()

    for idx in range(samples):
        print(
            f"Predictions mean: {round(prediction_mean[idx], 2)}, "
            f"min: {round(prediction_min[idx], 2)}, "
            f"max: {round(prediction_max[idx], 2)}, "
            f"range: {round(prediction_range[idx], 2)} - "
            f"Actual: {targets[idx]}"
        )


predictions = compute_predictions(mc_model)
display_predictions(predictions, targets)

# %% Boxplot
plt.boxplot(predictions[:10].T)
plt.plot(range(1, 11), targets[:10], 'r.', alpha=0.8)
plt.show()
