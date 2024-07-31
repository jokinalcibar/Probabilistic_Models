#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/29/24 at 18:14:05

@author: jalcibar
"""

import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np
import matplotlib.pyplot as plt

tfd = tfp.distributions
tfpl = tfp.layers


# Define the model architecture for regression
def create_model(input_shape, params):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(
            input_shape=input_shape,
            filters=params["filter_1D"],
            kernel_size=params["Kernel_size_1D"],
            activation=params["activation"]
        ),
        tf.keras.layers.Dropout(rate=params["Dropout_1D"]),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(
            units=params["FC_layer1"],
            activation=params["activation"]
        ),
        tf.keras.layers.Dense(
            units=2,
            activation=None
        ),
        tfpl.DistributionLambda(lambda t: tfd.Normal(
            loc=t[..., :1],
            scale=1e-3 + tf.math.softplus(0.05 * t[..., 1:])
        ))
    ])
    return model


# Define the negative log-likelihood loss
def negative_log_likelihood(y, rv_y):
    return -rv_y.log_prob(y)


# Train the model
def train_model(model, x_train, y_train, params, epochs=100, batch_size=32):
    optimizer = tf.optimizers.Adam(learning_rate=params["learning_rate"])
    model.compile(optimizer=optimizer, loss=negative_log_likelihood)

    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    return history


# Compute the Hessian
def compute_hessian(model, x_train, y_train):
    with tf.GradientTape() as tape2:
        with tf.GradientTape() as tape1:
            y_pred = model(x_train)
            loss = tf.reduce_mean(negative_log_likelihood(y_train, y_pred))
        grads = tape1.gradient(loss, model.trainable_variables)
        grads = tf.concat([tf.reshape(g, [-1]) for g in grads], axis=0)
    hessian = tape2.jacobian(grads, model.trainable_variables)
    hessian = tf.concat([tf.reshape(h, [h.shape[0], -1]) for h in hessian], axis=1)
    return hessian


# Perform Laplace approximation
# def laplace_approximation(model, x_train, y_train):
#     # Compute the MAP estimate (already done during training)
#     map_estimate = [v.numpy() for v in model.trainable_variables]
#
#     # Compute the Hessian at the MAP estimate
#     hessian = compute_hessian(model, x_train, y_train)
#
#     # Regularize the Hessian to avoid singularity
#     reg_factor = 1e-4  # Small regularization factor
#     hessian += reg_factor * tf.eye(int(hessian.shape[0]))
#
#     # Compute the covariance matrix (inverse of the regularized Hessian)
#     covariance = tf.linalg.inv(hessian)
#
#     # # Compute the covariance matrix (inverse of the Hessian)
#     # covariance = tf.linalg.inv(hessian)
#
#     # Create a multivariate normal distribution
#     num_params = sum(v.size for v in map_estimate)
#     mvn = tfp.distributions.MultivariateNormalFullCovariance(
#         loc=tf.concat([tf.reshape(v, [-1]) for v in map_estimate], axis=0),
#         covariance_matrix=covariance
#     )
#
#     return mvn

def laplace_approximation(model, x_train, y_train):
    # Compute the MAP estimate
    map_estimate = [v.numpy() for v in model.trainable_variables]

    # Compute the Hessian at the MAP estimate
    hessian = compute_hessian(model, x_train, y_train)

    # # Regularize the Hessian to ensure it's positive definite
    reg_factor = 5e-1  # Adjust this factor based on eigenvalue analysis if necessary
    hessian += reg_factor * tf.eye(int(hessian.shape[0]))

    eigenvalues = tf.linalg.eigvalsh(hessian)

    # Use Cholesky decomposition to form the scale matrix for the multivariate normal
    try:
        chol = tf.linalg.cholesky(hessian)
    except tf.errors.InvalidArgumentError:
        # If Cholesky decomposition fails, add more regularization and retry
        hessian += 10 * reg_factor * tf.eye(int(hessian.shape[0]))
        chol = tf.linalg.cholesky(hessian)

    # Create a multivariate normal distribution using the Cholesky decomposition
    num_params = sum(v.size for v in map_estimate)
    mvn = tfp.distributions.MultivariateNormalTriL(
        loc=tf.concat([tf.reshape(v, [-1]) for v in map_estimate], axis=0),
        scale_tril=chol
    )
    return mvn

# Use the Laplace approximation for predictions
def predict_with_uncertainty(model, mvn, x_test, num_samples=1000):
    # Sample from the approximate posterior
    samples = mvn.sample(num_samples)

    # Reshape the samples to match the model's parameter shapes
    param_shapes = [v.shape for v in model.trainable_variables]
    sample_params = []
    start = 0
    for shape in param_shapes:
        size = tf.reduce_prod(shape)
        sample_params.append(tf.reshape(samples[:, start:start + size], [-1, *shape]))
        start += size

    # Make predictions for each sample
    all_preds = []
    for i in range(num_samples):
        # Set the model parameters to the current sample
        for var, sample in zip(model.trainable_variables, sample_params):
            var.assign(sample[i])

        # Make predictions
        preds = model(x_test)
        all_preds.append(preds.mean())

    # Compute mean and variance of predictions
    mean_preds = tf.reduce_mean(all_preds, axis=0)
    var_preds = tf.math.reduce_variance(all_preds, axis=0)

    return mean_preds, var_preds


# Main execution
if __name__ == "__main__":
    # Generate some dummy data for regression
    np.random.seed(0)
    num_samples = 1000
    sequence_length = 50
    num_features = 1
    x_train = np.random.normal(0, 1, (num_samples, sequence_length, num_features))
    y_train = np.sum(x_train, axis=1) + np.random.normal(0, 0.1, (num_samples, 1))

    x_test = np.random.normal(0, 1, (100, sequence_length, num_features))

    # Convert to TensorFlow tensors
    x_train = tf.convert_to_tensor(x_train, dtype=tf.float32)
    y_train = tf.convert_to_tensor(y_train, dtype=tf.float32)
    x_test = tf.convert_to_tensor(x_test, dtype=tf.float32)

    # Define model parameters
    params = {
        "filter_1D": 8,
        "Kernel_size_1D": 3,
        "activation": "relu",
        "Dropout_1D": 0.2,
        "FC_layer1": 8,
        "FC_layer2": 16,
        "learning_rate": 0.001
    }

    # Create and train the model
    model = create_model((sequence_length, num_features), params)
    history = train_model(model, x_train, y_train, params, epochs=100)

    # Perform Laplace approximation
    mvn = laplace_approximation(model, x_train, y_train)

    # Make predictions with uncertainty
    mean_preds, var_preds = predict_with_uncertainty(model, mvn, x_test)

    # Print some results
    print("Sample predictions:")
    for i in range(5):
        print(
            f"Input sum: {np.sum(x_test[i]):.2f}, Predicted: {mean_preds[i].numpy()[0]:.2f} ± {np.sqrt(var_preds[i].numpy()[0]):.2f}")

    mean_preds = mean_preds[:, 0]  # Flatten to shape (100,)
    var_preds = var_preds[:, 0]  # Flatten to shape (100,)

    # Calculate the standard deviation (sqrt of variance) for error bars
    std_dev_preds = np.sqrt(var_preds)

    # Plot the results with error bars representing the 95% confidence interval (approximately 2 standard deviations)
    plt.figure(figsize=(10, 6))
    plt.scatter(np.sum(x_train, axis=1), y_train[:, 0], alpha=0.3,
                label='Training data')  # Ensure y_train is also correctly shaped
    plt.scatter(np.sum(x_test, axis=1), mean_preds, color='r', label='Mean prediction')
    plt.errorbar(np.sum(x_test, axis=1), mean_preds, yerr=2 * std_dev_preds, fmt='none', color='r', alpha=0.3,
                 label='95% Confidence interval')
    plt.xlabel('Sum of input sequence')
    plt.ylabel('Target value')
    plt.title('Regression with Laplace Approximation')
    plt.legend()
    plt.show()

    # Plot training history
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.show()