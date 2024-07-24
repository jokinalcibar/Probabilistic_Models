#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/23/24 at 10:26:04

@author: jalcibar
"""
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

tfb = tfp.bijectors
tfd = tfp.distributions
psd_kernels = tfp.math.psd_kernels


class GP:
    def __init__(self, observation_index_points, params):
        super(GP, self).__init__()

        self.params = params
        self.observation_index_points = tf.convert_to_tensor(observation_index_points, dtype=tf.float64)

        # Define a kernel with trainable parameters using TransformedVariable for positivity constraint.

        amplitude = tfp.util.TransformedVariable(1.0, tfb.Softplus(), dtype=tf.float64, name='amplitude')
        length_scale = tfp.util.TransformedVariable(1.0, tfb.Softplus(), dtype=tf.float64, name='length_scale')
        self.kernel = psd_kernels.ExponentiatedQuadratic(amplitude, length_scale)

        self.observation_noise_variance = tfp.util.TransformedVariable(
            np.exp(-5), tfb.Softplus(), name='observation_noise_variance')

        self.gp = tfd.GaussianProcess(
            kernel=self.kernel,
            index_points=self.observation_index_points,
            observation_noise_variance=self.observation_noise_variance)

    def train_model(self, observations, check_path, history_path):
        observations = tf.convert_to_tensor(observations, dtype=tf.float64)

        optimizer = tf.optimizers.Adam(learning_rate=self.params["learning_rate"], beta_1=.5, beta_2=.99)

        # Training loop
        for i in range(self.params["epochs"]):
            with tf.GradientTape() as tape:
                loss = -self.gp.log_prob(observations)
            gradients = tape.gradient(loss, self.gp.trainable_variables)
            optimizer.apply_gradients(zip(gradients, self.gp.trainable_variables))

            if i % 10 == 0:
                print(f"Step {i}: NLL = {loss.numpy()}")

        print(f"Final NLL = {loss.numpy()}")

    def evaluate_model(self, index_points, observations):
        # Convert index_points and observations to tensors
        index_points = tf.convert_to_tensor(index_points, dtype=tf.float64)
        observations = tf.convert_to_tensor(observations, dtype=tf.float64)

        # Define the GaussianProcessRegressionModel
        gprm = tfd.GaussianProcessRegressionModel(
            kernel=self.kernel,
            index_points=index_points,
            observation_index_points=self.observation_index_points,
            observations=observations,
            observation_noise_variance=self.observation_noise_variance)

        # Compute the mean and covariance of the posterior predictive distribution
        y_mean, y_var = gprm.mean(), gprm.variance()
        y_std = np.sqrt(y_var)

        # Plotting
        plt.figure(figsize=(10, 6))
        plt.scatter(self.observation_index_points[:, 0], observations, color='blue', alpha=0.5, label='Observations')
        plt.plot(index_points[:, 0], y_mean.numpy(), color='red', label='Mean prediction')
        plt.fill_between(
            index_points[:, 0],
            tf.reshape(y_mean - 2 * y_std, shape=(-1,)).numpy(),
            tf.reshape(y_mean + 2 * y_std, shape=(-1,)).numpy(),
            alpha=0.2,
            color='red',
            label='95% confidence interval'
        )
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('Gaussian Process Regression with GPRM')
        plt.legend()
        plt.grid(True)
        plt.show()

        return {
            'Pred_mean': np.squeeze(y_mean),
            'Total_Unc': np.squeeze(y_std)
        }


# # %%
# import numpy as np
# import tensorflow as tf
# import tensorflow_probability as tfp
#
# tfd = tfp.distributions
# tfk = tfp.math.psd_kernels
#
# # Adjusted data generation with explicit type casting
# np.random.seed(42)
# X_train = np.random.uniform(-5, 5, 50).reshape(-1, 1).astype(np.float32)
# y_train = (np.sin(X_train).ravel() + np.random.normal(scale=0.5, size=X_train.shape[0])).astype(np.float32)
#
# # Define the kernel with trainable parameters
# amplitude = tfp.util.TransformedVariable(
#     initial_value=1.0,
#     bijector=tfp.bijectors.Softplus(),
#     name='amplitude'
# )
#
# length_scale = tfp.util.TransformedVariable(
#     initial_value=1.0,
#     bijector=tfp.bijectors.Softplus(),
#     name='length_scale'
# )
#
# kernel = tfk.ExponentiatedQuadratic(amplitude, length_scale)
#
# # Gaussian Process setup
# gp = tfd.GaussianProcess(
#     kernel=kernel,
#     index_points=X_train,
#     observation_noise_variance=0.1
# )
#
# # Define the optimizer and log-likelihood
# optimizer = tf.optimizers.Adam(learning_rate=0.01)
#
# @tf.function
# def optimize():
#     with tf.GradientTape() as tape:
#         loss = -gp.log_prob(y_train)
#     gradients = tape.gradient(loss, gp.trainable_variables)
#     optimizer.apply_gradients(zip(gradients, gp.trainable_variables))
#     return loss
#
# # Training loop
# for i in range(1000):
#     neg_log_likelihood = optimize()
#     if i % 100 == 0:
#         print(f"Step {i}: NLL = {neg_log_likelihood.numpy()}")
#
# # Making predictions with type casting
# X_test = np.linspace(-5, 5, 100).reshape(-1, 1).astype(np.float32)
# gp_pred = tfd.GaussianProcess(
#     kernel=kernel,
#     index_points=X_test,
#     observation_noise_variance=0.1
# )
#
# mean, variance = gp_pred.mean(), gp_pred.variance()
# std_dev = np.sqrt(variance)
#
# # %%
# import numpy as np
# import tensorflow as tf
# import tensorflow_probability as tfp
# import matplotlib.pyplot as plt
#
# tfd = tfp.distributions
# tfk = tfp.math.psd_kernels
#
# # Data preparation with explicit type casting
# np.random.seed(42)
# X_train = np.random.uniform(-5, 5, 50).reshape(-1, 1).astype(np.float32)
# y_train = (np.sin(X_train).ravel() + np.random.normal(scale=0.5, size=X_train.shape[0])).astype(np.float32)
#
# # Kernel definition with trainable parameters
# amplitude = tfp.util.TransformedVariable(1.0, bijector=tfp.bijectors.Softplus(), name='amplitude')
# length_scale = tfp.util.TransformedVariable(1.0, bijector=tfp.bijectors.Softplus(), name='length_scale')
# kernel = tfk.ExponentiatedQuadratic(amplitude, length_scale)
#
# # Gaussian Process Model
# gp = tfd.GaussianProcess(kernel=kernel, index_points=X_train, observation_noise_variance=0.1)
#
# # Optimizer setup
# optimizer = tf.optimizers.Adam(learning_rate=0.01)
#
# @tf.function
# def optimize():
#     with tf.GradientTape() as tape:
#         loss = -gp.log_prob(y_train)
#     gradients = tape.gradient(loss, gp.trainable_variables)
#     optimizer.apply_gradients(zip(gradients, gp.trainable_variables))
#     return loss
#
# # Model training
# for i in range(1000):
#     neg_log_likelihood = optimize()
#     if i % 100 == 0:
#         print(f"Step {i}: NLL = {neg_log_likelihood.numpy()}")
#
#
# # Predictive setup using GaussianProcessRegressionModel
# X_test = np.linspace(-5, 5, 100).reshape(-1, 1).astype(np.float32)
#
# gprm = tfd.GaussianProcessRegressionModel(
#     kernel=kernel,
#     index_points=X_test,
#     observation_index_points=X_train,
#     observations=y_train,
#     observation_noise_variance=0.1
# )
#
# mean, variance = gprm.mean(), gprm.variance()
# std_dev = np.sqrt(variance)
#
# # Plotting
# plt.figure(figsize=(10, 6))
# plt.scatter(X_train[:, 0], y_train, color='blue', alpha=0.5, label='Observations')
# plt.plot(X_test[:, 0], mean.numpy(), color='red', label='Mean prediction')
# plt.fill_between(
#     X_test[:, 0],
#     tf.reshape(mean - 2 * std_dev, shape=(-1,)).numpy(),
#     tf.reshape(mean + 2 * std_dev, shape=(-1,)).numpy(),
#     alpha=0.2,
#     color='red',
#     label='95% confidence interval'
# )
# plt.xlabel('X')
# plt.ylabel('Y')
# plt.title('Gaussian Process Regression with GPRM')
# plt.legend()
# plt.grid(True)
# plt.show()
#
