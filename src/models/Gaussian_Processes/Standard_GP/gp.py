#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/23/24 at 10:26:04

@author: jalcibar
"""
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

import configs.config as cfg
from src.utils.file_processing import delete_all_files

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

        self.observation_noise_variance = tfp.util.TransformedVariable(np.exp(-5), tfb.Softplus(),
                                                                       name='observation_noise_variance')

        self.gp = tfd.GaussianProcess(
            kernel=self.kernel,
            index_points=self.observation_index_points,  # X_train
            observation_noise_variance=self.observation_noise_variance)

    def train_model(self, observations, check_path):
        delete_all_files(cfg.ckpt_path)
        delete_all_files(cfg.his_path)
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

        # Assuming `gp` is an instance of your GP class
        checkpoint = tf.train.Checkpoint(model=self.gp)
        checkpoint.save(check_path)

    def evaluate_model(self, index_points, observations):
        # Convert index_points and observations to tensors
        index_points = tf.convert_to_tensor(index_points, dtype=tf.float64)
        observations = tf.convert_to_tensor(observations, dtype=tf.float64)

        # Define the GaussianProcessRegressionModel
        gprm = tfd.GaussianProcessRegressionModel(
            kernel=self.kernel,
            index_points=index_points,  # X_test
            observation_index_points=self.observation_index_points,  # X_train
            observations=observations,  # y_train
            observation_noise_variance=self.observation_noise_variance)

        # Compute the mean and covariance of the posterior predictive distribution
        y_mean, y_var = gprm.mean(), gprm.variance()
        y_std = np.sqrt(y_var)

        return {
            'Pred_mean': np.squeeze(y_mean),
            'Total_Unc': np.squeeze(y_std)
        }
