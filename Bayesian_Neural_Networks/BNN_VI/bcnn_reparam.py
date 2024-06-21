#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 4/1/24 at 16:51:57

@author: jalcibar
"""
# %% imports
import tensorflow as tf
import tensorflow_probability as tfp
from keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, GlobalAveragePooling1D, Flatten
from keras.models import Sequential
from matplotlib import pyplot as plt
import os
import pickle


import numpy as np

tfd = tfp.distributions
tfpl = tfp.layers
print(f"TF version {tf.__version__}")
print(f"TFP version {tfp.__version__}")


class BayesianCNN_TF:
    def __init__(self, input_shape, params, divergence_fn):
        super(BayesianCNN_TF, self).__init__()

        self.params = params

        def custom_normal_prior(dtype, shape, name, trainable, add_variable_fn):
            distribution = tfd.Normal(loc=0.1 * tf.ones(shape, dtype),
                                      scale=1.5 * tf.ones(shape, dtype))
            batch_ndims = tf.size(distribution.batch_shape_tensor())

            distribution = tfd.Independent(distribution,
                                           reinterpreted_batch_ndims=batch_ndims)
            return distribution

        def laplace_prior(dtype, shape, name, trainable, add_variable_fn):
            distribution = tfd.Laplace(loc=tf.zeros(shape, dtype),
                                       scale=tf.ones(shape, dtype))
            batch_ndims = tf.size(distribution.batch_shape_tensor())

            distribution = tfd.Independent(distribution,
                                           reinterpreted_batch_ndims=batch_ndims)
            return distribution

        self.model = Sequential([
            tfpl.Convolution1DReparameterization(
                input_shape=input_shape, filters=params["filter_1D"],
                kernel_size=params["Kernel_size_1D"], activation='relu',
                kernel_prior_fn=tfpl.default_multivariate_normal_fn,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=divergence_fn,
                bias_prior_fn=tfpl.default_multivariate_normal_fn,
                bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                bias_divergence_fn=divergence_fn,
            ),
            tfpl.Convolution1DReparameterization(
                filters=params["filter_2D"],
                kernel_size=params["Kernel_size_2D"], activation='relu',
                kernel_prior_fn=tfpl.default_multivariate_normal_fn,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=divergence_fn,
                bias_prior_fn=tfpl.default_multivariate_normal_fn,
                bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                bias_divergence_fn=divergence_fn,
            ),
            # Dropout(rate=params["Dropout_1D"]),
            GlobalAveragePooling1D(),
            Flatten(),
            tfpl.DenseReparameterization(
                units=params["FC_layer1"],  # Outputting mean and variance
                activation=None,
                kernel_prior_fn=custom_normal_prior,
                # kernel_prior_fn=laplace_prior,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=divergence_fn,
                bias_prior_fn=custom_normal_prior,
                # bias_prior_fn=laplace_prior,
                bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                bias_divergence_fn=divergence_fn,
            ),
            tfpl.DenseReparameterization(
                units=2,  # Outputting mean and variance
                activation=None,
                kernel_prior_fn=custom_normal_prior,
                # kernel_prior_fn=laplace_prior,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=divergence_fn,
                bias_prior_fn=custom_normal_prior,
                # bias_prior_fn=laplace_prior,
                bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                bias_divergence_fn=divergence_fn,
            ),
            tfpl.DistributionLambda(lambda t: tfd.Normal(
                loc=t[..., :1],
                scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])
            ))

        ])

        negloglik = lambda y, rv_y: -rv_y.log_prob(y)
        self.model.compile(optimizer=tf.optimizers.Adam(learning_rate=self.params["learning_rate"]), loss=negloglik)

    def train_model(self, X_train, Y_train, check_path, history_path, loss=None):
        model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=check_path,
            save_weights_only=True,
            monitor='loss',
            mode='min',
            verbose=1,
            save_best_only=True)

        reduce_lr_on_plateau = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='loss',
            factor=0.5,
            min_lr=1e-5,
            patience=200,
            min_delta=1e-9,
            verbose=1,
            mode='min')

        early_stopping_callback = tf.keras.callbacks.EarlyStopping(
            monitor='loss',
            patience=1500,  # Number of epochs with no improvement after which training will be stopped
            verbose=1,
            mode='min',
            min_delta=1e-9,  # Minimum change to qualify as an improvement
            restore_best_weights=True)

        callbacks = [reduce_lr_on_plateau, model_checkpoint_callback, early_stopping_callback]
        self.model.summary()

        print('')
        print('** Fiting models for {} epochs **'.format(self.params["epochs"]))
        self.history = self.model.fit(
            X_train,
            Y_train,
            batch_size=self.params["batch_size"],
            epochs=self.params["epochs"],
            callbacks=callbacks,
            validation_split=0.2,
            verbose=True)

        print('** Final loss models: {} **'.format(np.min(self.history.history['loss'])))
        self.model.load_weights(check_path)
        # print('Model Weights:', self.models.get_weights())

        # Save training history
        print("Saving History")
        with open(history_path, 'wb') as file_pi:
            pickle.dump(self.history.history, file_pi)


        return self.history.history


