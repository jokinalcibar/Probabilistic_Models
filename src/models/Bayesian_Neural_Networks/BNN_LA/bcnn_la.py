#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/30/24 at 12:27:36

@author: jalcibar
"""
import pickle

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from keras.layers import Flatten, GlobalAveragePooling1D, Conv1D, Dense, Dropout
from keras.models import Sequential

import configs.config as cfg
from src.utils.file_processing import delete_all_files

tfd = tfp.distributions
tfpl = tfp.layers


class Laplace:
    def __init__(self, model, prior_precision=1.0, sigma_noise=1.0, last_layer=False):
        self.last_layer = last_layer
        self.prior_precision = prior_precision
        self.sigma_noise = sigma_noise
        self.model = model
        self.Hessian = None
        self.cov = None
        self.map_mean = None
        self.loss = None
        self.num_params = self.count_params()

    def count_params(self):
        if not self.last_layer:
            return sum([tf.size(param) for param in self.model.trainable_variables])
        else:
            return sum([tf.size(param) for param in self.model.layers[-1].trainable_variables])

    @tf.function
    def params_to_vector(self):
        if not self.last_layer:
            return tf.concat([tf.reshape(param, [-1]) for param in self.model.trainable_variables], axis=0)
        else:
            return tf.concat([tf.reshape(param, [-1]) for param in self.model.layers[-1].trainable_variables], axis=0)

    @tf.function
    def vector_to_params(self, param_vector):
        idx = 0
        if not self.last_layer:
            for param in self.model.trainable_variables:
                param_size = tf.size(param)
                param.assign(tf.reshape(param_vector[idx:idx + param_size], param.shape))
                idx += param_size
        else:
            for param in self.model.layers[-1].trainable_variables:
                param_size = tf.size(param)
                param.assign(tf.reshape(param_vector[idx:idx + param_size], param.shape))
                idx += param_size

    @tf.function
    def jacobian_params(self, X):
        with tf.GradientTape() as tape:
            dist = self.model(X)
            output = tf.concat([dist.loc, dist.scale], axis=-1)
        jacobian = tape.jacobian(output, self.model.trainable_variables)
        jacobian = [tf.reshape(j, [tf.shape(output)[0], -1]) for j in jacobian]
        jacobian = tf.concat(jacobian, axis=1)
        return jacobian, output


    @tf.function
    def hessian(self, X, y):
        with tf.GradientTape() as tape2:
            with tf.GradientTape() as tape1:
                dist = self.model(X)
                # Convert y to the same dtype as dist.loc
                y = tf.cast(y, dist.loc.dtype)
                loss = -tf.reduce_sum(dist.log_prob(y))
            grads = tape1.gradient(loss, self.model.trainable_variables)
            grads = tf.concat([tf.reshape(g, [-1]) for g in grads], axis=0)
        hess = tape2.jacobian(grads, self.model.trainable_variables)
        hess = tf.concat([tf.reshape(h, [self.num_params, -1]) for h in hess], axis=1)
        return hess

    def compute_mean_and_cov(self, train_dataset):
        precision = tf.eye(self.num_params, dtype=tf.float32) * self.prior_precision
        self.loss = tf.constant(0.0, dtype=tf.float32)

        for X, y in train_dataset:
            hess = self.hessian(X, y)
            precision += hess
            dist = self.model(X)
            # Convert y to the same dtype as dist.loc
            y = tf.cast(y, dist.loc.dtype)
            self.loss += -tf.reduce_sum(dist.log_prob(y))

        self.map_mean = self.params_to_vector()
        self.Hessian = precision  # This is the Hessian
        self.cov = tf.linalg.inv(precision)  # This is the inverse of Hessian or covariance matrix

    @tf.function
    def linear_sampling(self, X, num_samples=100):
        """
        Perform linear sampling for Laplace Approximation predictions.

        :param X: Input data for prediction.
                  Shape: (n_samples, n_features)
                  Type: tf.Tensor
        :param num_samples: Number of Monte Carlo samples to draw for prediction.
                            Default is 100.
                            Type: int
        :return: A tuple containing:
                 - preds_mean: Predictions for the mean of each sample.
                               Shape: (num_samples, n_samples)
                               Type: tf.Tensor
                 - preds_scale: Predictions for the scale of each sample.
                                Shape: (num_samples, n_samples)
                                Type: tf.Tensor
                 - model_map: MAP estimate predictions.
                              Shape: (n_samples, 2)
                              Type: tf.Tensor

        This method implements the linear sampling technique for making predictions
        using Laplace Approximation. It linearizes the model around the MAP estimate
        and samples from the approximate posterior distribution to generate predictions.

        Methodology:
        1. Obtain the MAP estimate of model parameters (theta_map).
        2. Compute the Jacobian of the model output with respect to parameters.
        3. Linearize the model around the MAP estimate.
        4. Sample from the approximate posterior using the reparameterization trick.
        5. Generate predictions using the linearized model and sampled parameters.

        Note:
        - The covariance matrix (self.cov) should be precomputed in compute_mean_and_cov.
        """
        # 1. Obtain the MAP estimate of model parameters (theta_map).
        theta_map = self.params_to_vector()

        # 2. Compute the Jacobian of the model output with respect to parameters.
        jac, model_map = self.jacobian_params(X)


        # Split the Jacobian into two parts: one for mean, one for scale
        jac_mean, jac_scale = tf.split(jac, 2, axis=1)

        # Compute offsets for mean and scale separately
        offset_mean = model_map[:, 0:1] - tf.matmul(jac_mean, tf.expand_dims(theta_map, -1))
        offset_scale = model_map[:, 1:2] - tf.matmul(jac_scale, tf.expand_dims(theta_map, -1))

        # Reparameterization trick
        covs = tf.matmul(self.cov, tf.random.normal([self.num_params, num_samples]))
        theta_samples = theta_map + tf.transpose(covs)  # num_samples x num_params

        # Compute predictions for mean and scale
        preds_mean = offset_mean + tf.matmul(jac_mean, tf.expand_dims(theta_samples, -1))
        preds_scale = offset_scale + tf.matmul(jac_scale, tf.expand_dims(theta_samples, -1))

        # Reshape and apply activation to scale
        preds_mean = tf.transpose(tf.squeeze(preds_mean, axis=-1))
        preds_scale = tf.transpose(tf.squeeze(preds_scale, axis=-1))
        preds_scale = 1e-3 + tf.math.softplus(0.05 * preds_scale)

        return preds_mean, preds_scale, model_map

    def predict(self, X, sampling_method="linear", num_samples=10000):
        """
        Perform predictions using the Laplace approximation.

        :param X: Input data for prediction.
                  Shape: (n_samples, n_features)
                  Type: tf.Tensor
        :param sampling_method: Method used for sampling. Currently only "linear" is supported.
                                Type: str
        :param num_samples: Number of Monte Carlo samples to draw for prediction.
                            Default is 10000.
                            Type: int
        :return: A tuple containing:
                 - preds_mean: Mean of the predictions for each sample.
                               Shape: (num_samples, n_samples)
                               Type: tf.Tensor
                 - preds_scale: Scale (standard deviation) of the predictions for each sample.
                                Shape: (num_samples, n_samples)
                                Type: tf.Tensor
                 - preds_map: MAP estimate predictions.
                              Shape: (n_samples, 2)
                              Type: tf.Tensor

        This method generates predictions using the specified sampling method,
        taking into account both epistemic and aleatoric uncertainty.
        """
        if sampling_method == "linear":
            preds_mean, preds_scale, preds_map = self.linear_sampling(X, num_samples)
        else:
            raise ValueError(f"Unsupported sampling method: {sampling_method}")

        return preds_mean, preds_scale, preds_map


class CNN_LA:
    def __init__(self, X_train, params):
        super(CNN_LA, self).__init__()

        self.LA = None
        self.input_shape = X_train.shape[1:]
        self.params = params
        self.history = None

        self.model = Sequential([
            Conv1D(
                input_shape=self.input_shape,
                filters=params["filter_1D"],
                kernel_size=params["Kernel_size_1D"],
                activation=params["activation"]
            ),
            # MaxPooling1D(pool_size=4),
            Dropout(rate=params["Dropout_1D"]),
            GlobalAveragePooling1D(),
            Flatten(),
            Dense(
                units=params["FC_layer1"],
                activation=params["activation"]
            ),
            Dropout(rate=params["Dropout_1D"]),
            Dense(
                units=params["FC_layer2"],
                activation=params["activation"]
            ),
            # Dropout(rate=params["Dropout_2D"]),
            Dense(
                units=2,
                activation=None
            ),
            tfpl.DistributionLambda(lambda t: tfd.Normal(
                loc=t[..., :1],
                scale=1e-3 + tf.math.softplus(0.05 * t[..., 1:])
            ))
        ])
        negloglik = lambda y, rv_y: -rv_y.log_prob(y)
        self.model.compile(optimizer=tf.optimizers.Adam(learning_rate=self.params["learning_rate"]), loss=negloglik)

    def get_model(self):
        return self.model

    def train_model(self, X_train, Y_train, check_path, history_path):
        delete_all_files(cfg.ckpt_path)
        delete_all_files(cfg.his_path)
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
        print('** Fiting model for {} epochs **'.format(self.params["epochs"]))
        self.history = self.model.fit(
            X_train,
            Y_train,
            batch_size=self.params["batch_size"],
            epochs=self.params["epochs"],
            callbacks=callbacks,
            validation_split=0.2,
            verbose=True)

        self.LA = Laplace(model=self.model, last_layer=False)
        # Compute mean and covariance
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, Y_train)).batch(self.params["batch_size"])
        self.LA.compute_mean_and_cov(train_dataset=train_dataset)

        print('** Final loss model: {} **'.format(np.min(self.history.history['loss'])))
        self.model.load_weights(check_path)
        # print('Model Weights:', self.model.get_weights())

        # Save training history
        print("Saving History")
        with open(history_path, 'wb') as file_pi:
            pickle.dump(self.history.history, file_pi)

        return self.history.history

    def evaluate_model(self, x_test, num_samples=100):
        # Make predictions
        preds_mean, preds_scale, preds_map = self.LA.predict(x_test, num_samples=num_samples)

        # Compute statistics
        prediction_mean = tf.reduce_mean(preds_mean, axis=1)
        epistemic_variance = tf.math.reduce_variance(preds_mean, axis=1)
        aleatoric_variance = tf.reduce_mean(tf.square(preds_scale), axis=1)

        # Total uncertainty (law of total variance)
        total_variance = epistemic_variance + aleatoric_variance

        return {
            'Pred_mean': np.squeeze(prediction_mean),
            'Epistemic': np.squeeze(np.sqrt(epistemic_variance)),
            'Aleatoric': np.squeeze(np.sqrt(aleatoric_variance)),
            'Total_Unc': np.squeeze(np.sqrt(total_variance))
        }
