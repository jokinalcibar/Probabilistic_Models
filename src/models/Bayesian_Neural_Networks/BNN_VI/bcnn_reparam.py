#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 4/1/24 at 16:51:57

@author: jalcibar
"""
import pickle

import numpy as np
# %% imports
import tensorflow as tf
import tensorflow_probability as tfp
from keras.layers import GlobalAveragePooling1D, Flatten
from keras.models import Sequential

import configs.config as cfg
from src.utils.file_processing import delete_all_files

tfd = tfp.distributions
tfpl = tfp.layers
print(f"TF version {tf.__version__}")
print(f"TFP version {tfp.__version__}")


class BCNN_VI_LRT:
    def __init__(self, X_train, params):
        super(BCNN_VI_LRT, self).__init__()

        self.input_shape = X_train.shape[1:]
        self.params = params
        self.history = None

        # self.divergence_fn = lambda q, p, q_tensor: \
        #     tf.reduce_mean(q.log_prob(q_tensor) - p.log_prob(q_tensor)) / X_train.shape[0]
        kl_divergence_fn = lambda q, p, _: tfd.kl_divergence(q, p) / X_train.shape[0]

        def custom_normal_prior(dtype, shape, name, trainable, add_variable_fn):
            distribution = tfd.Normal(loc=0.1 * tf.ones(shape, dtype),
                                      scale=1.5 * tf.ones(shape, dtype))
            batch_ndims = tf.size(distribution.batch_shape_tensor())

            distribution = tfd.Independent(distribution,
                                           reinterpreted_batch_ndims=batch_ndims)
            return distribution

        def normal_prior(dtype, shape, name, trainable, add_variable_fn):
            distribution = tfd.Normal(loc=tf.zeros(shape, dtype),
                                      scale=tf.ones(shape, dtype))
            batch_ndims = tf.size(distribution.batch_shape_tensor())
            return tfd.Independent(distribution,
                                   reinterpreted_batch_ndims=batch_ndims)

        def student_t_prior(dtype, shape, name, trainable, add_variable_fn):
            distribution = tfd.StudentT(df=3.0,
                                        loc=tf.zeros(shape, dtype),
                                        scale=tf.ones(shape, dtype))
            batch_ndims = tf.size(distribution.batch_shape_tensor())
            return tfd.Independent(distribution,
                                   reinterpreted_batch_ndims=batch_ndims)

        def cauchy_prior(dtype, shape, name, trainable, add_variable_fn):
            distribution = tfd.Cauchy(loc=tf.zeros(shape, dtype),
                                      scale=tf.ones(shape, dtype))
            batch_ndims = tf.size(distribution.batch_shape_tensor())
            return tfd.Independent(distribution,
                                   reinterpreted_batch_ndims=batch_ndims)

        def horseshoe_prior(dtype, shape, name, trainable, add_variable_fn):
            half_cauchy = tfd.HalfCauchy(loc=0., scale=1.)
            tau = half_cauchy.sample(shape)
            distribution = tfd.Normal(loc=tf.zeros(shape, dtype),
                                      scale=tau)
            batch_ndims = tf.size(distribution.batch_shape_tensor())
            return tfd.Independent(distribution,
                                   reinterpreted_batch_ndims=batch_ndims)

        def laplace_prior(dtype, shape, name, trainable, add_variable_fn):
            distribution = tfd.Laplace(loc=tf.zeros(shape, dtype),
                                       scale=tf.ones(shape, dtype))
            batch_ndims = tf.size(distribution.batch_shape_tensor())
            return tfd.Independent(distribution,
                                   reinterpreted_batch_ndims=batch_ndims)

        self.model = Sequential([
            tfpl.Convolution1DReparameterization(
                input_shape=self.input_shape, filters=params["filter_1D"],
                kernel_size=params["Kernel_size_1D"], activation=params["activation"],
                kernel_prior_fn=tfpl.default_multivariate_normal_fn,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=kl_divergence_fn,
                bias_prior_fn=tfpl.default_multivariate_normal_fn,
                bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                bias_divergence_fn=kl_divergence_fn,
            ),
            GlobalAveragePooling1D(),
            Flatten(),
            tfpl.DenseReparameterization(
                units=params["FC_layer1"],  # Outputting mean and variance
                activation=params["activation"],
                kernel_prior_fn=tfpl.default_multivariate_normal_fn,
                # kernel_prior_fn=laplace_prior,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=kl_divergence_fn,
                bias_prior_fn=tfpl.default_multivariate_normal_fn,
                # bias_prior_fn=laplace_prior,
                bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                bias_divergence_fn=kl_divergence_fn,
            ),
            # Dropout(rate=params["Dropout_2D"]),
            # tfpl.DenseReparameterization(
            #     units=params["FC_layer2"],  # Outputting mean and variance
            #     activation=params["activation"],
            #     kernel_prior_fn=custom_normal_prior,
            #     # kernel_prior_fn=laplace_prior,
            #     kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
            #     kernel_divergence_fn=self.divergence_fn,
            #     bias_prior_fn=custom_normal_prior,
            #     # bias_prior_fn=laplace_prior,
            #     bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
            #     bias_divergence_fn=self.divergence_fn,
            # ),
            tfpl.DenseReparameterization(
                units=2,  # Outputting mean and variance
                activation=None,
                kernel_prior_fn=tfpl.default_multivariate_normal_fn,
                # kernel_prior_fn=laplace_prior,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=kl_divergence_fn,
                bias_prior_fn=tfpl.default_multivariate_normal_fn,
                # bias_prior_fn=laplace_prior,
                bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                bias_divergence_fn=kl_divergence_fn,
            ),
            tfpl.DistributionLambda(lambda t: tfd.Normal(
                loc=t[..., :1],
                scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])
            ))

        ])

        negloglik = lambda y, rv_y: -rv_y.log_prob(y)
        self.model.compile(optimizer=tf.optimizers.Adam(learning_rate=self.params["learning_rate"]), loss=negloglik)

    def get_model(self):
        return self.model

    def train_model(self, X_train, Y_train, check_path, history_path):
        # Delete results path images to save the new ones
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

    def evaluate_model(self, x_test, mc_iterations=100):
        predictions = []
        aleatoric_variances = []

        for _ in range(mc_iterations):
            pred_distribution = self.model(x_test)
            predictions.append(pred_distribution.mean().numpy())
            aleatoric_variances.append(pred_distribution.variance().numpy())

        predictions = np.stack(predictions, axis=1)
        aleatoric_variances = np.stack(aleatoric_variances, axis=1)

        # Epistemic uncertainty
        prediction_mean = np.mean(predictions, axis=1)
        epistemic_variance = np.var(predictions, axis=1)

        # Aleatoric uncertainty (average of the model's predicted variances)
        aleatoric_variance = np.mean(aleatoric_variances, axis=1)

        # Total uncertainty (law of total variance)
        total_variance = epistemic_variance + aleatoric_variance

        return {
            'Pred_mean': np.squeeze(prediction_mean),
            'Epistemic': np.squeeze(np.sqrt(epistemic_variance)),
            'Aleatoric': np.squeeze(np.sqrt(aleatoric_variance)),
            'Total_Unc': np.squeeze(np.sqrt(total_variance))
        }
