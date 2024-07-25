#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/23/24 at 09:35:16

@author: jalcibar
"""
import pickle

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from keras.layers import Layer, InputLayer, Dense
from keras.models import Sequential

import configs.config as cfg
from src.utils.file_processing import delete_all_files

tfb = tfp.bijectors
tfd = tfp.distributions
tfpl = tfp.layers
psd_kernels = tfp.math.psd_kernels


class RBFKernelFn(Layer):
    def __init__(self, **kwargs):
        super(RBFKernelFn, self).__init__(**kwargs)
        dtype = kwargs.get('dtype', None)

        self._amplitude = self.add_variable(
            initializer=tf.constant_initializer(0),
            dtype=dtype,
            name='amplitude')

        self._length_scale = self.add_variable(
            initializer=tf.constant_initializer(0),
            dtype=dtype,
            name='length_scale')

    def call(self, x):
        # Never called -- this is just a layer so it can hold variables in a way Keras understands.
        return x

    @property
    def kernel(self):
        return psd_kernels.ExponentiatedQuadratic(
            amplitude=tf.nn.softplus(0.1 * self._amplitude),
            length_scale=tf.nn.softplus(5. * self._length_scale)
        )


# Deep Gaussian Process Model
class DeepGP:
    def __init__(self, X_train, params):
        super(DeepGP, self).__init__()

        self.input_shape = X_train.shape[1:]  # X_train shape ndarray(468,371,4)
        self.params = params
        self.history = None

        self.observation_noise_variance = tfp.util.TransformedVariable(np.exp(-5), tfb.Softplus(),
                                                                       name='observation_noise_variance')

        x_range = [-20, 60]
        self.model = Sequential([
            InputLayer(input_shape=[1]),
            Dense(1, kernel_initializer='ones', use_bias=False),
            tfp.layers.VariationalGaussianProcess(
                num_inducing_points=40,
                kernel_provider=RBFKernelFn(),
                event_shape=[1],
                inducing_index_points_initializer=tf.constant_initializer(
                    np.linspace(*x_range, num=40,
                                dtype=X_train.dtype)[..., np.newaxis]),
                unconstrained_observation_noise_variance_initializer=(
                    tf.constant_initializer(np.array(0.54).astype(X_train.dtype))),
            ),
        ])
        loss = lambda y, rv_y: rv_y.variational_loss(
            y, kl_weight=np.array(self.params["batch_size"], X_train.dtype) / X_train.shape[0])
        self.model.compile(optimizer=tf.optimizers.Adam(learning_rate=self.params["learning_rate"]), loss=loss)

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

        print('** Final loss model: {} **'.format(np.min(self.history.history['loss'])))
        self.model.load_weights(check_path)
        # print('Model Weights:', self.model.get_weights())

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
