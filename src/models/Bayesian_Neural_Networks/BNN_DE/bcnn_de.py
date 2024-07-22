#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/18/24 at 12:56:44

@author: jalcibar
"""
import pickle

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras.layers import Conv1D, Dropout, GlobalAveragePooling1D, Flatten, Dense
from tensorflow.keras.models import Sequential

import configs.config as cfg
from src.utils.file_processing import delete_all_files

tfd = tfp.distributions
tfpl = tfp.layers


class CNN_DeepEnsemble:
    def __init__(self, X_train, params, num_models=5):
        super(CNN_DeepEnsemble, self).__init__()

        self.input_shape = X_train.shape[1:]
        self.params = params
        self.num_models = num_models
        self.models = []
        self.histories = []

        for i in range(self.num_models):
            tf.random.set_seed(i)
            model = self._create_model(self.input_shape)
            self.models.append(model)

    def _create_model(self, input_shape):
        model = Sequential([
            Conv1D(
                input_shape=input_shape,
                filters=self.params["filter_1D"],
                kernel_size=self.params["Kernel_size_1D"],
                activation=self.params["activation"],
                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=np.random.randint(1000000))
            ),
            Dropout(rate=self.params["Dropout_1D"]),
            GlobalAveragePooling1D(),
            Flatten(),
            Dense(
                units=self.params["FC_layer1"],
                activation=self.params["activation"],
                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=np.random.randint(1000000))
            ),
            Dropout(rate=self.params["Dropout_1D"]),
            Dense(
                units=self.params["FC_layer2"],
                activation=self.params["activation"],
                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=np.random.randint(1000000))
            ),
            Dense(
                units=2,
                activation=None,
                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=np.random.randint(1000000))
            ),
            tfpl.DistributionLambda(lambda t: tfd.Normal(
                loc=t[..., :1],
                scale=1e-3 + tf.math.softplus(0.05 * t[..., 1:])
            ))
        ])

        negloglik = lambda y, rv_y: -rv_y.log_prob(y)
        model.compile(optimizer=tf.optimizers.Adam(learning_rate=self.params["learning_rate"]), loss=negloglik)
        return model

    def train_models(self, X_train, Y_train, check_path, history_path):
        # Delete results path images to save the new ones
        delete_all_files(cfg.ckpt_path)
        delete_all_files(cfg.his_path)
        for i, model in enumerate(self.models):
            print(f'Training model {i + 1}/{self.num_models}')

            model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
                filepath=f"{check_path}_model_{i}",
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
                patience=1500,
                verbose=1,
                mode='min',
                min_delta=1e-9,
                restore_best_weights=True)

            callbacks = [reduce_lr_on_plateau, model_checkpoint_callback, early_stopping_callback]

            history = model.fit(
                X_train,
                Y_train,
                batch_size=self.params["batch_size"],
                epochs=self.params["epochs"],
                callbacks=callbacks,
                validation_split=0.2,
                verbose=True)

            self.histories.append(history.history)
            model.load_weights(f"{check_path}_model_{i}")

        # Save training histories
        print("Saving Histories")
        with open(history_path, 'wb') as file_pi:
            pickle.dump(self.histories, file_pi)

        return self.histories

    def evaluate_ensemble(self, x_test):
        predictions = []
        variances = []

        for model in self.models:
            pred_distribution = model(x_test)
            predictions.append(pred_distribution.mean().numpy())
            variances.append(pred_distribution.variance().numpy())

        predictions = np.array(predictions)
        variances = np.array(variances)

        # Compute mixture mean and variance
        mixture_mean = np.mean(predictions, axis=0)
        mixture_variance = np.mean(variances + predictions ** 2, axis=0) - mixture_mean ** 2

        return {
            'Pred_mean': np.squeeze(mixture_mean),
            'Total_Unc': np.squeeze(np.sqrt(mixture_variance))
        }
