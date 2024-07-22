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
from keras.layers import Flatten, GlobalAveragePooling1D, Conv1D, Dense, Dropout
from keras.models import Sequential

import configs.config as cfg
from src.utils.file_processing import delete_all_files

tfd = tfp.distributions
tfpl = tfp.layers


class CNN_MCD:
    def __init__(self, X_train, params):
        super(CNN_MCD, self).__init__()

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
            pred_distribution = self.model(x_test, training=True)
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
