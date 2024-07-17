#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 4/1/24 at 17:45:13

@author: jalcibar
"""
import pickle

import numpy as np
# %% imports
import tensorflow as tf
import tensorflow_probability as tfp
from keras.layers import Flatten, GlobalAveragePooling1D
from keras.models import Sequential

from src.models.Bayesian_Neural_Networks.Viz.plot_weight_posterior import plot_weight_posteriors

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
            tfpl.Convolution1DFlipout(
                input_shape=input_shape, filters=params["filter_1D"],
                kernel_size=params["Kernel_size_1D"], activation='relu',
                kernel_prior_fn=tfpl.default_multivariate_normal_fn,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=divergence_fn,
                bias_prior_fn=tfpl.default_multivariate_normal_fn,
                bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                bias_divergence_fn=divergence_fn,
            ),
            tfpl.Convolution1DFlipout(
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
            tfpl.DenseFlipout(
                units=params["FC_layer1"],  # Outputting mean and variance
                activation=None,
                kernel_prior_fn=custom_normal_prior,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=divergence_fn,
                bias_prior_fn=custom_normal_prior,
                bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                bias_divergence_fn=divergence_fn,
            ),
            tfpl.DenseFlipout(
                units=2,  # Outputting mean and variance
                activation=None,
                kernel_prior_fn=custom_normal_prior,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=divergence_fn,
                bias_prior_fn=custom_normal_prior,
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

        self.model.summary()

    def train_model(self, X_train, Y_train, check_path, history_path, posterior_path, loss=None, viz_steps=25,
                    num_monte_carlo=50):
        class CustomCallback(tf.keras.callbacks.Callback):
            def __init__(self, layer_names, viz_steps, posterior_path, model):
                self.layer_names = layer_names
                self.viz_steps = viz_steps
                self.posterior_path = posterior_path
                self.qm_vals_history = []
                self.qs_vals_history = []
                self.model = model

            def on_epoch_end(self, epoch, logs=None):
                if (epoch % self.viz_steps == 0) or (epoch+1 == self.params["epochs"]):
                    print("Save and Plot weights distribution.")
                    qm_vals = [layer.kernel_posterior.mean().numpy()
                               for layer in self.model.layers if layer.name in self.layer_names]
                    qs_vals = [layer.kernel_posterior.stddev().numpy()
                               for layer in self.model.layers if layer.name in self.layer_names]

                    # Optionally, save or plot these values as needed
                    self.qm_vals_history.append(qm_vals)
                    self.qs_vals_history.append(qs_vals)
                    plot_weight_posteriors(self.layer_names, qm_vals, qs_vals, save_fig_path=self.posterior_path,
                                           fname=f"epoch{epoch}_weights")

        custom_callback = CustomCallback(
            layer_names=[layer.name for layer in self.model.layers if 'flipout' in layer.name],
            viz_steps=viz_steps,
            posterior_path=posterior_path,
            model=self.model)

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

        callbacks = [reduce_lr_on_plateau, model_checkpoint_callback, early_stopping_callback, custom_callback]
        # callbacks = [reduce_lr_on_plateau, model_checkpoint_callback, early_stopping_callback]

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

    def predict(self):
        pass

    # def train_batch(self, X_train, Y_train, check_path, history_path, viz_steps=100, num_monte_carlo=50):
    #     print(' ... Training convolutional neural network')
    #     for epoch in range(self.params["epochs"]):
    #         epoch_accuracy, epoch_loss = [], []
    #         for step, (batch_x, batch_y) in enumerate(train_seq):
    #             batch_loss, batch_accuracy = self.models.train_on_batch(batch_x, batch_y)
    #             epoch_accuracy.append(batch_accuracy)
    #             epoch_loss.append(batch_loss)
    #
    #             if step % 10 == 0:
    #                 print('Epoch: {}, Batch index: {}, '
    #                       'Loss: {:.3f}, Accuracy: {:.3f}'.format(
    #                     epoch, step,
    #                     tf.reduce_mean(epoch_loss),
    #                     tf.reduce_mean(epoch_accuracy)))
    #
    #             if (step + 1) % viz_steps == 0:
    #                 # Compute log prob of heldout set by averaging draws from the models:
    #                 # p(heldout | train) = int_model p(heldout|models) p(models|train)
    #                 #                   ~= 1/n * sum_{i=1}^n p(heldout | model_i)
    #                 # where model_i is a draw from the posterior p(models|train).
    #                 print(' ... Running monte carlo inference')
    #                 probs = tf.stack([self.models.predict(heldout_seq, verbose=1)
    #                                   for _ in range(num_monte_carlo)], axis=0)
    #                 mean_probs = tf.reduce_mean(probs, axis=0)
    #                 heldout_log_prob = tf.reduce_mean(tf.math.log(mean_probs))
    #                 print(' ... Held-out nats: {:.3f}'.format(heldout_log_prob))
    #
    #                 names = [layer.name for layer in self.models.layers
    #                          if 'flipout' in layer.name]
    #                 qm_vals = [layer.kernel_posterior.mean().numpy()
    #                            for layer in self.models.layers
    #                            if 'flipout' in layer.name]
    #                 qs_vals = [layer.kernel_posterior.stddev().numpy()
    #                            for layer in self.models.layers
    #                            if 'flipout' in layer.name]
    #
    #                 plot_weight_posterior(names, qm_vals, qs_vals,
    #                                       fname=os.path.join(
    #                                           FLAGS.model_dir,
    #                                           'epoch{}_step{:05d}_weights.png'.format(
    #                                               epoch, step)))
