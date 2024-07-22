#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/20/24 at 15:25:44

@author: jalcibar
"""
import time

import tensorflow as tf
import tensorflow_probability as tfp


class BCNN_MCMC:
    def __init__(self, X_train, params):
        self.input_shape = X_train.shape[1:]
        self.params = params
        self.history = None

        # Define the model structure using Sequential
        self.keras_model = tf.keras.Sequential([
            tf.keras.layers.Conv1D(filters=params["filter_1D"],
                                   kernel_size=params["Kernel_size_1D"],
                                   activation=params["activation"],
                                   input_shape=self.input_shape),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(params["FC_layer1"], activation=params["activation"]),
            tf.keras.layers.Dense(1)
        ])

    def log_prior(self, weights, lamb=1e-3):
        kernel = weights[::2]
        bias = weights[1::2]
        res = 0
        for w, b in zip(kernel, bias):
            res += tf.reduce_sum(w ** 2)
            res += tf.reduce_sum(b ** 2)
        return -0.5 * lamb * res

    def log_likelihood(self, x, y, weights):
        if len(weights[0].shape) > len(self.keras_model.weights[0].shape):
            # Remove the extra dimension if it exists
            weights = [w[0] for w in weights]
        self.keras_model.set_weights(weights)
        y_pred = self.keras_model(x)
        return -0.5 * tf.reduce_mean((y_pred - y) ** 2)

    def get_target_log_prob_fn(self, x, y):
        def target_log_prob_fn(*weights):
            return self.log_prior(weights) + self.log_likelihood(x, y, weights)

        return target_log_prob_fn

    def get_weights(self, num_chains):
        weights = self.keras_model.get_weights()
        if num_chains > 1:
            return [tf.tile(w[tf.newaxis, ...], [num_chains] + [1] * len(w.shape)) for w in weights]
        else:
            return weights  # Return original weights if num_chains is 1

    @tf.function(jit_compile=True)
    def sample_chain(self, *args, **kwargs):
        return tfp.mcmc.sample_chain(*args, **kwargs)

    def run_mcmc(self, X_train, y_train, num_chains=1, num_results=1000, num_burnin_steps=1000):
        weights = self.get_weights(num_chains)

        target_log_prob_fn = self.get_target_log_prob_fn(X_train, y_train)

        kernel = tfp.mcmc.NoUTurnSampler(
            target_log_prob_fn=target_log_prob_fn,
            step_size=1e-3
        )

        kernel = tfp.mcmc.DualAveragingStepSizeAdaptation(
            inner_kernel=kernel,
            num_adaptation_steps=int(0.8 * num_burnin_steps)
        )

        start = time.perf_counter()
        if num_chains > 1:
            chain, trace = self.sample_chain(
                kernel=kernel,
                num_results=num_results,
                num_burnin_steps=num_burnin_steps,
                current_state=weights,
                parallel_iterations=10,
            )
        else:
            chain, trace = self.sample_chain(
                kernel=kernel,
                num_results=num_results,
                num_burnin_steps=num_burnin_steps,
                current_state=weights,
                parallel_iterations=10,
            )
            # Add an extra dimension to match the multi-chain format
            chain = [tf.expand_dims(c, 0) for c in chain]

        end = time.perf_counter()
        timeused = end - start
        print(f"MCMC sampling took {timeused} seconds")

        self.samples = chain
        self.trace = trace

        return chain, trace

    def predict(self, X_test, num_samples=100):
        preds = []
        for sample in self.samples[-num_samples:]:
            if len(sample[0].shape) > len(self.keras_model.weights[0].shape):
                # Use first chain if multiple chains
                sample = [s[0] for s in sample]
            self.keras_model.set_weights(sample)
            preds.append(self.keras_model(X_test))
        return tf.stack(preds, axis=0)
