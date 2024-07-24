#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/23/24 at 09:35:16

@author: jalcibar
"""

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from keras.layers import Dense, Layer, InputLayer
from keras.models import Sequential

tfd = tfp.distributions
tfpl = tfp.layers


# Custom PSD Kernel as defined
class RBFKernelFn(Layer):
    def __init__(self, **kwargs):
        super(RBFKernelFn, self).__init__(**kwargs)
        dtype = kwargs.get('dtype', None)

        self._amplitude = self.add_weight(
            initializer=tf.constant_initializer(0),
            dtype=dtype,
            name='amplitude')

        self._length_scale = self.add_weight(
            initializer=tf.constant_initializer(0),
            dtype=dtype,
            name='length_scale')

    def call(self, x):
        return x

    @property
    def kernel(self):
        return tfp.math.psd_kernels.ExponentiatedQuadratic(
            amplitude=tf.nn.softplus(0.1 * self._amplitude),
            length_scale=tf.nn.softplus(5. * self._length_scale)
        )


# Deep Gaussian Process Model
class DeepGP:
    def __init__(self, X_train, params):
        super(DeepGP, self).__init__()

        self.input_shape = X_train.shape[1:]  # X_train shape ndarray(468,371,4)
        self.params = params

        num_inducing_points = 40
        self.model = Sequential([
            InputLayer(input_shape=[1]),
            Dense(1, kernel_initializer='ones', use_bias=False),
            tfp.layers.VariationalGaussianProcess(
                num_inducing_points=num_inducing_points,
                kernel_provider=RBFKernelFn(),
                event_shape=[1],
                inducing_index_points_initializer=tf.constant_initializer(
                    np.linspace(*x_range, num=num_inducing_points,
                                dtype=x.dtype)[..., np.newaxis]),
                unconstrained_observation_noise_variance_initializer=(
                    tf.constant_initializer(np.array(0.54).astype(x.dtype))),
            ),
        ])
