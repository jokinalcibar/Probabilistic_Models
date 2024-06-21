#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 4/1/24 at 16:57:37

@author: jalcibar
"""

import keras as tf_keras
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
import tensorflow_probability as tfp

sns.reset_defaults()
# sns.set_style('whitegrid')
# sns.set_context('talk')
sns.set_context(context='talk', font_scale=0.7)

tfd = tfp.distributions
tfpl = tfp.layers
print(f"TF version {tf.__version__}")
print(f"TFP version {tfp.__version__}")


# %% Synthesize dataset.
w0 = 0.125
b0 = 5.
x_range = [-20, 60]


def load_dataset(n=150, n_tst=150):
    np.random.seed(43)

    def s(x):
        g = (x - x_range[0]) / (x_range[1] - x_range[0])
        return 3 * (0.25 + g ** 2.)

    x = (x_range[1] - x_range[0]) * np.random.rand(n) + x_range[0]
    eps = np.random.randn(n) * s(x)
    y = (w0 * x * (1. + np.sin(x)) + b0) + eps
    x = x[..., np.newaxis]
    x_tst = np.linspace(*x_range, num=n_tst).astype(np.float32)
    x_tst = x_tst[..., np.newaxis]
    return y, x, x_tst


y, x, x_tst = load_dataset()


# %% Custom PSD Kernel
class RBFKernelFn(tf_keras.layers.Layer):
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
        # Never called -- this is just a layer so it can hold variables
        # in a way Keras understands.
        return x

    @property
    def kernel(self):
        return tfp.math.psd_kernels.ExponentiatedQuadratic(
            amplitude=tf.nn.softplus(0.1 * self._amplitude),
            length_scale=tf.nn.softplus(5. * self._length_scale)
        )


# %% Model
# For numeric stability, set the default floating-point dtype to float64
tf_keras.backend.set_floatx('float64')

# Build models.
num_inducing_points = 40
model = tf_keras.Sequential([
    tf_keras.layers.InputLayer(input_shape=[1]),
    tf_keras.layers.Dense(1, kernel_initializer='ones', use_bias=False),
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

# Do inference.
batch_size = 16
loss = lambda y, rv_y: rv_y.variational_loss(
    y, kl_weight=np.array(batch_size, x.dtype) / x.shape[0])

model.compile(optimizer=tf_keras.optimizers.Adam(learning_rate=0.01), loss=loss)
model.fit(x, y, batch_size=batch_size, epochs=1000, verbose=True)

# Profit.
yhat = model(x_tst)
assert isinstance(yhat, tfd.Distribution)

# %% Figure 5: Functional Uncertainty

y, x, _ = load_dataset()

plt.figure(figsize=[8, 2.5])  # inches
plt.plot(x, y, 'b.', label='observed')

num_samples = 7
for i in range(num_samples):
    sample_ = yhat.sample().numpy()
    plt.plot(x_tst,
             sample_[..., 0].T,
             'r',
             linewidth=0.9,
             label='ensemble means' if i == 0 else None)

plt.ylim(-0., 25)
plt.yticks(np.linspace(0, 25, 5)[1:])
plt.xticks(np.linspace(*x_range, num=19))

ax = plt.gca()
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')
ax.spines['left'].set_position(('data', 0))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# ax.spines['left'].set_smart_bounds(True)
# ax.spines['bottom'].set_smart_bounds(True)
# plt.legend(loc='center left', fancybox=True, framealpha=0., bbox_to_anchor=(1.05, 0.5))
plt.legend(loc='upper left')
plt.show()
