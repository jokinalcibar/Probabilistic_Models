#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/29/24 at 13:11:30

@author: jalcibar
"""
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow_probability import distributions as tfd
from tensorflow.keras import layers, models, optimizers
import numpy as np


def generate_data(num_samples):
    np.random.seed(42)
    x = np.random.rand(num_samples, 1) * 10 - 5  # Generate values between -5 and 5
    y = 2 * x - 1 + np.random.normal(0, 2, size=(num_samples, 1))  # Linear relationship with noise
    return x, y

x_train, y_train = generate_data(1000)


def build_model():
    model = models.Sequential([
        layers.Dense(10, activation='relu', input_shape=(1,)),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

model = build_model()
model.summary()
model.fit(x_train, y_train, epochs=100, verbose=1)


# Extract model weights
weights = model.get_weights()


# Function to compute the Hessian
def compute_hessian(func, params):
    with tf.GradientTape() as tape2:
        with tf.GradientTape() as tape:
            tape.watch(params)
            tape2.watch(params)
            loss = func(params)
        grads = tape.gradient(loss, params)
    hessian = tape2.jacobian(grads, params)
    return hessian


# Function to compute the negative log-posterior
def neg_log_posterior(params):
    # Update the model's weights
    layer_shapes = [w.shape for w in model.get_weights()]  # Keep track of shapes for reshaping
    start = 0
    new_weights = []
    for shape in layer_shapes:
        size = tf.reduce_prod(shape)
        new_weights.append(tf.reshape(params[start:start + size], shape))
        start += size
    model.set_weights(new_weights)

    # Compute the negative log-likelihood
    predictions = model(x_train)
    log_likelihood = -tf.reduce_mean(tfd.Normal(predictions, 1).log_prob(y_train))

    # Assume a Gaussian prior for simplicity
    log_prior = -tf.reduce_sum(tfd.Normal(0., 1.).log_prob(params))

    return log_likelihood - log_prior


# Flatten initial weights for gradient calculation
initial_params = tf.concat([tf.reshape(w, [-1]) for w in model.get_weights()], axis=0)

# Compute the Hessian matrix
hessian_matrix = compute_hessian(neg_log_posterior, initial_params)

# Invert the Hessian to get the covariance matrix
covariance_matrix = tf.linalg.inv(hessian_matrix)

# Define the multivariate normal distribution
mvn = tfd.MultivariateNormalFullCovariance(loc=initial_params, covariance_matrix=covariance_matrix)

# Sample from the distribution
posterior_samples = mvn.sample(5)

# Example: Set model weights to one of the samples
sample_weights = posterior_samples[0]
new_model_weights = []
start = 0

layer_shapes = [w.shape for w in model.get_weights()]

for shape in layer_shapes:
    size = tf.reduce_prod(shape)
    new_model_weights.append(tf.reshape(sample_weights[start:start + size], shape))
    start += size
model.set_weights(new_model_weights)
