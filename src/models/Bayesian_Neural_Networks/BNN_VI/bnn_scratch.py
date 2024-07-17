#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 6/24/24 at 09:57:32

@author: jalcibar
"""

import matplotlib.pyplot as plt
import numpy as np
# %% imports
import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_probability as tfp
from tensorflow_probability import distributions as tfd
from tensorflow_probability.python.distributions import kullback_leibler

# %% Create training and evaluation datasets
FEATURE_NAMES = [
    "fixed acidity", "volatile acidity", "citric acid",
    "residual sugar", "chlorides", "free sulfur dioxide",
    "total sulfur dioxide", "density", "pH",
    "sulphates", "alcohol",
]


def process_data(x, y):
    x_transform = tf.stack([tf.cast(x[f], tf.float32) for f in FEATURE_NAMES], 0)
    return x_transform, tf.cast(y, tf.float32)  # cast y (integer) as a float


def get_train_and_test_splits(train_size, batch_size=1):
    dataset = (
        tfds.load(name="wine_quality", as_supervised=True, split="train")
        .map(process_data)
        .cache()
    )
    # We shuffle with a buffer the same size as the dataset.
    train_dataset = dataset.take(train_size).shuffle(buffer_size=train_size).batch(batch_size)
    test_dataset = dataset.skip(train_size).batch(batch_size)

    return train_dataset, test_dataset


dataset_size = 4898
batch_size = 256
train_size = int(dataset_size * 0.85)
M = int(train_size / batch_size)
train_dataset, test_dataset = get_train_and_test_splits(train_size, batch_size)


# %% Model
class LinearVariational(tf.keras.layers.Layer):
    def __init__(self,
                 units,
                 kl_weight=1.0,
                 activation=None):
        super(LinearVariational, self).__init__()
        self.units = int(units)
        self.kl_weight = kl_weight
        self.activation = tf.keras.activations.get(activation)

        self.posterior = None
        self.prior = None
        self.built = None

    @staticmethod
    def _make_prior(n):
        return tfp.distributions.MultivariateNormalDiag(loc=tf.zeros(n),
                                                        scale_diag=tf.ones(n))

    @staticmethod
    def _make_posterior(dim):
        # A bit of boilerplate to define Keras Layers with the parameters
        trainable_normal = tf.keras.models.Sequential([
            tfp.layers.VariableLayer(
                shape=[dim, 2],  # first is for mu, second for rho
                dtype=tf.float64,
                initializer=tfp.layers.BlockwiseInitializer([
                    'zeros',  # initialize mu to 0
                    tf.keras.initializers.Constant(np.log(np.expm1(1.))),  # initialize rho s.t. softplus(rho)=1
                ], sizes=[1, 1])),
            tfp.layers.DistributionLambda(lambda t: tfd.MultivariateNormalDiag(loc=t[..., 0],
                                                                               scale_diag=tf.math.softplus(t[..., 1])))
        ])

        return trainable_normal

    def build(self, input_shape):
        input_shape = tf.TensorShape(input_shape)
        last_dim = tf.compat.dimension_value(input_shape[-1])
        self.posterior = self._make_posterior(last_dim * self.units)
        self.prior = self._make_prior(last_dim * self.units)
        self.built = True

    def call(self, inputs):
        q = self.posterior(0.)  # input not used, but a keras model takes inputs
        p = self.prior

        kl = kullback_leibler.kl_divergence(q, p)
        self.add_loss(tf.reduce_sum(kl) * self.kl_weight)

        w = q.sample()  # differentiable because MultivariateNormalDiag implicitly uses reparametrization trick

        # Otherwise, we could have coded the reparametrization trick directly from mu and rho as follows:
        # epsilon = tf.random.normal(mu.shape, 0, 1, tf.float32)
        # w = mu + tf.math.softplus(rho) * epsilon

        w = tf.reshape(w, shape=[-1, self.units])
        outputs = tf.matmul(inputs, w)

        if self.activation is not None:
            outputs = self.activation(outputs)

        return outputs


# %%

def create_bnn_model(input_dim, hidden_dim, kl_weight=1.):
    inputs = tf.keras.layers.Input(shape=(input_dim,))
    features = tf.keras.layers.BatchNormalization()(inputs)

    # Create our stochastic layer which has a distribution over weights
    z = LinearVariational(hidden_dim, kl_weight=kl_weight)(features)

    # The output is deterministic: a single point estimate.
    output = tf.keras.layers.Dense(units=1)(z)
    model = tf.keras.Model(inputs=inputs, outputs=output)
    return model


# %%
# bnn_model_small = create_bnn_model(11, 32, kl_weight=1. / train_size)
bnn_model_small = create_bnn_model(11, 32, kl_weight=1. / 100)
bnn_model_small.summary()

# %%
num_epochs = 200
learning_rate = 0.001
mse_loss = tf.keras.losses.MeanSquaredError()

bnn_model_small.compile(
    optimizer=tf.keras.optimizers.RMSprop(learning_rate=learning_rate),
    loss=mse_loss,
    metrics=[tf.keras.metrics.RootMeanSquaredError()],
)

bnn_model_small.fit(train_dataset, epochs=num_epochs, validation_data=test_dataset)
_, rmse = bnn_model_small.evaluate(train_dataset, verbose=0)
print(f"Train RMSE: {round(rmse, 3)}")

_, rmse = bnn_model_small.evaluate(test_dataset, verbose=0)
print(f"Test RMSE: {round(rmse, 3)}")

# %%
samples = 10
examples, targets = list(test_dataset.unbatch().shuffle(batch_size * 10).batch(samples))[0]

predicted = bnn_model_small(examples).numpy()
for idx in range(samples):
    print(f"Predicted: {round(float(predicted[idx][0]), 1)} - Actual: {targets[idx]}")


# %%
def compute_predictions(model, iterations=100):
    predicted = []
    for _ in range(iterations):
        predicted.append(model(examples).numpy())
    predicted = np.concatenate(predicted, axis=1)
    return predicted


def display_predictions(predictions, targets):
    prediction_mean = np.mean(predictions, axis=1).tolist()
    prediction_min = np.min(predictions, axis=1).tolist()
    prediction_max = np.max(predictions, axis=1).tolist()
    prediction_range = (np.max(predictions, axis=1) - np.min(predictions, axis=1)).tolist()

    for idx in range(samples):
        print(
            f"Predictions mean: {round(prediction_mean[idx], 2)}, "
            f"min: {round(prediction_min[idx], 2)}, "
            f"max: {round(prediction_max[idx], 2)}, "
            f"range: {round(prediction_range[idx], 2)} - "
            f"Actual: {targets[idx]}"
        )


predictions = compute_predictions(bnn_model_small)
display_predictions(predictions, targets)

# %%
plt.boxplot(predictions.T)
plt.plot(range(1, 11), targets, 'r.', alpha=0.8)
plt.show()


# %%  Full Bayesian neural network using existing modules

# Define the prior weight distribution as Normal of mean=0 and stddev=1.
# Note that, in this example, the we prior distribution is not trainable,
# as we fix its parameters.
def prior(kernel_size, bias_size, dtype=None):
    n = kernel_size + bias_size
    prior_model = tf.keras.Sequential(
        [
            tfp.layers.DistributionLambda(
                lambda t: tfp.distributions.MultivariateNormalDiag(
                    loc=tf.zeros(n), scale_diag=tf.ones(n)
                )
            )
        ]
    )
    return prior_model


# Define variational posterior weight distribution as multivariate Gaussian.
# Note that the learnable parameters for this distribution are the means,
# variances, and covariances.
def posterior(kernel_size, bias_size, dtype=None):
    n = kernel_size + bias_size
    posterior_model = tf.keras.Sequential(
        [
            tfp.layers.VariableLayer(
                tfp.layers.MultivariateNormalTriL.params_size(n), dtype=dtype
            ),
            tfp.layers.MultivariateNormalTriL(n),
        ]
    )
    return posterior_model


def create_full_bnn_model(input_dim, hidden_units, kl_weight):
    inputs = tf.keras.layers.Input(shape=(input_dim,))
    features = tf.keras.layers.BatchNormalization()(inputs)

    # Create hidden layers with weight uncertainty using the DenseVariational layer.
    for units in hidden_units:
        features = tfp.layers.DenseVariational(
            units=units,
            make_prior_fn=prior,
            make_posterior_fn=posterior,
            kl_weight=kl_weight,
            activation="sigmoid",
        )(features)

    outputs = tfp.layers.DenseVariational(
        units=1,
        make_prior_fn=prior,
        make_posterior_fn=posterior,
        kl_weight=kl_weight,
    )(features)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model


# %% create model

bnn_model_full = create_full_bnn_model(11, [8, 8], 1 / train_size)

# %% train and evaluate
num_epochs = 500
learning_rate = 0.001
mse_loss = tf.keras.losses.MeanSquaredError()

bnn_model_full.compile(
    optimizer=tf.keras.optimizers.RMSprop(learning_rate=learning_rate),
    loss=mse_loss,
    metrics=[tf.keras.metrics.RootMeanSquaredError()],
)

bnn_model_full.fit(train_dataset, epochs=num_epochs, validation_data=test_dataset)
_, rmse = bnn_model_full.evaluate(train_dataset, verbose=0)
print(f"Train RMSE: {round(rmse, 3)}")

_, rmse = bnn_model_full.evaluate(test_dataset, verbose=0)
print(f"Test RMSE: {round(rmse, 3)}")

# %% Results
predictions = compute_predictions(bnn_model_full)
display_predictions(predictions, targets)

# %% Boxplot
plt.boxplot(predictions.T)
plt.plot(range(1, 11), targets, 'r.', alpha=0.8)
plt.show()

# %% Bayesian Neural Network parametrizing a distribution
"""We can also model an output distribution, rather than a single point estimate. We will change the last layer to 
become a parametrization of a Gaussian as the output. This should be related to aleatoric uncertainty, irreducible noise
in the data, capturing the stochastic nature of the process generating the data.

We then use the negative loglikelihood of this distribution as our loss function, instead of the MSE."""


# Create a model
def create_probabilistic_bnn_model(input_dim, hidden_units, kl_weight):
    inputs = tf.keras.layers.Input(shape=(input_dim,))
    features = tf.keras.layers.BatchNormalization()(inputs)

    # Create hidden layers with weight uncertainty using the DenseVariational layer.
    for units in hidden_units:
        features = tfp.layers.DenseVariational(
            units=units,
            make_prior_fn=prior,
            make_posterior_fn=posterior,
            kl_weight=kl_weight,
            activation="sigmoid",
        )(features)

    distribution_params = tf.keras.layers.Dense(units=2)(features)
    outputs = tfp.layers.IndependentNormal(1)(distribution_params)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model


def negative_loglikelihood(targets, estimated_distribution):
    return -estimated_distribution.log_prob(targets)


# %% Train
num_epochs = 500
bnn_model_probabilistic = create_probabilistic_bnn_model(11, [8, 8], 1 / train_size)
learning_rate = 0.001

bnn_model_probabilistic.compile(
    optimizer=tf.keras.optimizers.RMSprop(learning_rate=learning_rate),
    loss=negative_loglikelihood,
    metrics=[tf.keras.metrics.RootMeanSquaredError()],
)

bnn_model_probabilistic.fit(train_dataset, epochs=num_epochs, validation_data=test_dataset)
_, rmse = bnn_model_probabilistic.evaluate(train_dataset, verbose=0)
print(f"Train RMSE: {round(rmse, 3)}")

_, rmse = bnn_model_probabilistic.evaluate(test_dataset, verbose=0)
print(f"Test RMSE: {round(rmse, 3)}")

# %% Evaluate
prediction_distribution = bnn_model_probabilistic(examples)
prediction_mean = prediction_distribution.mean().numpy().tolist()
prediction_stdv = prediction_distribution.stddev().numpy()

# The 95% CI is computed as mean ± (1.96 * stdv)
upper = (prediction_mean + (1.96 * prediction_stdv)).tolist()
lower = (prediction_mean - (1.96 * prediction_stdv)).tolist()
prediction_stdv = prediction_stdv.tolist()

for idx in range(samples):
    print(
        f"Prediction mean: {round(prediction_mean[idx][0], 2)}, "
        f"stddev: {round(prediction_stdv[idx][0], 2)}, "
        f"95% CI: [{round(upper[idx][0], 2)} - {round(lower[idx][0], 2)}]"
        f" - Actual: {targets[idx]}"
    )
