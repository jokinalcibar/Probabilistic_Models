#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 8/3/24 at 16:37:02

@author: jalcibar
"""

import functools as ft
import os
import time

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from keras.models import Sequential
from tensorflow.keras.layers import Conv1D, GlobalAveragePooling1D, Flatten, Dense

tfd = tfp.distributions
tfb = tfp.bijectors
tfpl = tfp.layers
tfc = tfp.mcmc
print(f"TF version {tf.__version__}")
print(f"TFP version {tfp.__version__}")



class BCNN_MCMC:
    def __init__(self, X_train, params):
        super(BCNN_MCMC, self).__init__()

        self.input_shape = X_train.shape[1:]
        self.params = params
        self.history = None

        self.model = Sequential([
            Conv1D(
                filters=self.params["filter_1D"],
                kernel_size=self.params["Kernel_size_1D"],
                activation=self.params["activation"],
                input_shape=self.input_shape
            ),
            GlobalAveragePooling1D(),
            Flatten(),
            Dense(self.params["FC_layer1"], activation=self.params["activation"]),
            Dense(2, activation=None),  # Outputting mean and variance
            tfpl.DistributionLambda(lambda t: tfd.Normal(
                loc=t[..., :1],
                scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])
            ))
        ])
        negloglik = lambda y, rv_y: -rv_y.log_prob(y)
        self.model.compile(optimizer=tf.optimizers.Adam(learning_rate=self.params["learning_rate"]), loss=negloglik)


def build_cnn(params, input_shape):
    def model(X, training=True):
        # Convolutional layer
        X = tf.keras.layers.Conv1D(
            filters=params["filter_1D"],
            kernel_size=params["Kernel_size_1D"],
            activation=params["activation"],
            input_shape=input_shape
        )(X)

        X = tf.keras.layers.Dropout(rate=params["Dropout_1D"])(X, training=training)
        X = tf.keras.layers.GlobalAveragePooling1D()(X)
        X = tf.keras.layers.Flatten()(X)

        # Dense layers
        X = tf.keras.layers.Dense(units=params["FC_layer1"], activation=params["activation"])(X)
        X = tf.keras.layers.Dropout(rate=params["Dropout_1D"])(X, training=training)
        X = tf.keras.layers.Dense(units=params["FC_layer2"], activation=params["activation"])(X)
        X = tf.keras.layers.Dense(units=2)(X)

        y_pred, y_log_var = tf.unstack(X, axis=-1)
        y_var = 1e-3 + tf.math.softplus(0.05 * y_log_var)

        if training:
            return tfp.distributions.Normal(loc=y_pred, scale=tf.sqrt(y_var))
        return y_pred, y_var

    return model


def bnn_log_prob_fn(X, y, cnn_param, input_shape, get_mean=False):
    # pred_model = BCNN_MCMC(X, cnn_param)
    # labels_dist = pred_model(X)

    net = build_cnn(cnn_param, input_shape)
    labels_dist = net(X)
    if get_mean:
        return tf.reduce_mean(labels_dist.log_prob(y))
    return tf.reduce_sum(labels_dist.log_prob(y))


def prior_log_prob_fn(w_prior, b_prior, params):
    log_prob = 0
    for w, b in params:
        log_prob += tf.reduce_sum(w_prior.log_prob(w))
        log_prob += tf.reduce_sum(b_prior.log_prob(b))
    return log_prob


def target_log_prob_fn_factory(w_prior, b_prior, X_train, y_train, cnn_params, input_shape):
    # This signature is forced by TFP's HMC kernel which calls log_prob_fn(*chains).
    def target_log_prob_fn(*params):
        if not isinstance(params[0], (list, tuple)):
            params = chunks(params, 2)
        log_prob = prior_log_prob_fn(w_prior, b_prior, params)
        log_prob += bnn_log_prob_fn(X_train, y_train, cnn_params, input_shape)
        return log_prob

    return target_log_prob_fn


# def tracer_factory(X, y, cnn_params, input_shape):
#     return lambda params: ft.partial(bnn_log_prob_fn, X, y, cnn_param=cnn_params,
#                                      input_shape=input_shape, get_mean=True)(params)


def tracer_factory(X, y, cnn_params, input_shape):
    # Create a partial function that will always use the given X, y, cnn_params, and input_shape
    # and will calculate the mean log probability.
    def tracer(params):
        return bnn_log_prob_fn(X, y, cnn_params, input_shape, get_mean=True)

    return tracer


# def tracer_factory(X, y, cnn_params, input_shape):
#     # Corrected to directly return a callable that uses functools.partial
#     return ft.partial(bnn_log_prob_fn, X, y, cnn_param=cnn_params,
#                       input_shape=input_shape, get_mean=True)


def chunks(lst, n):
    # Subdivide lst into successive n-sized chunks.
    return [lst[i: i + n] for i in range(0, len(lst), n)]


def get_random_initial_state(w_prior, b_prior, params, input_shape, overdisp=1.0):
    """Draw random samples for weights and biases of a NN according to some
       specified priors. distributions. This set of parameter values can serve as a
       starting point for MCMC or gradient descent training.
       """
    init_state = []

    # Conv1D layer
    conv_w_shape = [params["Kernel_size_1D"], input_shape[-1], params["filter_1D"]]
    conv_b_shape = params["filter_1D"]
    init_state.append([
        tf.Variable(w_prior.sample(conv_w_shape) * overdisp),
        tf.Variable(b_prior.sample(conv_b_shape) * overdisp)
    ])

    # Dense layers
    dense_shapes = [
        (params["filter_1D"], params["FC_layer1"]),
        (params["FC_layer1"], params["FC_layer2"]),
        (params["FC_layer2"], 2)
    ]

    for w_shape, b_shape in dense_shapes:
        init_state.append([
            tf.Variable(w_prior.sample(w_shape) * overdisp),
            tf.Variable(b_prior.sample(b_shape) * overdisp)
        ])

    return init_state


def trace_fn(current_state, kernel_results, summary_freq=10, callbacks=[]):
    """Can be passed to the HMC kernel to obtain a trace of intermediate
    kernel results and histograms of the network parameters in Tensorboard.
    """
    step = kernel_results.step
    with tf.summary.record_if(tf.equal(step % summary_freq, 0)):
        for idx, tensor in enumerate(current_state):
            count = idx // 2 + 1
            name = ("w" if idx % 2 == 0 else "b") + str(count)
            tf.summary.histogram(name, tensor, step=step)
        return kernel_results, [cb(*current_state) for cb in callbacks]


# @tf.function(experimental_compile=True)
def sample_chain(*args, **kwargs):
    """Compile static graph for tfp.mcmc.sample_chain to improve performance.
    """
    return tfp.mcmc.sample_chain(*args, **kwargs)


def run_hmc(
        target_log_prob_fn,
        step_size=0.01,
        num_leapfrog_steps=10,
        num_burnin_steps=100,
        num_results=100,
        current_state=None,
        resume=None,
        log_dir="logs/hmc/",
        sampler="nuts",
        step_size_adapter="dual_averaging",
        **kwargs,
):
    """Use adaptive HMC to generate a Markov chain of length num_results.

    Args:
        target_log_prob_fn {callable}: Determines the stationary distribution
        the Markov chain should converge to.

    Returns:
        burnin(s): Discarded samples generated during warm-up
        chain(s): Markov chain(s) of samples distributed according to
            target_log_prob_fn (if converged)
        trace: the data collected by trace_fn
        final_kernel_result: kernel results of the last step (in case the
            computation needs to be resumed)
    """

    err = "Either current_state or resume is required when calling run_hmc"
    assert current_state is not None or resume is not None, err

    summary_writer = tf.summary.create_file_writer(log_dir)

    step_size_adapter = {
        "simple": tfp.mcmc.SimpleStepSizeAdaptation,
        "dual_averaging": tfp.mcmc.DualAveragingStepSizeAdaptation,
    }[step_size_adapter]

    if sampler == "nuts":
        kernel = tfp.mcmc.NoUTurnSampler(target_log_prob_fn, step_size=step_size)
        adaptive_kernel = step_size_adapter(
            kernel,
            num_adaptation_steps=num_burnin_steps,
            step_size_setter_fn=lambda pkr, new_step_size: pkr._replace(
                step_size=new_step_size
            ),
            step_size_getter_fn=lambda pkr: pkr.step_size,
            log_accept_prob_getter_fn=lambda pkr: pkr.log_accept_ratio,
        )
    elif sampler == "hmc":
        kernel = tfp.mcmc.HamiltonianMonteCarlo(
            target_log_prob_fn,
            step_size=step_size,
            num_leapfrog_steps=num_leapfrog_steps,
        )
        adaptive_kernel = step_size_adapter(
            kernel, num_adaptation_steps=num_burnin_steps
        )

    if resume:
        prev_chain, prev_trace, prev_kernel_results = resume
        step = len(prev_chain)
        current_state = tf.nest.map_structure(lambda chain: chain[-1], prev_chain)
    else:
        prev_kernel_results = adaptive_kernel.bootstrap_results(current_state)
        step = 0

    tf.summary.trace_on(graph=True, profiler=False)

    chain, trace, final_kernel_results = sample_chain(
        kernel=adaptive_kernel,
        current_state=current_state,
        previous_kernel_results=prev_kernel_results,
        num_results=num_burnin_steps + num_results,
        trace_fn=ft.partial(trace_fn, summary_freq=20),
        return_final_kernel_results=True,
        **kwargs,
    )

    with summary_writer.as_default():
        tf.summary.trace_export(name="hmc_trace", step=step)
    summary_writer.close()

    if resume:
        chain = nest_concat(prev_chain, chain)
        trace = nest_concat(prev_trace, trace)
    burnin, samples = zip(*[(t[:-num_results], t[-num_results:]) for t in chain])
    return burnin, samples, trace, final_kernel_results


def predict_from_chain(chain, X_test, cnn_params, input_shape, uncertainty="aleatoric+epistemic"):
    if uncertainty == "aleatoric":
        post_params = [tf.reduce_mean(t, axis=0) for t in chain]
        post_model = build_cnn(cnn_params, input_shape)
        y_pred, y_var = post_model(X_test, training=False)
        return y_pred.numpy(), y_var.numpy()

    if uncertainty == "aleatoric+epistemic":
        restructured_chain = [
            [tensor[i] for tensor in chain] for i in range(len(chain[0]))
        ]

        def predict(params):
            post_model = build_cnn(cnn_params, input_shape)
            y_pred, y_var = post_model(X_test, training=False)
            return y_pred, y_var

        preds = [predict(chunks(params, 2)) for params in restructured_chain]
        y_pred_mc_samples, y_var_mc_samples = tf.unstack(preds, axis=1)
        y_pred, y_var_epist = tf.nn.moments(y_pred_mc_samples, axes=0)
        y_var_aleat = tf.reduce_mean(y_var_mc_samples, axis=0)
        y_var_tot = y_var_epist + y_var_aleat
        return y_pred, y_var_tot


def nest_concat(*args, axis=0):
    """Utility function for concatenating a new Markov chain or trace with
    older ones when resuming a previous calculation.
    """
    return tf.nest.map_structure(lambda *parts: tf.concat(parts, axis=axis), *args)


def get_map_trace(target_log_prob_fn, state, n_iter=1000, save_every=10, callbacks=[]):
    optimizer = tf.optimizers.Adam()

    # @tf.function
    def minimize():
        flat_state = [var for sublist in state for var in sublist]
        optimizer.minimize(lambda: -target_log_prob_fn(*state), flat_state)

    state_trace, cb_trace = [], [[] for _ in callbacks]
    for i in range(n_iter):
        if i % save_every == 0:
            state_trace.append(state)
            for trace, cb in zip(cb_trace, callbacks):
                trace.append(cb(state).numpy())
        minimize()

    return state_trace, cb_trace


def get_best_map_state(map_trace, map_log_probs):
    # map_log_probs[0/1]: train/test log probability
    test_set_max_log_prob_idx = np.argmax(map_log_probs[1])
    # Return MAP params that achieved highest test set likelihood.
    return map_trace[test_set_max_log_prob_idx]


def get_nodes_per_layer(n_features, net_taper=(1, 0.5, 0.2, 0.1)):
    nodes_per_layer = [int(n_features * x) for x in net_taper]
    # Ensure the last layer has two nodes so that output can be split into
    # predictive mean and learned loss attenuation (see eq. (7) of
    # https://arxiv.org/abs/1703.04977) which the network learns individually.
    nodes_per_layer.append(2)
    return nodes_per_layer


# %%

# Define your CNN parameters
cnn_params = {
    "filter_1D": 4,
    "Kernel_size_1D": 3,
    "activation": "relu",
    "Dropout_1D": 0.1,
    "FC_layer1": 8,
    "FC_layer2": 4,
    "learning_rate": 0.01
}

# Load data
X_train = np.load(
    os.path.join("/home/jalcibar/Documents/Dropbox (MGEP)/PhD/Code/Probabilistic_Models/results/model_artifact/Data",
                 "X_train.npy"))
X_test = np.load(
    os.path.join("/home/jalcibar/Documents/Dropbox (MGEP)/PhD/Code/Probabilistic_Models/results/model_artifact/Data",
                 "X_test.npy"))
y_train = np.load(
    os.path.join("/home/jalcibar/Documents/Dropbox (MGEP)/PhD/Code/Probabilistic_Models/results/model_artifact/Data",
                 "y_train.npy"))
y_test = np.load(
    os.path.join("/home/jalcibar/Documents/Dropbox (MGEP)/PhD/Code/Probabilistic_Models/results/model_artifact/Data",
                 "y_test.npy"))

weight_prior = tfp.distributions.Normal(0, 0.2)
bias_prior = tfp.distributions.Normal(0, 0.2)

log_prob_tracers = (
    tracer_factory(X_train, y_train, cnn_params, X_train.shape[1:]),
    tracer_factory(X_test, y_test, cnn_params, X_train.shape[1:]),
)

# log_prob_tracers = (
#     tracer_factory(cnn_params, X_train.shape[1:], X_train, y_train),
#     tracer_factory(cnn_params, X_train.shape[1:], X_test, y_test)
# )

# Initialize the CNN parameters from priors
random_initial_state = get_random_initial_state(
    weight_prior, bias_prior, cnn_params, X_train.shape[1:]
)

# %% borrar
callbacks = log_prob_tracers
state_trace, cb_trace = [], [[] for _ in callbacks]
for i in range(100):
    if i % 10 == 0:
        state_trace.append(random_initial_state)
        for trace, cb in zip(cb_trace, callbacks):
            trace.append(cb(random_initial_state).numpy())

# %%
# # Finding the MAP using it possibly as a starting point for further MCMC sampling
print("Computing MAP")
start_time = time.time()
trace, log_probs = get_map_trace(
    target_log_prob_fn_factory(weight_prior, bias_prior, X_train, y_train, cnn_params, X_train.shape[1:]),
    random_initial_state,
    n_iter=3000,
    callbacks=log_prob_tracers,
)
end_time = time.time()
training_time = end_time - start_time  # Training time in seconds
print(f"Finding the MAP in {training_time:.2f} seconds.")

# MAP
print("Find MAP")
best_map_params = get_best_map_state(trace, log_probs)

# Run MCMC
print("Running MCMC")
bnn_log_prob_func = target_log_prob_fn_factory(weight_prior, bias_prior, X_train, y_train, cnn_params,
                                               X_train.shape[1:])

# Flattening the state if necessary
if isinstance(best_map_params[0], list):  # Assuming best_map_params is a list of lists
    flat_state = [item for sublist in best_map_params for item in sublist]
else:
    flat_state = best_map_params

start_time = time.time()
_, samples, _, _ = run_hmc(bnn_log_prob_func, sampler="hmc", step_size_adapter="simple", current_state=flat_state)
end_time = time.time()
training_time = end_time - start_time  # Training time in seconds
print(f"MCMC completed in {training_time:.2f} seconds.")

# Make predictions
hmc_y_pred, hmc_y_var = predict_from_chain(samples, X_test, cnn_params, X_train.shape[1:])

# %%
import matplotlib.pyplot as plt

# Ensure hmc_y_pred and hmc_y_var are NumPy arrays
hmc_y_pred = np.array(hmc_y_pred)
hmc_y_var = np.array(hmc_y_var)

# Compute the standard deviation (sqrt of variance)
hmc_y_std = np.sqrt(hmc_y_var)

# Indexes for plotting
x_indexes = np.arange(len(hmc_y_pred))

# Create the plot
plt.figure(figsize=(12, 7))

# Plot predictions
plt.plot(x_indexes, hmc_y_pred, 'bo-', label='HMC Predictions', markersize=5)

# Fill between for uncertainty
plt.fill_between(x_indexes, hmc_y_pred - hmc_y_std, hmc_y_pred + hmc_y_std, color='gray', alpha=0.5,
                 label='±1 std deviation')

# Plot actual values for comparison
plt.plot(x_indexes, y_test, 'r-', label='Actual Values', markersize=4)

# Add title and labels
plt.title('Comparison of HMC Predictions, Uncertainty, and Actual Values')
plt.xlabel('Index of Test Sample')
plt.ylabel('Value')

# Adding a legend to differentiate between plotted elements
plt.legend()

# Show the plot
plt.show()
