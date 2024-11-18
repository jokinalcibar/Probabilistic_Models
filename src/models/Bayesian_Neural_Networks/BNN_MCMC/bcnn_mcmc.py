#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/19/24 at 12:34:27

@author: jalcibar
"""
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

    def joint_log_prob(self, X_train, Y_train, get_mean, *model_params):
        # Apply prior distributions to model parameters
        prior = tfd.JointDistributionNamed(dict(
            conv1_weight=tfd.Normal(loc=tf.zeros_like(model_params[0]), scale=tf.ones_like(model_params[0])),
            conv1_bias=tfd.Normal(loc=tf.zeros_like(model_params[1]), scale=tf.ones_like(model_params[1])),
            dense1_weight=tfd.Normal(loc=tf.zeros_like(model_params[2]), scale=tf.ones_like(model_params[2])),
            dense1_bias=tfd.Normal(loc=tf.zeros_like(model_params[3]), scale=tf.ones_like(model_params[3])),
            dense2_weight=tfd.Normal(loc=tf.zeros_like(model_params[4]), scale=tf.ones_like(model_params[4])),
            dense2_bias=tfd.Normal(loc=tf.zeros_like(model_params[5]), scale=tf.ones_like(model_params[5])),
        ))

        # Likelihood of the data given the model parameters
        model = self.model
        model.set_weights(model_params)
        # rv_y = tfd.Normal(loc=model(X_train), scale=1.0)  # Assuming fixed scale for simplicity
        rv_y = model(X_train)

        if get_mean:
            return prior.log_prob(model_params) + tf.reduce_mean(rv_y.log_prob(Y_train))
        return prior.log_prob(model_params) + tf.reduce_sum(rv_y.log_prob(Y_train))

    def run_mcmc(self, X_train, Y_train, step_size=0.01, num_leapfrog_steps=10, num_burnin_steps=1000,
                 num_adaptation_steps=800, num_results=1000, num_steps_between_results=0,
                 current_state=None, seed=123, resume=None):

        model_weights = self.model.get_weights()
        eager_tensors = [tf.convert_to_tensor(p, dtype=tf.float64) for p in model_weights]
        # Flatten each ndarray and convert to tensor with dtype float64
        # model_params = [tf.convert_to_tensor(p.flatten(), dtype=tf.float64) for p in model_weights]
        init_state = eager_tensors

        # # Flatten the model parameters for MCMC
        # model_params = [p.flatten() for p in self.model.get_weights()]
        # print("Type of model_params[0]:", type(model_params[0]))
        # # model_params = [jnp.array(p).flatten() for p in self.model.get_weights()]
        # init_state = model_params

        # Define the transition kernel
        kernel = tfc.HamiltonianMonteCarlo(
            target_log_prob_fn=lambda *params: self.joint_log_prob(X_train, Y_train, *params),
            step_size=step_size,
            num_leapfrog_steps=num_leapfrog_steps)

        # Add adaptation for step size
        adaptive_hmc = tfp.mcmc.SimpleStepSizeAdaptation(
            inner_kernel=kernel,
            num_adaptation_steps=int(num_burnin_steps * 0.8),
            target_accept_prob=np.float64(.65))

        # Run the MCMC chain
        samples, is_accepted, final_kernel_results = tfc.sample_chain(
            kernel=adaptive_hmc,
            current_state=init_state,
            num_results=num_results,
            # previous_kernel_results=prev_kernel_results,
            num_steps_between_results=num_steps_between_results,
            num_burnin_steps=num_burnin_steps,
            trace_fn=lambda _, pkr: pkr.inner_results.is_accepted,
            return_final_kernel_results=True)

        return samples, is_accepted, final_kernel_results

    def evaluate_model(self, X_test, samples):
        """ Predict using the posterior samples of the parameters and calculate uncertainty. """
        num_samples = len(samples)
        predictions = []
        aleatoric_variances = []

        # Iterate over all MCMC samples
        for i in range(num_samples):
            # Set the model weights to the current sample
            self.model.set_weights(
                [np.reshape(samples[i][j], self.model.weights[j].shape) for j in range(len(self.model.weights))])
            output = self.model.predict(X_test)
            mean = output[:, 0]
            log_variance = output[:, 1]
            variance = np.exp(log_variance)  # Convert log-variance to variance
            predictions.append(mean)
            aleatoric_variances.append(variance)

        predictions = np.array(predictions)  # Shape: (num_samples, num_test_samples)
        aleatoric_variances = np.array(aleatoric_variances)  # Shape: (num_samples, num_test_samples)

        prediction_mean = np.mean(predictions, axis=0)
        epistemic_variance = np.var(predictions, axis=0)
        aleatoric_variance = np.mean(aleatoric_variances, axis=0)
        total_variance = epistemic_variance + aleatoric_variance

        return {
            'Pred_mean': prediction_mean,
            'Epistemic': np.sqrt(epistemic_variance),
            'Aleatoric': np.sqrt(aleatoric_variance),
            'Total_Unc': np.sqrt(total_variance)
        }


# %%
params = {"filter_1D": 16, "filter_2D": 8, "filter_3D": 16,
          "Kernel_size_1D": 3, "Kernel_size_2D": 2, "Kernel_size_3D": 2,
          "padding": "same", "Initializer": "GlorotUniform",
          "Dropout_1D": 0.1, "Dropout_2D": 0.1, "Dropout_3D": 0,
          "FC_layer1": 16, "FC_layer2": 8, "epochs": 100, "batch_size": 32, "optimizer": "Adam",
          "activation": "relu", "learning_rate": 0.01, "betas": (0.8, 0.99), "weight_decay": 1e-6,
          "loss": "gaussian_nll", "mc_inference": 100
          }

train, test = tf.keras.datasets.boston_housing.load_data()
X_train, y_train, X_test, y_test = [arr.astype("float32") for arr in [*train, *test]]
