#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/19/23 at 17:11:19

@author: jalcibar
"""

import numpy as np
import pandas as pd
# Import Uncertainty Toolbox
import uncertainty_toolbox as uct
from scipy.stats import norm

import tensorflow as tf
import tensorflow_probability as tfp

tfd = tfp.distributions

from tqdm import tqdm


def get_metrics(df_pred):
    """
    Calculate metrics for uncertainty toolbox.

    Parameters:
    df_pred (pd.Dataframe): True labels, Prediction.

    Returns:
    Dataframe:
    """

    df_result = pd.DataFrame()
    df_result["id"] = df_pred['id'].unique()
    for log in tqdm(df_pred['id'].unique()):
        df = df_pred[df_pred['id'] == log]
        df.reset_index(inplace=True, drop=True)
        metrics = uct.metrics.get_all_metrics(df["Pred_mean"].to_numpy(), df["Epistemic"].to_numpy(),
                                              df["Actual"].to_numpy())
        df = pd.concat([df, metrics], axis=1)
    return df_result


def get_prob_metrics_cnn(df_pred):
    """
       Calculate Mean Absolute Error (MAE), Root Mean Square Error (RMSE).

       Parameters:
       df_pred (pd.Dataframe): True labels, Prediction.

       Returns:
       Dataframe: MAE, RMSE.
       """

    accuracy_list = []
    calibration_list = []
    sharpness_list = []
    scoring_list = []
    df_result = pd.DataFrame()
    df_result["id"] = df_pred['id'].unique()
    for log in tqdm(df_pred['id'].unique()):
        df = df_pred[df_pred['id'] == log]
        std = df['Epistemic']
        df.reset_index(inplace=True, drop=True)
        metrics = uct.metrics.get_all_metrics(df["Pred_mean"].values[::], std.values[::],
                                              df["Actual"].values[::])

        accuracy_list.append(metrics["accuracy"])
        calibration_list.append(metrics["avg_calibration"])
        sharpness_list.append(metrics["sharpness"])
        scoring_list.append(metrics["scoring_rule"])

    df_acc = pd.DataFrame(accuracy_list)
    df_acc = pd.concat([df_result, df_acc], axis=1)
    df_cal = pd.DataFrame(calibration_list)
    df_cal = pd.concat([df_result, df_cal], axis=1)
    df_sharp = pd.DataFrame(sharpness_list)
    df_sharp = pd.concat([df_result, df_sharp], axis=1)
    df_score = pd.DataFrame(scoring_list)
    df_score = pd.concat([df_result, df_score], axis=1)

    return df_acc, df_cal, df_sharp, df_score


def get_prob_metrics_cap(df_pred):
    """
       Calculate Mean Absolute Error (MAE), Root Mean Square Error (RMSE).

       Parameters:
       df_pred (pd.Dataframe): True labels, Prediction.

       Returns:
       Dataframe: MAE, RMSE.
       """
    df_result = pd.DataFrame()
    df_result["Battery"] = [df_pred['Battery'][0]]
    std = df_pred['Total_Unc']
    metrics = uct.metrics.get_all_metrics(df_pred["Pred_mean"].values[::], std.values[::],
                                          df_pred["Actual"].values[::])

    df_acc = pd.DataFrame(metrics["accuracy"], index=[0])
    df_acc = pd.concat([df_result, df_acc], axis=1)
    df_cal = pd.DataFrame(metrics["avg_calibration"], index=[0])
    df_cal = pd.concat([df_result, df_cal], axis=1)
    df_sharp = pd.DataFrame(metrics["sharpness"], index=[0])
    df_sharp = pd.concat([df_result, df_sharp], axis=1)
    df_score = pd.DataFrame(metrics["scoring_rule"], index=[0])
    df_score = pd.concat([df_result, df_score], axis=1)

    return df_acc, df_cal, df_sharp, df_score


def get_picp_mpiw(df_pred):
    """
    Calculate Prediction Interval Coverage Probability (PICP), Mean Prediction Interval Width (MPIW).

    Parameters:
    df_pred (pd.Dataframe): True labels, lower_bound,upper_bound.

    Returns:
    Dataframe: PICP, MPIW.
    """
    picp_list = []
    mpiw_list = []
    df_result = pd.DataFrame()
    df_result["id"] = df_pred['id'].unique()
    for log in tqdm(df_pred['id'].unique()):
        df = df_pred[df_pred['id'] == log]
        df.reset_index(inplace=True, drop=True)
        # Check if each true value falls within the corresponding prediction interval
        covered = (df["Pred_mean"] - df["Total_Unc"] <= df["Actual"]) & (
                df["Actual"] <= df["Pred_mean"] + df["Total_Unc"])
        # Calculate the proportion of covered true values
        picp_list.append(covered.mean().round(5))
        # Calculate the width of each prediction interval
        mpiw_list.append(df["Total_Unc"].mean().round(5))
    df_result["PICP"] = picp_list
    df_result["MPIW"] = mpiw_list
    return df_result


def get_picp_mpiw_cap(df_pred):
    """
    Calculate Prediction Interval Coverage Probability (PICP), Mean Prediction Interval Width (MPIW).
    Parameters:
    df_pred (pd.Dataframe): True labels, lower_bound,upper_bound.
    Returns:
    Dataframe: PICP, MPIW.
    """
    df_result = pd.DataFrame()
    df_result["id"] = [df_pred["Battery"][0]]
    # Check if each true value falls within the corresponding prediction interval
    covered = (df_pred["Pred_mean"] - df_pred["Total_Unc"] <= df_pred["Actual"]) & (
            df_pred["Actual"] <= df_pred["Pred_mean"] + df_pred["Total_Unc"])
    df_result["PICP"] = [covered.mean()]
    df_result["MPIW"] = [df_pred["Total_Unc"].mean()]
    return df_result


def degradation_diagnostic(df_interval):
    """
    Calculate the degradation rate

    Parameters:
    df_interval (pd.Dataframe): Prediction Interval Coverage Probability (PICP)

    Returns:
    df_interval (pd.Dataframe): Degradation Rate
    """

    def label_picp(picp):
        if picp >= .9:
            return "OK"
        elif .75 <= picp < .9:
            return "Medium"
        else:
            return "NOK"

    # Apply the function to create the 'Aging_rate' column
    df_interval["Aging_rate"] = df_interval['PICP'].apply(label_picp)
    return df_interval


def crps_gaussian(df_pred):
    """
    Calculate the Continuous Ranked Probability Score

    Parameters:
    df_pred (pd.Dataframe): ID, True label
    mu (): Expected value of the predicted distribution
    sigma (): Standard Deviation the predicted distribution

    Returns:
    crps_gauss (ndarray): Continuous Ranked Probability Score
    """
    crps_mu_list = []
    crps_std_list = []
    df_result = pd.DataFrame()
    df_result["id"] = df_pred['id'].unique()
    for log in tqdm(df_pred['id'].unique()):
        df = df_pred[df_pred['id'] == log]
        df.reset_index(inplace=True, drop=True)
        std = df['Epistemic']
        sx = (df["Actual"].values - df["Pred_mean"]) / std
        # the actual crps
        crps_gauss = std * (sx * (2 * norm.cdf(sx) - 1) + 2 * norm.pdf(sx) - 1 / np.sqrt(np.pi))
        crps_mu_list.append(crps_gauss.mean())
        crps_std_list.append(crps_gauss.std())
    df_result["CRPS_mu"] = crps_mu_list
    df_result["CRPS_std"] = crps_std_list
    return df_result


def mu_s_ep_al_from_model(model, X, num_forward_pass=100):
    """
    Calculates the mean (mu), standard deviation (sigma), epistemic uncertainty (ep),
    and aleatoric uncertainty (al) of predictions from a probabilistic model using
    multiple forward passes.

    This function performs multiple forward passes through the model with the same input
    data to simulate prediction uncertainty. It returns the average prediction (mu),
    the combined uncertainty (sigma) as the square root of the sum of the squares of epistemic
    and aleatoric uncertainties, along with the individual epistemic and aleatoric uncertainties.

    :param model: The probabilistic model used for prediction. This model should have a
                  mean() and stddev() method for its output distribution.
    :type model: Any model that meets the above criteria.
    :param X: Input data for the model. The shape and data type depend on the model's requirements.
    :type X: numpy.ndarray or similar
    :param num_forward_pass: The number of forward passes to simulate, defaults to 100.
                             Increasing this number can provide a better estimation of uncertainty but at the cost of computation time.
    :type num_forward_pass: int, optional

    :return: A tuple containing the average predictions (mu), the combined uncertainty (sigma),
             the epistemic uncertainty (ep), and the aleatoric uncertainty (al).
    :rtype: Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
    """

    y_hat_dist = []
    y_sd_dist = []
    for _ in tqdm(range(num_forward_pass)):
        y_pred_dist = model(X)
        y_hat_dist.append(y_pred_dist.mean().numpy().flatten())
        y_sd_dist.append(y_pred_dist.stddev().numpy().flatten())

    avg_mu = np.mean(np.array(y_hat_dist), axis=0)
    ep = np.std(np.array(y_hat_dist), axis=0)
    al = np.mean(np.array(y_sd_dist), axis=0)
    avg_sigma = (np.squeeze(ep) ** 2 + np.squeeze(al) ** 2) ** 0.5
    return avg_mu, avg_sigma, ep, al



def calculate_bnn_variance(model, input_data):
    """
     Calculates the variance of a Bayesian Neural Network (BNN) output
    using the Law of Total Variance.

    :param model: A TensorFlow Probability model representing the BNN.
    :type model: tensorflow.keras.Model or compatible type
    :param input_data: The input data to feed into the BNN model.
    :type input_data: tf.Tensor or compatible type
    :return: The calculated variance of the BNN's output.
    :rtype: tf.Tensor

    This function predicts with the BNN model to obtain a distribution over outputs
    for the given input data. It calculates the expected variance of these outputs
    and the variance of their expected values. Finally, it applies the Law of Total
    Variance to compute the total variance of the BNN's output.
    """
    # Predict with the BNN model to get a distribution over outputs
    output_distribution = model(input_data)

    # Ensure the output is a distribution
    if not isinstance(output_distribution, tfd.Distribution):
        raise ValueError("Model output is not a TensorFlow Probability Distribution.")

    # Calculate the expected variance (E[Var(Y|X)])
    expected_variance = tf.reduce_mean(output_distribution.variance())

    # Calculate the variance of the expected values (Var(E[Y|X]))
    variance_of_expected = tf.math.reduce_variance(output_distribution.mean())

    # Apply the Law of Total Variance: Var(Y) = E[Var(Y|X)] + Var(E[Y|X])
    total_variance = expected_variance + variance_of_expected

    return total_variance

