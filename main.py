#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/17/24 at 17:53:03

@author: jalcibar
"""
# mlflow ui --backend-store-uri "./results/mlruns"
# mlflow gc --backend-store-uri "./results/mlruns"

import argparse
# Mock modules for data loading, model building, training, and evaluation
# These should be replaced with actual implementation files/modules
import logging
import os
import pickle
import time

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

import configs.config as cfg
from src.data.preprocess import pad_cycle, reshape_data, normalize_data
from src.evaluation.metrics import get_prob_metrics_cap
from src.evaluation.plots import metrics_image, plot_history, total_uncertainty_cap, uncertainty_pred_cap, \
    model_cal_sharp, plot_histories
# from src.models.Bayesian_Neural_Networks.BNN_MCMC.bcnn_mcmc_v2 import BCNN_MCMC
from src.models.Bayesian_Neural_Networks.BNN_DE.bcnn_de import CNN_DeepEnsemble
from src.models.Bayesian_Neural_Networks.BNN_LA.bcnn_la import CNN_LA
from src.models.Bayesian_Neural_Networks.BNN_MCD.mc_dropout import CNN_MCD
from src.models.Bayesian_Neural_Networks.BNN_VI.bcnn_flipout import BCNN_VI_FO
from src.models.Bayesian_Neural_Networks.BNN_VI.bcnn_reparam import BCNN_VI_LRT
# from src.models.Bayesian_Neural_Networks.BNN_LA.test import CNN
from src.models.Gaussian_Processes.Deep_GP.deep_gp import DeepGP
from src.models.Gaussian_Processes.Standard_GP.gp import GP
from src.utils.file_processing import delete_all_files


class Pipeline:
    def __init__(self, model_type, training):
        self.logger = logging.getLogger(__name__)
        self.model_type = model_type
        self.train = training
        self.dataset = None
        self.data_padded = None
        self.train_df = None
        self.test_df = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.params = None
        self.pred_model = None
        self.history = None
        self.losses = None
        self.predictions = None
        self.df_pred = None
        self.acc = None
        self.cal = None
        self.sharp = None
        self.score = None
        self.training_time = None
        self.testing_time = None

        if self.model_type in ["MCD", "VI_LRT", "VI_FO", "DE", "DGP", "LA"]:
            self.features = ["current_battery", "voltage_battery", "temp_battery", "time"]

        if self.model_type in ["GP"]:
            self.features = ["cycle"]

        self.target = "capacity"

        self.train_battery_ids = ['B0006', 'B0007', 'B0018']
        self.test_battery_id = 'B0005'

    def load_data(self):
        self.logger.info("Loading data...")
        self.dataset = pd.read_csv(cfg.dataset_path)

    def preprocessing(self, proccesing=True):
        self.logger.info("Preprocessing data...")

        if proccesing:
            # 1. Padding --> Apply the padding function to each cycle
            self.data_padded = self.dataset.groupby(['id', 'cycle']).apply(pad_cycle, self.dataset).reset_index(
                drop=True)
            # self.data_padded.save in path cfg.processed_data_path
            self.data_padded.to_csv(cfg.processed_data_path, index=False)
        else:
            self.data_padded = pd.read_csv(cfg.processed_data_path)

    def split_data(self):
        self.logger.info("Splitting data...")

        # Filter data for training and testing sets
        self.train_df = self.data_padded[self.data_padded['id'].isin(self.train_battery_ids)]
        self.train_df.reset_index(inplace=True, drop=True)
        self.test_df = self.data_padded[self.data_padded['id'] == self.test_battery_id]
        self.test_df.reset_index(inplace=True, drop=True)

        if self.model_type in ["MCD", "VI_LRT", "VI_FO", "DE", "DGP", "LA"]:
            # Select features, split and reshape
            self.X_train, self.y_train = reshape_data(self.train_df, ['id', 'cycle'], self.features, self.target)
            self.X_test, self.y_test = reshape_data(self.test_df, ['id', 'cycle'], self.features, self.target)

            # Normalize values
            self.X_train, self.X_test = normalize_data(self.X_train, self.X_test)

        if self.model_type in ["GP"]:
            # Aggregating data for each cycle per battery ID
            aggregated_train = self.train_df.groupby(['id', 'cycle']).agg({
                'capacity': 'first'  # First value (assuming it doesn't change per cycle)
            }).reset_index()

            aggregated_test = self.test_df.groupby(['id', 'cycle']).agg({
                'capacity': 'first'  # First value (assuming it doesn't change per cycle)
            }).reset_index()

            self.X_train = aggregated_train[self.features].to_numpy()
            self.y_train = aggregated_train[self.target].to_numpy()

            self.X_test = aggregated_test[self.features].to_numpy()
            self.y_test = aggregated_test[self.target].to_numpy()

    def mlflow_save_data(self):
        #  Save train and test data for mlflow
        np.save(os.path.join(cfg.data_path, "X_train.npy"), self.X_train)
        np.save(os.path.join(cfg.data_path, "X_test.npy"), self.X_test)
        np.save(os.path.join(cfg.data_path, "y_train.npy"), self.y_train)
        np.save(os.path.join(cfg.data_path, "y_test.npy"), self.y_test)
        # Load data
        # X_train = np.load(os.path.join(cfg.data_path, "X_train.npy"))
        # X_test = np.load(os.path.join(cfg.data_path, "X_test.npy"))
        # y_train = np.load(os.path.join(cfg.data_path, "y_train.npy"))
        # y_test = np.load(os.path.join(cfg.data_path, "y_test.npy"))

    def model_training(self):
        self.logger.info("Training model...")

        self.params = {"filter_1D": 16, "filter_2D": 8, "filter_3D": 16,
                       "Kernel_size_1D": 3, "Kernel_size_2D": 2, "Kernel_size_3D": 2,
                       "padding": "same", "Initializer": "GlorotUniform",
                       "Dropout_1D": 0.1, "Dropout_2D": 0.1, "Dropout_3D": 0,
                       "FC_layer1": 16, "FC_layer2": 8, "epochs": 100, "batch_size": 32, "optimizer": "Adam",
                       "activation": "relu", "learning_rate": 0.01, "betas": (0.8, 0.99), "weight_decay": 1e-6,
                       "loss": "gaussian_nll", "mc_inference": 100
                       }

        # Start timing
        start_time = time.time()

        if self.model_type in ["MCD", "VI_LRT", "VI_FO", "DGP", "LA"]:

            if self.model_type == "MCD":
                self.logger.info("Training CNN with Monte Carlo Dropout")
                self.pred_model = CNN_MCD(X_train=self.X_train, params=self.params)
                # self.pred_model = CNN(X_train=self.X_train, params=self.params)

            elif self.model_type == "VI_LRT":
                self.logger.info("Training BCNN with Variational Inference --> ReparametrizationTrick")
                self.pred_model = BCNN_VI_LRT(X_train=self.X_train, params=self.params)

            elif self.model_type == "VI_FO":
                self.logger.info("Training BCNN with Variational Inference --> Flipout")
                self.pred_model = BCNN_VI_FO(X_train=self.X_train, params=self.params)

            elif self.model_type == "DGP":
                self.logger.info("Training Deep Gaussian Process")
                self.pred_model = DeepGP(X_train=pipeline.X_train, params=pipeline.params)

            elif self.model_type == "LA":
                self.logger.info("Training BCNN with Laplace aproximation")
                self.pred_model = CNN_LA(X_train=pipeline.X_train, params=pipeline.params)

            if self.train:

                self.history = self.pred_model.train_model(X_train=self.X_train, Y_train=self.y_train,
                                                           check_path=cfg.checkpoint_path,
                                                           history_path=cfg.history_path)
            else:
                self.pred_model.model.load_weights(cfg.checkpoint_path)
                with open(cfg.history_path, "rb") as file_pi:
                    self.history = pickle.load(file_pi)

        elif self.model_type == "MCMC":
            self.logger.warning("MCMC model not implemented yet.")
            # Implement MCMC model here when available

        elif self.model_type == "DE":
            self.logger.info("Training Deep Ensembles of CNN")
            self.pred_model = CNN_DeepEnsemble(self.X_train, self.params, num_models=5)

            if self.train:
                self.history = self.pred_model.train_models(X_train=self.X_train, Y_train=self.y_train,
                                                            check_path=cfg.checkpoint_path,
                                                            history_path=cfg.history_path)
            else:
                for i, m in enumerate(self.pred_model.models):
                    m.load_weights(f"{cfg.checkpoint_path}_model_{i}")
                with open(cfg.history_path, "rb") as file_pi:
                    self.history = pickle.load(file_pi)


        elif self.model_type == "GP":
            self.logger.info("Training Gaussian Process")
            self.pred_model = GP(self.X_train, self.params)
            self.pred_model.train_model(self.y_train, check_path=cfg.checkpoint_path)

        # End timing
        end_time = time.time()
        self.training_time = end_time - start_time  # Training time in seconds
        self.logger.info(f"Training completed in {self.training_time:.2f} seconds.")

    def model_evaluation(self):
        self.logger.info("Evaluating model...")

        # Delete results path images to save the new ones
        delete_all_files(cfg.results_path)

        if self.model_type in ["MCD", "VI_LRT", "VI_FO", "MCMC", "DE", "GP", "DGP", "LA"]:
            if self.model_type == "DE":
                start_time = time.time()
                self.predictions = self.pred_model.evaluate_ensemble(self.X_test)
            elif self.model_type == "GP":
                start_time = time.time()
                self.predictions = self.pred_model.evaluate_model(self.X_test, self.y_train)
            elif self.model_type == "DGP":
                start_time = time.time()
                self.predictions = self.pred_model.evaluate_model(self.X_test)
            elif self.model_type == "MCMC":
                start_time = time.time()
                self.logger.warning("MCMC evaluation not implemented yet.")
            elif self.model_type == "LA":
                start_time = time.time()
                self.predictions = self.pred_model.evaluate_model(self.X_test,
                                                                  num_samples=self.params["mc_inference"])
            else:
                start_time = time.time()
                self.predictions = self.pred_model.evaluate_model(self.X_test,
                                                                  mc_iterations=self.params["mc_inference"])

            # End timing
            end_time = time.time()
            self.testing_time = end_time - start_time  # Testing time in seconds

        self.df_pred = pd.DataFrame(self.predictions)
        self.df_pred['Battery'] = self.test_df['id'].unique()[0]
        self.df_pred['Cycle'] = self.test_df['cycle'].unique()
        self.df_pred['Actual'] = np.squeeze(self.y_test)

        columns = ['Battery', 'Cycle'] + list(self.predictions.keys()) + ['Actual']
        self.df_pred = self.df_pred[columns]

        self.logger.info(f"Evaluation completed in {self.testing_time:.2f} seconds.")

    def get_metrics(self):
        self.logger.info("Getting metrics...")

        if self.model_type in ["MCD", "VI_LRT", "VI_FO", "DE", "GP", "DGP", "LA"]:
            self.acc, self.cal, self.sharp, self.score = get_prob_metrics_cap(self.df_pred)
            self.acc["mse"] = ((self.df_pred['Actual'] - self.df_pred['Pred_mean']) ** 2).mean()

            # Model-specific plotting
            if self.model_type == "DE":
                plot_histories(self.history, cfg.img_path)
            elif self.model_type != "GP":  # Ensure GP does not use generic plotting if not intended
                plot_history(self.history, cfg.img_path)

            # Generate and save images for each set of metrics
            metrics_image(self.acc, cfg.results_path + "/accuracy_metrics.png")
            metrics_image(self.cal, cfg.results_path + "/calibration_metrics.png")
            metrics_image(self.sharp, cfg.results_path + "/sharpness_metrics.png")
            metrics_image(self.score, cfg.results_path + "/score_metrics.png")

            # Functions applicable to all prob_metric_models
            total_uncertainty_cap(self.df_pred, cfg.img_path)
            model_cal_sharp(self.df_pred, cfg.img_path)

            # Uncertainty prediction capabilities specific to certain probabilistic models
            if self.model_type in ["MCD", "VI_LRT", "VI_FO", "LA"]:
                uncertainty_pred_cap(self.df_pred, cfg.img_path)

        elif self.model_type == "MCMC":
            self.logger.warning("MCMC metrics not implemented yet.")

    def mlflow_save_params_metrics(self):
        self.logger.info("Saving params...")

        # Log parameters
        mlflow.log_param("features", self.features)
        mlflow.log_param("target", self.target)
        mlflow.log_params(self.params)

        # Log metric
        mlflow.log_metric(f"test_mae", self.acc['mae'].values[0])
        mlflow.log_metric(f"test_mse", self.acc['mse'].values[0])
        mlflow.log_metric(f"test_crps", self.score['crps'].values[0])
        mlflow.log_metric(f"test_nll", self.score['nll'].values[0])

        # Log training and testing times
        mlflow.log_metric("training_time", self.training_time)
        mlflow.log_metric("testing_time", self.testing_time)

    def mlflow_save_artifacts(self):
        self.logger.info("Saving additional artifacts...")
        # Log Results
        mlflow.log_artifact(f"{cfg.results_path}")
        # Log Models
        mlflow.log_artifact(f"{cfg.model_artifacts_path}")


def parse_arguments():
    parser = argparse.ArgumentParser(description='Run the battery degradation prediction pipeline.')
    parser.add_argument('--model', type=str, choices=['MCD', 'VI_LRT', 'VI_FO', 'MCMC', 'DE', 'GP', 'DGP', 'LA'],
                        required=True, help='Type of model to use')
    parser.add_argument('--train', action='store_true', help='Train the model (default is to load pre-trained model)')
    return parser.parse_args()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    # args = parse_arguments()

    # set the tracking uri to log runs on a tracking server
    mlflow.set_tracking_uri(cfg.remote_server_uri)
    # Initi Mlflow client
    client = MlflowClient()

    # If the project does not exists, it creates a new one
    try:
        # Creates a new experiment
        experiment_id = client.create_experiment(cfg.registered_model_name)
    # If the project already exists, it is taken the project id
    except MlflowException:
        # Retrieves the experiment id from the already created project
        experiment_id = client.get_experiment_by_name(cfg.registered_model_name).experiment_id

    model = "LA"
    train = True

    # with mlflow.start_run(experiment_id=experiment_id, run_name=f"{args.model}"):
    with mlflow.start_run(experiment_id=experiment_id, run_name=f"{cfg.mlflow_run_name}"):
        pipeline = Pipeline(model, train)
        pipeline.load_data()
        pipeline.preprocessing(proccesing=False)
        pipeline.split_data()
        pipeline.mlflow_save_data()
        pipeline.model_training()
        pipeline.model_evaluation()
        pipeline.get_metrics()
        pipeline.mlflow_save_params_metrics()
        pipeline.mlflow_save_artifacts()


