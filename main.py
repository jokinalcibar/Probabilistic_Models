#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/17/24 at 17:53:03

@author: jalcibar
"""
# mlflow ui --backend-store-uri "./results/mlruns"

# Mock modules for data loading, model building, training, and evaluation
# These should be replaced with actual implementation files/modules
import logging
import os
import pickle

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

import configs.config as cfg
from src.data.preprocess import pad_cycle, reshape_data, normalize_data
from src.models.Bayesian_Neural_Networks.BNN_MCD.mc_dropout import CNN
from src.utils.file_processing import delete_all_files


class Pipeline:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.dataset = None
        self.data_padded = None
        self.train_df = None
        self.test_df = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.params = None
        self.BCNN = None
        self.history = None
        self.losses = None
        self.predictions = None
        self.df_pred = None

        self.features = ["current_battery", "voltage_battery", "temp_battery", "time"]
        self.target = "capacity"

        self.train_battery_ids = ['B0006', 'B0007', 'B0018']
        self.test_battery_id = 'B0005'

    def load_data(self):
        self.logger.info("Loading data...")
        self.dataset = pd.read_csv(cfg.dataset_path)

    def preprocessing(self):
        self.logger.info("Preprocessing data...")

        # 1. Padding --> Apply the padding function to each cycle
        self.data_padded = self.dataset.groupby(['id', 'cycle']).apply(pad_cycle, self.dataset).reset_index(
            drop=True)

    def split_data(self):
        self.logger.info("Splitting data...")

        # Filter data for training and testing sets
        self.train_df = self.data_padded[self.data_padded['id'].isin(self.train_battery_ids)]
        self.train_df.reset_index(inplace=True, drop=True)
        self.test_df = self.data_padded[self.data_padded['id'] == self.test_battery_id]
        self.test_df.reset_index(inplace=True, drop=True)

        # Select features, split and reshape
        self.X_train, self.y_train = reshape_data(self.train_df, ['id', 'cycle'], self.features, self.target)
        self.X_test, self.y_test = reshape_data(self.test_df, ['id', 'cycle'], self.features, self.target)

        # Normalize values
        self.X_train, self.X_test = normalize_data(self.X_train, self.X_test)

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

    def model_training(self, train=True):
        self.logger.info("Training model...")
        self.params = {"filter_1D": 16, "filter_2D": 8, "filter_3D": 16,
                       "Kernel_size_1D": 3, "Kernel_size_2D": 2, "Kernel_size_3D": 2,
                       "padding": "same", "Initializer": "GlorotUniform",
                       "Dropout_1D": 0.1, "Dropout_2D": 0.05, "Dropout_3D": 0,
                       "FC_layer1": 16, "FC_layer2": 8, "epochs": 100, "batch_size": 16, "optimizer": "Adam",
                       "activation": "relu", "learning_rate": 0.01, "betas": (0.8, 0.99), "weight_decay": 1e-6,
                       "loss": "gaussian_nll", "mc_inference": 200
                       }

        self.BCNN = CNN(input_shape=self.X_train.shape[1:], params=self.params)

        if train:
            # Train the model
            self.history = self.BCNN.train_model(X_train=self.X_train, Y_train=self.y_train,
                                                 check_path=cfg.checkpoint_path, history_path=cfg.history_path)
        else:
            # Load weights
            self.BCNN.model.load_weights(cfg.checkpoint_path)
            # print('Model Weights:', self.BCNN.model.get_weights())
            # Load History
            with open(cfg.history_path, "rb") as file_pi:
                self.history = pickle.load(file_pi)

    def model_evaluation(self):
        self.logger.info("Evaluating model...")

        # Delete results path images to save the new ones
        delete_all_files(cfg.results_path)

        # Evaluate testing data
        self.predictions = self.BCNN.evaluate_model(self.X_test)

        # Create a dataframe with different metrics
        self.df_pred['Battery'] = self.test_df['id'].unique()[0]
        self.df_pred['Cycle'] = self.test_df['cycle'].unique()
        self.df_pred = pd.DataFrame(self.predictions)
        self.df_pred['actual'] = np.squeeze(self.y_test)

    def save_model(self):
        self.logger.info("Saving model...")
        pass

    def save_artifacts(self):
        self.logger.info("Saving additional artifacts...")
        pass


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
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

    with mlflow.start_run(experiment_id=experiment_id, run_name=cfg.mlflow_run_name):
        pipeline = Pipeline()
        pipeline.load_data()
        pipeline.preprocessing()
        pipeline.split_data()
        pipeline.mlflow_save_data()
        pipeline.model_training(train=False)
        pipeline.model_evaluation()
        # pipeline.save_model()
        # pipeline.save_artifacts()
