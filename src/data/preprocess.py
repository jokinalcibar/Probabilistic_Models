#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/18/24 at 09:39:40

@author: jalcibar
"""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def pad_cycle(group: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """
    Pads each group of data to the length of the longest cycle.

    Args:
        group (pd.DataFrame): A subgroup of the main dataframe, typically one cycle of data for a specific ID.
        df (pd.DataFrame): The main dataframe containing all groups, used to determine the maximum cycle length.

    Returns:
        pd.DataFrame: The input group padded with additional rows to match the longest cycle in the dataframe.
    """
    # Determine the maximum cycle length
    standard_length = df.groupby(['id', 'cycle']).size().max()
    # Calculate the amount of padding needed
    padding_size = standard_length - group.shape[0]
    if padding_size > 0:
        # Replicate the last row for padding
        last_row = group.iloc[-1:]
        padding = pd.concat([last_row] * padding_size, ignore_index=True)
        group = pd.concat([group, padding], ignore_index=True)
    return group


def reshape_data(df: pd.DataFrame,
                 group_columns: list[str],
                 features: list[str],
                 target: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reshapes data by grouping and then extracting features and target arrays.

    Args:
        df (pd.DataFrame): The original dataframe to be grouped and reshaped.
        group_columns (List[str]): The columns to group by.
        features (List[str]): The list of column names to be used as features.
        target (str): The column name to be used as target.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Tuple of arrays, first of features and second of target.
    """
    # Group the DataFrame by the specified columns
    grouped_df = df.groupby(group_columns)

    # Example of extracting features and target data
    # This will need to be adjusted based on specific reshaping and aggregation needs
    feature_array = np.array([group[features].values for _, group in grouped_df])
    target_array = np.array([group[target].iloc[0] for _, group in grouped_df])

    return feature_array, target_array


def normalize_data(X_train: np.ndarray, X_test: np.ndarray) -> (np.ndarray, np.ndarray):
    """Normalize the input data using MinMaxScaler.

    Args:
        X_train: Training data to fit the MinMaxScaler.
        X_test: Test data to be transformed using the fitted scaler.

    Returns:
        np.ndarray, np.ndarray: Normalized versions of X_train and X_test.
    """
    original_shape_train = X_train.shape
    original_shape_test = X_test.shape

    # Reshape arrays to 2D for normalization
    reshaped_train = X_train.reshape(-1, X_train.shape[-1])
    reshaped_test = X_test.reshape(-1, X_test.shape[-1])

    # Fit scaler on training data and transform both train and test data
    scaler = MinMaxScaler()
    normalized_train = scaler.fit_transform(reshaped_train)
    normalized_test = scaler.transform(reshaped_test)

    # Reshape back to original shapes
    return normalized_train.reshape(original_shape_train), normalized_test.reshape(original_shape_test)
