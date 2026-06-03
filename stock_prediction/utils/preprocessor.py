"""
Data preprocessing module for model training.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

FEATURE_COLS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Returns",
    "Log_Returns",
    "MA5",
    "MA10",
    "MA20",
    "MA50",
    "Std5",
    "Std20",
    "Momentum",
    "Volume_Ratio",
    "High_Low_Pct",
    "Open_Close_Pct",
]


def preprocess_data(df, test_size=0.2):
    """
    Preprocess data with MinMaxScaler and temporal train/test split.

    Args:
        df (pd.DataFrame): Data with all features
        test_size (float): Proportion of test data

    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler, feature_cols)
    """
    try:
        # Create features and target
        X = df[FEATURE_COLS].values
        y = df["Target"].values

        # Temporal split (no shuffle)
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # MinMaxScaler on training data only
        scaler = MinMaxScaler(feature_range=(0, 1))
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test, scaler, FEATURE_COLS

    except Exception as e:
        raise Exception(f"Error in preprocessing: {str(e)}")


def create_features(df):
    """
    Create features dataframe with only available FEATURE_COLS.

    Args:
        df (pd.DataFrame): Original dataframe

    Returns:
        pd.DataFrame: Dataframe with only available features
    """
    available_cols = [col for col in FEATURE_COLS if col in df.columns]
    return df[available_cols].copy()
