# forecast_meta/utils.py

import numpy as np
import pandas as pd

TARGET_COL = "target"

def train_test_split_time(df, test_size=0.2):
    """Temporal split: first (1-test) of data for training, last test% for testing."""
    split = int(len(df) * (1 - test_size))
    train = df.iloc[:split]
    test = df.iloc[split:]
    return train, test

def rmse(y_true, y_pred):
    """Root Mean Squared Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def create_lag_features(df, target_col, lags):
    """
    Add lag features for the target column.
    Example: for lag=1, adds column 'target_lag_1'.
    """
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)
    return df
