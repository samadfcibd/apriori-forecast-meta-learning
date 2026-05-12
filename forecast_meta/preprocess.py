# forecast_meta/preprocess.py

import numpy as np
import pandas as pd
from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

class OutlierClipper(BaseEstimator, TransformerMixin):
    """
    Clips each feature to +/- z_thresh * std from the mean to reduce outliers.
    """
    def __init__(self, z_thresh=3.0):
        self.z_thresh = z_thresh

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        means = np.mean(X, axis=0)
        stds = np.std(X, axis=0)
        X_clip = np.clip(X, means - self.z_thresh*stds, means + self.z_thresh*stds)
        return X_clip

class LagFeatureAdder(BaseEstimator, TransformerMixin):
    """
    Adds lag features for the last column of X (assumed target or similar).
    """
    def __init__(self, lag=1):
        self.lag = lag

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X)
        df[f'lag_{self.lag}'] = df.iloc[:, -1].shift(self.lag)
        df = df.fillna(method='ffill')  # forward fill to avoid backward leakage
        return df.values

# Example pipeline:
# from sklearn.pipeline import Pipeline
# pipeline = Pipeline([
#     ('impute', SimpleImputer(strategy='mean')),
#     ('clip', OutlierClipper(z_thresh=2.5)),
#     ('scale', StandardScaler()),
#     ('lag1', LagFeatureAdder(lag=1)),
# ])
