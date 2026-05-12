# forecast_meta/forecaster.py

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, mean_absolute_error
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

TARGET_COL = "target"

def evaluate_pipeline(config, data_df):
    """
    Run the forecasting pipeline specified in config on data_df.
    Returns a dict with performance metrics and meta-features.
    """
    df = data_df.copy()

    # Filter external features based on config
    if 'include_social' in config and not config['include_social']:
        if 'social_index' in df.columns:
            df = df.drop(columns=['social_index'])
    if 'include_meta' in config and not config['include_meta']:
        # Drop metadata columns (e.g., card info). For simplicity drop 'card_id' if present.
        for col in ['card_id', 'card_name', 'rarity', 'set', 'hp']:
            if col in df.columns:
                df = df.drop(columns=[col])
    if 'include_weather' in config and not config['include_weather']:
        for col in ['temperature', 'weather_feature']:
            if col in df.columns:
                df = df.drop(columns=[col])
    if 'include_holiday' in config and not config['include_holiday']:
        if 'holiday' in df.columns:
            df = df.drop(columns=['holiday'])

    # Apply log transform if needed
    if config.get('log', False):
        df[TARGET_COL] = np.log1p(df[TARGET_COL])

    # Differencing for daily seasonality
    if config.get('diff24', False):
        df[TARGET_COL] = df[TARGET_COL].diff(24)
    
    # Drop any NaNs from differencing
    df = df.dropna().reset_index(drop=True)

    # Add lag features for target if requested
    if 'lags' in config and config['lags']:
        for lag in config['lags']:
            df[f"{TARGET_COL}_lag_{lag}"] = df[TARGET_COL].shift(lag)
        df = df.dropna().reset_index(drop=True)

    # Prepare feature matrix X and target y
    feature_cols = [
    col for col in df.columns
    if col not in [TARGET_COL, "Start date"]
    ]
    if feature_cols:
        X = df[feature_cols].values
    else:
        # No extra regressors: XGB will just use a constant or not be used for ARIMA
        X = None
    y = df[TARGET_COL].values

    # Split into train/test (80/20 temporal split)
    split = int(0.8 * len(y))
    y_train, y_test = y[:split], y[split:]
    if X is not None:
        X_train, X_test = X[:split], X[split:]
    else:
        X_train = X_test = None

    # Train model
    if config['model_name'] == 'arima':
        # Fit ARIMA or SARIMAX from statsmodels
        order = config.get('order', (1,0,1))
        seasonal = config.get('seasonal_order', None)
        if seasonal:
            mod = sm.tsa.SARIMAX(y_train, order=order, seasonal_order=seasonal,
                                 enforce_stationarity=False, enforce_invertibility=False)
        else:
            mod = ARIMA(y_train, order=order)
        res = mod.fit(disp=False)
        # Forecast
        y_pred = res.forecast(steps=len(y_test))
    else:
        # XGBoost or other ML model
        model: XGBRegressor = clone(config['model'])
        # Scale if needed
        if config.get('scale', False) and X_train is not None:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    # Compute metrics on test set
    rmse_val = mean_squared_error(y_test, y_pred, squared=False)
    mae_val  = mean_absolute_error(y_test, y_pred)

    # Compute naive baseline (persistence: last train value for each test point)【11†L657-L661】
    if len(y_test) > 0:
        # Create naive forecast: first prediction = last train value, then shift test by 1
        y_naive = np.concatenate(([y_train[-1]], y_test[:-1]))
        baseline_rmse = np.sqrt(mean_squared_error(y_test, y_naive))
    else:
        baseline_rmse = np.nan

    delta_rmse = baseline_rmse - rmse_val

    # Collect meta-features for the entire (training+test) series, for storage
    from forecast_meta.meta_features import build_meta_feature_row
    external_cols = [
        c for c in df.columns
        if c not in ["Start date", "target", "hour", "dayofweek", "month"]
    ]

    class DummyConfig:
        pass

    dummy = DummyConfig()

    dummy.use_external_features = config.get("include_weather", False)
    dummy.scale = config.get("scale", False)
    dummy.clip_outliers = config.get("outlier", False)
    dummy.add_lags = len(config.get("lags", [])) > 0
    dummy.lag_values = config.get("lags", [])
    dummy.add_rolling = False
    dummy.rolling_windows = []
    dummy.model_name = config["model_name"]

    feats = build_meta_feature_row(df, dummy, external_cols)
    # Encode config flags as numeric for meta-model
    feats['include_social'] = int(config.get('include_social', False))
    feats['include_meta']   = int(config.get('include_meta', False))
    feats['include_weather']= int(config.get('include_weather', False))
    feats['include_holiday']= int(config.get('include_holiday', False))
    feats['scale'] = int(config.get('scale', False))
    feats['outlier'] = int(config.get('outlier', False))
    feats['log'] = int(config.get('log', False))
    feats['diff24'] = int(config.get('diff24', False))
    feats['n_lags'] = len(config.get('lags', []))
    feats['model_type'] = 0 if config['model_name']=='arima' else 1
    feats['scenario'] = 0 if config['scenario']=='pokemon' else 1

    result = {
        'config_id': config['id'],
        'scenario': config['scenario'],
        'rmse': rmse_val,
        'mae': mae_val,
        'baseline_rmse': baseline_rmse,
        'delta_rmse': delta_rmse,
        **feats
    }
    return result
