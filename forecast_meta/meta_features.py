# forecast_meta/meta_features.py

from typing import Dict, List
import numpy as np
import pandas as pd

from scipy.stats import skew, kurtosis
from statsmodels.tsa.stattools import adfuller

from tsfresh import extract_features
from tsfresh.feature_extraction import MinimalFCParameters

from forecast_meta.config import TARGET_COL, DATETIME_COL


def safe_float(value, default: float = 0.0) -> float:
    try:
        if pd.isna(value) or np.isinf(value):
            return default
        return float(value)
    except Exception:
        return default


def safe_corr(a, b) -> float:
    a = pd.Series(a).astype(float)
    b = pd.Series(b).astype(float)

    valid = ~(a.isna() | b.isna())
    a = a[valid]
    b = b[valid]

    if len(a) < 2 or len(b) < 2:
        return 0.0

    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0

    corr = a.corr(b)

    return safe_float(corr)


def safe_autocorr(y: pd.Series, lag: int) -> float:
    if len(y.dropna()) <= lag + 2:
        return 0.0

    return safe_float(y.autocorr(lag=lag))


def extract_tsfresh_features(df: pd.DataFrame) -> Dict[str, float]:
    """
    Extract generic time-series features using tsfresh MinimalFCParameters.
    """
    try:
        if TARGET_COL not in df.columns:
            return {}

        ts_df = df[[TARGET_COL]].copy().reset_index()
        ts_df["id"] = 0

        if DATETIME_COL in df.columns:
            ts_df["time"] = pd.to_datetime(df[DATETIME_COL]).values
        else:
            ts_df["time"] = np.arange(len(ts_df))

        ts_df.rename(columns={TARGET_COL: "value"}, inplace=True)

        settings = MinimalFCParameters()

        features = extract_features(
            ts_df[["id", "time", "value"]],
            column_id="id",
            column_sort="time",
            default_fc_parameters=settings,
            disable_progressbar=True,
        )

        result = {}

        for k, v in features.iloc[0].to_dict().items():
            result[f"ts_{k}"] = safe_float(v)

        return result

    except Exception:
        return {}


def extract_dataset_meta_features(
    df: pd.DataFrame,
    external_columns: List[str]
) -> Dict[str, float]:
    """
    Custom dataset-level meta-features.
    These describe the time series and external data quality.
    """

    y = df[TARGET_COL].astype(float)
    y_clean = y.dropna()
    diff = y_clean.diff().dropna()

    features = {
        "meta_n_obs": len(df),
        "meta_mean": y_clean.mean() if len(y_clean) else 0,
        "meta_std": y_clean.std() if len(y_clean) else 0,
        "meta_min": y_clean.min() if len(y_clean) else 0,
        "meta_max": y_clean.max() if len(y_clean) else 0,
        "meta_skew": skew(y_clean) if len(y_clean) > 3 else 0,
        "meta_kurtosis": kurtosis(y_clean) if len(y_clean) > 3 else 0,
        "meta_missing_ratio": df.isna().mean().mean(),
        "meta_target_missing_ratio": y.isna().mean(),
        "meta_duplicate_ratio": df.duplicated().mean(),
        "meta_autocorr_1": safe_autocorr(y, 1),
        "meta_autocorr_7": safe_autocorr(y, 7),
        "meta_autocorr_24": safe_autocorr(y, 24),
        "meta_autocorr_168": safe_autocorr(y, 168),
        "meta_volatility": diff.std() if len(diff) > 1 else 0,
        "meta_abs_change": diff.abs().mean() if len(diff) > 1 else 0,
    }

    # Trend slope
    if len(y_clean) > 2:
        x = np.arange(len(y_clean))
        features["meta_trend"] = np.polyfit(x, y_clean.values, 1)[0]
    else:
        features["meta_trend"] = 0

    # Simple seasonality indicator for lag 24
    acf1 = abs(features["meta_autocorr_1"])
    acf24 = abs(features["meta_autocorr_24"])
    features["meta_seasonality_24"] = max(0.0, acf24 - acf1)

    # ADF stationarity test
    try:
        if len(y_clean) > 20:
            features["meta_adf_pvalue"] = adfuller(y_clean)[1]
        else:
            features["meta_adf_pvalue"] = 1.0
    except Exception:
        features["meta_adf_pvalue"] = 1.0

    # External feature usefulness
    external_columns = [c for c in external_columns if c in df.columns]

    corrs = []
    ext_missing_ratios = []
    low_variance_count = 0

    for col in external_columns:
        if col == TARGET_COL:
            continue

        s = pd.to_numeric(df[col], errors="coerce")
        ext_missing_ratios.append(s.isna().mean())

        if s.std() == 0 or pd.isna(s.std()):
            low_variance_count += 1

        corrs.append(abs(safe_corr(s, y)))

    features["meta_ext_count"] = len(external_columns)
    features["meta_ext_mean_corr"] = np.mean(corrs) if corrs else 0
    features["meta_ext_max_corr"] = np.max(corrs) if corrs else 0
    features["meta_ext_missing_ratio"] = np.mean(ext_missing_ratios) if ext_missing_ratios else 0
    features["meta_ext_low_variance_ratio"] = (
        low_variance_count / len(external_columns)
        if external_columns else 0
    )

    return {k: safe_float(v) for k, v in features.items()}


def encode_config_features(config: dict) -> Dict[str, float]:
    """
    Convert human-readable config into numeric features for meta-model.
    """

    missing_strategy = config.get("missing_strategy", "none")
    model_name = config.get("model_name", "")

    return {
        "cfg_use_external": float(
            config.get("include_weather", False)
            or config.get("include_social", False)
            or config.get("include_meta", False)
            or config.get("include_holiday", False)
        ),

        "cfg_include_weather": float(config.get("include_weather", False)),
        "cfg_include_holiday": float(config.get("include_holiday", False)),
        "cfg_include_social": float(config.get("include_social", False)),
        "cfg_include_meta": float(config.get("include_meta", False)),

        "cfg_scale": float(config.get("scale", False)),
        "cfg_outliers": float(config.get("outlier", False)),
        "cfg_log": float(config.get("log", False)),
        "cfg_diff24": float(config.get("diff24", False)),

        "cfg_lags": float(len(config.get("lags", []) or []) > 0),
        "cfg_num_lags": float(len(config.get("lags", []) or [])),

        "cfg_rolling": float(len(config.get("rolling_windows", []) or []) > 0),
        "cfg_num_rolling": float(len(config.get("rolling_windows", []) or [])),

        "cfg_missing_none": float(missing_strategy == "none"),
        "cfg_missing_ffill": float(missing_strategy == "ffill"),
        "cfg_missing_interpolate": float(missing_strategy == "interpolate"),
        "cfg_missing_mean": float(missing_strategy == "mean"),

        "cfg_model_arima": float(model_name == "arima"),
        "cfg_model_rf": float(model_name == "random_forest"),
        "cfg_model_xgb": float(model_name == "xgboost"),
        "cfg_model_ridge": float(model_name == "ridge"),
    }


def build_meta_feature_row(
    df: pd.DataFrame,
    config: dict,
    external_columns: List[str]
) -> Dict[str, float]:
    """
    Final feature vector for the meta-model.

    Combines:
        1. tsfresh features
        2. custom dataset meta-features
        3. encoded config features
    """

    row = {}

    row.update(extract_tsfresh_features(df))
    row.update(extract_dataset_meta_features(df, external_columns))
    row.update(encode_config_features(config))

    return {k: safe_float(v) for k, v in row.items()}