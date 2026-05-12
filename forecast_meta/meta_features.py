# forecast_meta/forecast_meta/meta_features.py

from typing import Dict, List
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

# ✅ NEW: tsfresh integration
from tsfresh import extract_features
from tsfresh.feature_extraction import MinimalFCParameters


# ---------------------------------------------------
# 🔹 TSFRESH FEATURES (REUSED FROM RESEARCH)
# ---------------------------------------------------
def extract_tsfresh_features(df: pd.DataFrame) -> Dict[str, float]:
    """
    Extract generic time-series features using tsfresh.

    ✔ Reused: proven feature extraction library
    ❗ Important: use minimal feature set for efficiency
    """

    try:
        ts_df = df.copy().reset_index()
        ts_df["id"] = 0

        ts_df = ts_df.rename(columns={
            "timestamp": "time",
            "target": "value"
        })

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
            if pd.isna(v) or np.isinf(v):
                result[f"ts_{k}"] = 0.0
            else:
                result[f"ts_{k}"] = float(v)

        return result

    except Exception:
        # fallback for robustness
        return {}


# ---------------------------------------------------
# 🔹 CUSTOM META FEATURES (YOUR CONTRIBUTION)
# ---------------------------------------------------
def safe_corr(a, b) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(pd.Series(a).corr(pd.Series(b)))


def extract_dataset_meta_features(df: pd.DataFrame, external_columns: List[str]) -> Dict[str, float]:
    """
    Custom meta-features for thesis.

    ❗ This is where YOUR contribution lies.
    """

    y = df["target"].astype(float)
    diff = y.diff().dropna()

    features = {
        "meta_n_obs": len(df),
        "meta_mean": y.mean(),
        "meta_std": y.std(),
        "meta_min": y.min(),
        "meta_max": y.max(),
        "meta_skew": skew(y.dropna()) if len(y.dropna()) > 3 else 0,
        "meta_kurtosis": kurtosis(y.dropna()) if len(y.dropna()) > 3 else 0,
        "meta_missing_ratio": df.isna().mean().mean(),
        "meta_autocorr_1": y.autocorr(lag=1),
        "meta_autocorr_7": y.autocorr(lag=7) if len(y) > 10 else 0,
        "meta_volatility": diff.std() if len(diff) > 1 else 0,
        "meta_abs_change": diff.abs().mean() if len(diff) > 1 else 0,
    }

    # Trend
    if len(y) > 2:
        x = np.arange(len(y))
        features["meta_trend"] = np.polyfit(x, y, 1)[0]
    else:
        features["meta_trend"] = 0

    # External data usefulness (VERY IMPORTANT)
    corrs = []
    for col in external_columns:
        if col in df.columns:
            corrs.append(abs(safe_corr(df[col], y)))

    features["meta_ext_count"] = len(external_columns)
    features["meta_ext_mean_corr"] = np.mean(corrs) if corrs else 0
    features["meta_ext_max_corr"] = np.max(corrs) if corrs else 0

    return {k: float(0 if pd.isna(v) else v) for k, v in features.items()}


# ---------------------------------------------------
# 🔹 CONFIG FEATURES (ALREADY IN YOUR DESIGN)
# ---------------------------------------------------
def encode_config_features(config) -> Dict[str, float]:
    return {
        "cfg_use_external": float(config.use_external_features),
        "cfg_scale": float(config.scale),
        "cfg_outliers": float(config.clip_outliers),
        "cfg_lags": float(config.add_lags),
        "cfg_num_lags": len(config.lag_values),
        "cfg_rolling": float(config.add_rolling),
        "cfg_num_rolling": len(config.rolling_windows),
        "cfg_model_rf": float(config.model_name == "random_forest"),
        "cfg_model_xgb": float(config.model_name == "xgboost"),
        "cfg_model_ridge": float(config.model_name == "ridge"),
    }


# ---------------------------------------------------
# 🔹 FINAL META FEATURE BUILDER (CORE FUNCTION)
# ---------------------------------------------------
def build_meta_feature_row(df: pd.DataFrame, config, external_columns: List[str]) -> Dict[str, float]:
    """
    FINAL FEATURE VECTOR

    Combines:
    1. tsfresh features (generic)
    2. custom dataset features (your contribution)
    3. configuration features
    """

    row = {}

    # 1. tsfresh features (REUSED)
    row.update(extract_tsfresh_features(df))

    # 2. custom features (YOUR WORK)
    row.update(extract_dataset_meta_features(df, external_columns))

    # 3. config encoding (YOUR DESIGN)
    row.update(encode_config_features(config))

    return row