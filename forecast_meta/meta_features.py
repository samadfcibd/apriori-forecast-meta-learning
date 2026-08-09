# forecast_meta/meta_features.py

from typing import Dict, List

import numpy as np
import pandas as pd

from scipy.stats import kurtosis, skew
from statsmodels.tsa.stattools import adfuller

from tsfresh import extract_features
from tsfresh.feature_extraction import MinimalFCParameters

from forecast_meta.config import (
    DATETIME_COL,
    PANEL_GROUP_COL,
    TARGET_COL,
)


def safe_float(value, default: float = 0.0) -> float:
    """Convert a value to a finite float."""
    try:
        if pd.isna(value) or np.isinf(value):
            return default
        return float(value)
    except Exception:
        return default


def safe_corr(first, second) -> float:
    """Calculate Pearson correlation with validity checks."""
    first = pd.to_numeric(pd.Series(first), errors="coerce")
    second = pd.to_numeric(pd.Series(second), errors="coerce")

    valid = ~(first.isna() | second.isna())
    first = first[valid]
    second = second[valid]

    if len(first) < 2 or len(second) < 2:
        return 0.0
    if np.std(first) == 0 or np.std(second) == 0:
        return 0.0

    return safe_float(first.corr(second))


def safe_autocorr(target: pd.Series, lag: int) -> float:
    """Calculate autocorrelation when enough data are available."""
    target = pd.to_numeric(target, errors="coerce").dropna()

    if len(target) <= lag + 2:
        return 0.0

    return safe_float(target.autocorr(lag=lag))


def extract_tsfresh_features(
    df: pd.DataFrame
) -> Dict[str, float]:
    """
    Extract tsfresh MinimalFCParameters features.

    For panel data, features are extracted per entity and averaged.
    For a single series, one feature vector is extracted directly.
    """
    try:
        if TARGET_COL not in df.columns:
            return {}

        settings = MinimalFCParameters()

        if PANEL_GROUP_COL in df.columns:
            required_cols = [
                PANEL_GROUP_COL,
                TARGET_COL,
            ]
            if DATETIME_COL in df.columns:
                required_cols.append(DATETIME_COL)

            ts_df = df[required_cols].copy()

            rename_map = {
                PANEL_GROUP_COL: "series_id",
                TARGET_COL: "value",
            }
            if DATETIME_COL in ts_df.columns:
                rename_map[DATETIME_COL] = "time"

            ts_df = ts_df.rename(columns=rename_map)

            if "time" not in ts_df.columns:
                ts_df["time"] = (
                    ts_df.groupby("series_id").cumcount()
                )

            ts_df["time"] = pd.to_datetime(
                ts_df["time"],
                errors="coerce",
            )
            ts_df["value"] = pd.to_numeric(
                ts_df["value"],
                errors="coerce",
            )

            ts_df = ts_df.dropna(
                subset=["series_id", "time", "value"]
            )

            feature_table = extract_features(
                ts_df[["series_id", "time", "value"]],
                column_id="series_id",
                column_sort="time",
                default_fc_parameters=settings,
                disable_progressbar=True,
            )

            if feature_table.empty:
                return {}

            aggregated = (
                feature_table
                .replace([np.inf, -np.inf], np.nan)
                .mean(axis=0)
            )

        else:
            ts_df = df[[TARGET_COL]].copy()
            ts_df["series_id"] = 0

            if DATETIME_COL in df.columns:
                ts_df["time"] = pd.to_datetime(
                    df[DATETIME_COL],
                    errors="coerce",
                ).to_numpy()
            else:
                ts_df["time"] = np.arange(len(ts_df))

            ts_df = ts_df.rename(
                columns={TARGET_COL: "value"}
            )
            ts_df["value"] = pd.to_numeric(
                ts_df["value"],
                errors="coerce",
            )

            ts_df = ts_df.dropna(
                subset=["series_id", "time", "value"]
            )

            feature_table = extract_features(
                ts_df[["series_id", "time", "value"]],
                column_id="series_id",
                column_sort="time",
                default_fc_parameters=settings,
                disable_progressbar=True,
            )

            if feature_table.empty:
                return {}

            aggregated = (
                feature_table
                .replace([np.inf, -np.inf], np.nan)
                .iloc[0]
            )

        return {
            f"ts_{key}": safe_float(value)
            for key, value in aggregated.to_dict().items()
        }

    except Exception:
        return {}


def extract_temporal_descriptors(
    target: pd.Series
) -> Dict[str, float]:
    """Extract temporal descriptors for one target series."""
    target_clean = pd.to_numeric(
        target,
        errors="coerce",
    ).dropna()

    differences = target_clean.diff().dropna()

    descriptors = {
        "meta_autocorr_1": safe_autocorr(target_clean, 1),
        "meta_autocorr_7": safe_autocorr(target_clean, 7),
        "meta_autocorr_24": safe_autocorr(target_clean, 24),
        "meta_autocorr_168": safe_autocorr(target_clean, 168),
        "meta_volatility": (
            differences.std()
            if len(differences) > 1
            else 0.0
        ),
        "meta_abs_change": (
            differences.abs().mean()
            if len(differences) > 1
            else 0.0
        ),
    }

    if len(target_clean) > 2:
        x_values = np.arange(len(target_clean))
        descriptors["meta_trend"] = np.polyfit(
            x_values,
            target_clean.to_numpy(),
            1,
        )[0]
    else:
        descriptors["meta_trend"] = 0.0

    descriptors["meta_seasonality_24"] = max(
        0.0,
        abs(descriptors["meta_autocorr_24"])
        - abs(descriptors["meta_autocorr_1"]),
    )

    try:
        if len(target_clean) > 20:
            descriptors["meta_adf_pvalue"] = adfuller(
                target_clean
            )[1]
        else:
            descriptors["meta_adf_pvalue"] = 1.0
    except Exception:
        descriptors["meta_adf_pvalue"] = 1.0

    return {
        key: safe_float(value)
        for key, value in descriptors.items()
    }


def extract_dataset_meta_features(
    df: pd.DataFrame,
    external_columns: List[str],
    raw_df: pd.DataFrame = None
) -> Dict[str, float]:
    """
    Extract dataset, temporal, source, and missingness descriptors.

    Processed training data are used for statistical descriptors.
    Pre-imputation training data are used for missingness descriptors.
    """
    processed_df = df.copy()
    missingness_df = (
        raw_df.copy()
        if raw_df is not None
        else processed_df.copy()
    )

    target = pd.to_numeric(
        processed_df[TARGET_COL],
        errors="coerce",
    )
    target_clean = target.dropna()

    features = {
        "meta_n_obs": float(len(processed_df)),
        "meta_mean": (
            target_clean.mean() if len(target_clean) else 0.0
        ),
        "meta_std": (
            target_clean.std() if len(target_clean) else 0.0
        ),
        "meta_min": (
            target_clean.min() if len(target_clean) else 0.0
        ),
        "meta_max": (
            target_clean.max() if len(target_clean) else 0.0
        ),
        "meta_skew": (
            skew(target_clean) if len(target_clean) > 3 else 0.0
        ),
        "meta_kurtosis": (
            kurtosis(target_clean) if len(target_clean) > 3 else 0.0
        ),
        "meta_missing_ratio": (
            missingness_df.isna().mean().mean()
            if len(missingness_df)
            else 0.0
        ),
        "meta_target_missing_ratio": (
            missingness_df[TARGET_COL].isna().mean()
            if (
                TARGET_COL in missingness_df.columns
                and len(missingness_df)
            )
            else 0.0
        ),
        "meta_duplicate_ratio": (
            missingness_df.duplicated().mean()
            if len(missingness_df)
            else 0.0
        ),
    }

    if PANEL_GROUP_COL in processed_df.columns:
        descriptor_rows = []

        for _, group_df in processed_df.groupby(
            PANEL_GROUP_COL,
            sort=False,
        ):
            if DATETIME_COL in group_df.columns:
                group_df = group_df.sort_values(DATETIME_COL)

            descriptor_rows.append(
                extract_temporal_descriptors(
                    group_df[TARGET_COL]
                )
            )

        descriptor_df = pd.DataFrame(descriptor_rows)

        temporal_keys = [
            "meta_autocorr_1",
            "meta_autocorr_7",
            "meta_autocorr_24",
            "meta_autocorr_168",
            "meta_volatility",
            "meta_abs_change",
            "meta_trend",
            "meta_seasonality_24",
            "meta_adf_pvalue",
        ]

        for key in temporal_keys:
            features[key] = (
                descriptor_df[key].mean()
                if (
                    not descriptor_df.empty
                    and key in descriptor_df.columns
                )
                else 0.0
            )

        series_lengths = (
            processed_df.groupby(PANEL_GROUP_COL).size()
        )

        features["meta_n_series"] = float(
            processed_df[PANEL_GROUP_COL].nunique()
        )
        features["meta_mean_series_length"] = (
            float(series_lengths.mean())
            if len(series_lengths)
            else 0.0
        )

    else:
        features.update(
            extract_temporal_descriptors(target)
        )
        features["meta_n_series"] = 1.0
        features["meta_mean_series_length"] = float(
            len(processed_df)
        )

    processed_external_cols = [
        col
        for col in external_columns
        if col in processed_df.columns
    ]
    raw_external_cols = [
        col
        for col in external_columns
        if col in missingness_df.columns
    ]

    correlations = []
    low_variance_count = 0

    for col in processed_external_cols:
        series = pd.to_numeric(
            processed_df[col],
            errors="coerce",
        )
        standard_deviation = series.std()

        if (
            pd.isna(standard_deviation)
            or standard_deviation == 0
        ):
            low_variance_count += 1

        correlations.append(abs(safe_corr(series, target)))

    raw_missing_ratios = [
        pd.to_numeric(
            missingness_df[col],
            errors="coerce",
        ).isna().mean()
        for col in raw_external_cols
    ]

    features["meta_ext_count"] = float(
        len(processed_external_cols)
    )
    features["meta_ext_mean_corr"] = (
        np.mean(correlations) if correlations else 0.0
    )
    features["meta_ext_max_corr"] = (
        np.max(correlations) if correlations else 0.0
    )
    features["meta_ext_missing_ratio"] = (
        np.mean(raw_missing_ratios)
        if raw_missing_ratios
        else 0.0
    )
    features["meta_ext_low_variance_ratio"] = (
        low_variance_count / len(processed_external_cols)
        if processed_external_cols
        else 0.0
    )

    return {
        key: safe_float(value)
        for key, value in features.items()
    }


def encode_config_features(config: dict) -> Dict[str, float]:
    """Convert configuration choices into numeric meta-features."""
    missing_strategy = config.get(
        "missing_strategy",
        "none",
    )
    model_name = config.get("model_name", "")

    return {
        "cfg_use_external": float(
            config.get("include_weather", False)
            or config.get("include_social", False)
            or config.get("include_meta", False)
        ),
        "cfg_include_weather": float(
            config.get("include_weather", False)
        ),
        "cfg_include_holiday": float(
            config.get("include_holiday", False)
        ),
        "cfg_include_social": float(
            config.get("include_social", False)
        ),
        "cfg_include_meta": float(
            config.get("include_meta", False)
        ),
        "cfg_scale": float(config.get("scale", False)),
        "cfg_outliers": float(config.get("outlier", False)),
        "cfg_log": float(config.get("log", False)),
        "cfg_diff24": float(config.get("diff24", False)),
        "cfg_lags": float(
            len(config.get("lags", []) or []) > 0
        ),
        "cfg_num_lags": float(
            len(config.get("lags", []) or [])
        ),
        "cfg_rolling": float(
            len(config.get("rolling_windows", []) or []) > 0
        ),
        "cfg_num_rolling": float(
            len(config.get("rolling_windows", []) or [])
        ),
        "cfg_missing_none": float(
            missing_strategy == "none"
        ),
        "cfg_missing_ffill": float(
            missing_strategy == "ffill"
        ),
        "cfg_missing_interpolate": float(
            missing_strategy == "interpolate"
        ),
        "cfg_missing_mean": float(
            missing_strategy == "mean"
        ),
        "cfg_model_arima": float(model_name == "arima"),
        "cfg_model_rf": float(
            model_name == "random_forest"
        ),
        "cfg_model_xgb": float(model_name == "xgboost"),
        "cfg_model_ridge": float(model_name == "ridge"),
    }


def build_meta_feature_row(
    df: pd.DataFrame,
    config: dict,
    external_columns: List[str],
    raw_df: pd.DataFrame = None
) -> Dict[str, float]:
    """
    Combine tsfresh, custom dataset/source, and configuration features.
    """
    row = {}

    row.update(extract_tsfresh_features(df))
    row.update(
        extract_dataset_meta_features(
            df=df,
            external_columns=external_columns,
            raw_df=raw_df,
        )
    )
    row.update(encode_config_features(config))

    return {
        key: safe_float(value)
        for key, value in row.items()
    }