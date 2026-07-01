# forecast_meta/forecaster.py

from datetime import datetime
import uuid

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler

import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA

from forecast_meta.config import (
    TARGET_COL,
    DATETIME_COL,
    WEATHER_COLS,
    POKEMON_META_COLS,
    SOCIAL_COLS,
)


# ---------------------------------------------------------------------
# Metric helper
# ---------------------------------------------------------------------
def calculate_rmse(y_true, y_pred):
    """
    Version-compatible RMSE calculation.

    This works with older scikit-learn versions where
    root_mean_squared_error is not available.
    """
    return mean_squared_error(y_true, y_pred) ** 0.5


# ---------------------------------------------------------------------
# Data-source selection
# ---------------------------------------------------------------------
def apply_data_source_selection(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Remove feature groups depending on config flags.

    Important:
    This controls which external data sources are actually available
    to the forecasting model.
    """

    df = df.copy()

    # Weather data
    if not config.get("include_weather", False):
        df = df.drop(
            columns=[c for c in WEATHER_COLS if c in df.columns],
            errors="ignore"
        )

    # Holiday/calendar feature
    # We keep hour/dayofweek/month as basic time features.
    # We remove is_weekend only when include_holiday is False.
    if not config.get("include_holiday", False):
        df = df.drop(columns=["is_weekend"], errors="ignore")

    # Social data, mainly for Pokémon scenario
    if not config.get("include_social", False):
        df = df.drop(
            columns=[c for c in SOCIAL_COLS if c in df.columns],
            errors="ignore"
        )

    # Pokémon metadata
    if not config.get("include_meta", False):
        removable_meta_cols = [
            c for c in POKEMON_META_COLS
            if c != "card_id" and c in df.columns
        ]

        df = df.drop(
            columns=removable_meta_cols,
            errors="ignore"
        )

    return df


# ---------------------------------------------------------------------
# External-column detection
# ---------------------------------------------------------------------
def detect_real_external_columns(df: pd.DataFrame) -> list:
    """
    Detect real external data columns BEFORE lag/rolling features are created.

    This is the important fix.

    External columns should mean:
        - weather columns
        - social columns
        - Pokémon metadata columns
        - other real source columns

    External columns should NOT mean:
        - target_lag_*
        - target_roll_mean_*
        - target_roll_std_*
        - basic calendar columns
    """

    base_cols = {
        DATETIME_COL,
        TARGET_COL,
        "hour",
        "dayofweek",
        "month",
        "is_weekend",
    }

    external_cols = []

    for col in df.columns:
        if col in base_cols:
            continue

        # Safety: do not count generated target-history features
        if col.startswith(f"{TARGET_COL}_lag_"):
            continue

        if col.startswith(f"{TARGET_COL}_roll_"):
            continue

        external_cols.append(col)

    return external_cols


# ---------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------
def apply_missing_strategy(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """
    Apply missing-value strategy.
    """

    df = df.copy()

    if strategy == "none":
        return df

    if strategy == "ffill":
        return df.ffill().bfill()

    if strategy == "interpolate":
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].interpolate().ffill().bfill()
        return df

    if strategy == "mean":
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].mean())
        return df

    raise ValueError(f"Unknown missing strategy: {strategy}")


# ---------------------------------------------------------------------
# Outlier handling
# ---------------------------------------------------------------------
def apply_target_outlier_clipping(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clip target outliers using 1% and 99% quantiles.

    This is a simple robust outlier treatment for the prototype.
    """

    df = df.copy()

    lower = df[TARGET_COL].quantile(0.01)
    upper = df[TARGET_COL].quantile(0.99)

    df[TARGET_COL] = df[TARGET_COL].clip(lower, upper)

    return df


# ---------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------
def add_lag_features(df: pd.DataFrame, lags: list) -> pd.DataFrame:
    """
    Add target lag features.

    For Pokémon data, lags are calculated separately for each card.
    For single-series scenarios, ordinary target shifting is used.
    """

    df = df.copy()

    if "card_id" in df.columns:
        df = df.sort_values(
            ["card_id", DATETIME_COL]
        ).reset_index(drop=True)

        grouped_target = df.groupby(
            "card_id",
            sort=False
        )[TARGET_COL]

        for lag in lags or []:
            df[f"{TARGET_COL}_lag_{lag}"] = (
                grouped_target.shift(lag)
            )

    else:
        df = df.sort_values(
            DATETIME_COL
        ).reset_index(drop=True)

        for lag in lags or []:
            df[f"{TARGET_COL}_lag_{lag}"] = (
                df[TARGET_COL].shift(lag)
            )

    return df


def add_rolling_features(
    df: pd.DataFrame,
    rolling_windows: list
) -> pd.DataFrame:
    """
    Add leakage-safe rolling mean and standard deviation.

    Pokémon rolling features are calculated independently per card.
    """

    df = df.copy()

    if "card_id" in df.columns:
        df = df.sort_values(
            ["card_id", DATETIME_COL]
        ).reset_index(drop=True)

        for window in rolling_windows or []:
            shifted = df.groupby(
                "card_id",
                sort=False
            )[TARGET_COL].shift(1)

            df[f"{TARGET_COL}_roll_mean_{window}"] = (
                shifted.groupby(df["card_id"])
                .transform(
                    lambda x: x.rolling(window).mean()
                )
            )

            df[f"{TARGET_COL}_roll_std_{window}"] = (
                shifted.groupby(df["card_id"])
                .transform(
                    lambda x: x.rolling(window).std()
                )
            )

    else:
        shifted = df[TARGET_COL].shift(1)

        for window in rolling_windows or []:
            df[f"{TARGET_COL}_roll_mean_{window}"] = (
                shifted.rolling(window).mean()
            )

            df[f"{TARGET_COL}_roll_std_{window}"] = (
                shifted.rolling(window).std()
            )

    return df


def encode_non_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert non-numeric feature columns to numeric category codes.
    Necessary for XGBoost, Random Forest, Ridge, etc.
    """

    df = df.copy()

    for col in df.columns:
        if col in [DATETIME_COL, TARGET_COL]:
            continue

        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("category").cat.codes

    return df


# ---------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------
def compute_naive_baseline(y_train: np.ndarray, y_test: np.ndarray) -> np.ndarray:
    """
    Persistence baseline.

    first test prediction = last training value
    later test predictions = previous actual test value
    """

    if len(y_test) == 0:
        return np.array([])

    return np.concatenate(([y_train[-1]], y_test[:-1]))


# ---------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------
def evaluate_pipeline(
    config: dict,
    data_df: pd.DataFrame,
    experiment_id: str = None
) -> dict:
    """
    Run one forecasting pipeline configuration.

    Returns one result row for the performance table.
    """

    if experiment_id is None:
        experiment_id = str(uuid.uuid4())

    df_original = data_df.copy()
    df = data_df.copy()

    df = df.sort_values(DATETIME_COL).reset_index(drop=True)

    # -------------------------------------------------------------
    # 1. Select data sources
    # -------------------------------------------------------------
    df = apply_data_source_selection(df, config)

    # -------------------------------------------------------------
    # 2. Apply missing-value handling
    # -------------------------------------------------------------
    df = apply_missing_strategy(
        df,
        config.get("missing_strategy", "none")
    )

    # -------------------------------------------------------------
    # 3. Optional outlier handling
    # -------------------------------------------------------------
    if config.get("outlier", False):
        df = apply_target_outlier_clipping(df)

    # -------------------------------------------------------------
    # IMPORTANT FIX:
    # Detect real external columns BEFORE lag/rolling features.
    #
    # At this point df contains only real original columns:
    # target, datetime, calendar, weather/social/meta if enabled.
    #
    # After this point, generated features such as target_lag_1
    # and target_roll_mean_24 should NOT be counted as external.
    # -------------------------------------------------------------
    real_external_cols = detect_real_external_columns(df)

    # -------------------------------------------------------------
    # 4. Optional log transform
    # -------------------------------------------------------------
    if config.get("log", False):
        df[TARGET_COL] = np.log1p(df[TARGET_COL])

    # -------------------------------------------------------------
    # 5. Optional 24-hour differencing
    # -------------------------------------------------------------
    if config.get("diff24", False):
        df[TARGET_COL] = df[TARGET_COL].diff(24)

    # -------------------------------------------------------------
    # 6. Lag and rolling features
    # -------------------------------------------------------------
    df = add_lag_features(df, config.get("lags", []))
    df = add_rolling_features(df, config.get("rolling_windows", []))

    # Drop rows created by lag/diff/rolling
    df = df.dropna().reset_index(drop=True)

    if len(df) < 30:
        raise ValueError("Not enough rows after preprocessing.")

    # Encode categorical/non-numeric features
    df = encode_non_numeric_features(df)

    # -------------------------------------------------------------
    # 7. Build X and y
    # -------------------------------------------------------------
    feature_cols = [
        c for c in df.columns
        if c not in [TARGET_COL, DATETIME_COL]
    ]

    feature_cols_used = feature_cols.copy()

    y = df[TARGET_COL].values.astype(float)

    X = df[feature_cols].values.astype(float) if feature_cols else None

    # -------------------------------------------------------------
    # 8. Temporal train/test split
    # -------------------------------------------------------------
    # split = int(0.8 * len(y))

    # y_train, y_test = y[:split], y[split:]

    # if X is not None:
    #     X_train, X_test = X[:split], X[split:]
    # else:
    #     X_train = X_test = None

    # train_df = df.iloc[:split].copy()

    unique_dates = (
    df[DATETIME_COL]
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
    )

    date_split_index = int(0.8 * len(unique_dates))

    if date_split_index <= 0 or date_split_index >= len(unique_dates):
        raise ValueError(
            "Not enough distinct dates for temporal train/test split."
        )

    test_start_date = unique_dates.iloc[date_split_index]

    train_mask = df[DATETIME_COL] < test_start_date
    test_mask = df[DATETIME_COL] >= test_start_date

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Temporal split produced an empty training or test set."
        )

    y_train = train_df[TARGET_COL].values.astype(float)
    y_test = test_df[TARGET_COL].values.astype(float)

    if feature_cols:
        X_train = train_df[feature_cols].values.astype(float)
        X_test = test_df[feature_cols].values.astype(float)
    else:
        X_train = X_test = None

    # -------------------------------------------------------------
    # 9. Meta-feature extraction
    #
    # IMPORTANT:
    # Use only training data to avoid leakage.
    #
    # Also use only real_external_cols detected BEFORE lag/rolling.
    # This prevents target_lag_* and target_roll_* columns from being
    # counted as external data.
    # -------------------------------------------------------------
    from forecast_meta.meta_features import build_meta_feature_row

    real_external_cols_for_train = [
        c for c in real_external_cols
        if c in train_df.columns
    ]

    feats = build_meta_feature_row(
        train_df,
        config,
        real_external_cols_for_train
    )

    # -------------------------------------------------------------
    # 10. Train forecasting model
    # -------------------------------------------------------------
    model_name = config["model_name"]

    if model_name == "arima":
        order = config.get("order", (1, 0, 1))
        seasonal_order = config.get("seasonal_order", None)

        if seasonal_order:
            model = sm.tsa.SARIMAX(
                y_train,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            fitted = model.fit(disp=False)
        else:
            model = ARIMA(y_train, order=order)
            fitted = model.fit()

        y_pred = fitted.forecast(steps=len(y_test))

    else:
        if X_train is None or X_test is None:
            raise ValueError(
                f"Model {model_name} requires feature columns, but no features found."
            )

        model = clone(config["model"])

        if config.get("scale", False):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    # -------------------------------------------------------------
    # 11. Evaluation
    # -------------------------------------------------------------
    rmse_val = calculate_rmse(y_test, y_pred)
    mae_val = mean_absolute_error(y_test, y_pred)

    # if "card_id" in train_df.columns and "card_id" in test_df.columns:
    #     y_naive = compute_grouped_naive_baseline(
    #         train_df=train_df,
    #         test_df=test_df,
    #         group_col="card_id"
    #     )
    # else:
    #     y_naive = compute_naive_baseline(
    #         y_train,
    #         y_test
    #     )
    # baseline_rmse = calculate_rmse(y_test, y_naive)

    if "card_id" in train_df.columns and "card_id" in test_df.columns:
        y_naive = compute_grouped_naive_baseline(
            train_df=train_df,
            test_df=test_df,
            group_col="card_id"
        )
    else:
        y_naive = compute_naive_baseline(y_train, y_test)

    baseline_rmse = calculate_rmse(y_test, y_naive)

    delta_rmse = baseline_rmse - rmse_val

    if baseline_rmse != 0:
        delta_rmse_pct = (delta_rmse / baseline_rmse) * 100
    else:
        delta_rmse_pct = 0.0

    # -------------------------------------------------------------
    # 12. Result row for storage
    # -------------------------------------------------------------
    result = {
        # Experiment metadata
        "experiment_id": experiment_id,
        "run_timestamp": datetime.now().isoformat(timespec="seconds"),


        "n_features_used": len(feature_cols_used),
        "features_used": ",".join(feature_cols_used),
        "real_external_cols": ",".join(real_external_cols_for_train),

        # Human-readable config information
        "config_id": config["id"],
        "scenario": config["scenario"],
        "model_name": config["model_name"],
        "include_weather": int(config.get("include_weather", False)),
        "include_holiday": int(config.get("include_holiday", False)),
        "include_social": int(config.get("include_social", False)),
        "include_meta": int(config.get("include_meta", False)),
        "missing_strategy": config.get("missing_strategy", "none"),
        "scale": int(config.get("scale", False)),
        "outlier": int(config.get("outlier", False)),
        "log": int(config.get("log", False)),
        "diff24": int(config.get("diff24", False)),
        "n_lags": len(config.get("lags", []) or []),
        "n_rolling": len(config.get("rolling_windows", []) or []),

        # Dataset metadata
        "data_n_rows_original": int(len(df_original)),
        "data_n_rows_after_preprocess": int(len(df)),
        "data_start_date": (
            str(df_original[DATETIME_COL].min())
            if DATETIME_COL in df_original.columns
            else None
        ),
        "data_end_date": (
            str(df_original[DATETIME_COL].max())
            if DATETIME_COL in df_original.columns
            else None
        ),

        # Performance metrics
        "rmse": float(rmse_val),
        "mae": float(mae_val),
        "baseline_rmse": float(baseline_rmse),
        "delta_rmse": float(delta_rmse),
        "delta_rmse_pct": float(delta_rmse_pct),

        # Meta-features and encoded config features
        **feats,
    }

    return result

def compute_grouped_naive_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = "card_id"
) -> np.ndarray:
    """
    Persistence baseline for panel time-series data.

    For every card:
        - first test prediction = last training price of that card
        - later predictions = previous actual test price of that card
    """

    predictions = pd.Series(
        index=test_df.index,
        dtype=float
    )

    for card_id, card_test in test_df.groupby(
        group_col,
        sort=False
    ):
        card_test = card_test.sort_values(DATETIME_COL)

        card_train = train_df[
            train_df[group_col] == card_id
        ].sort_values(DATETIME_COL)

        if card_train.empty:
            predictions.loc[card_test.index] = (
                train_df[TARGET_COL].iloc[-1]
            )
            continue

        last_train_value = card_train[TARGET_COL].iloc[-1]

        card_predictions = np.concatenate(
            (
                [last_train_value],
                card_test[TARGET_COL]
                .iloc[:-1]
                .values
            )
        )

        predictions.loc[card_test.index] = card_predictions

    return predictions.loc[test_df.index].values