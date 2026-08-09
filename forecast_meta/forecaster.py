# forecast_meta/forecaster.py

from datetime import datetime
from typing import Dict, List, Tuple
import uuid

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA

from forecast_meta.config import (
    ALL_CALENDAR_COLS,
    DATETIME_COL,
    MIN_ROWS_AFTER_PREPROCESS,
    OUTLIER_LOWER_QUANTILE,
    OUTLIER_UPPER_QUANTILE,
    PANEL_GROUP_COL,
    POKEMON_META_COLS,
    RAW_TARGET_COL,
    SOCIAL_COLS,
    TARGET_COL,
    TRAIN_RATIO,
    WEATHER_COLS,
    WEEKEND_COL,
)


def calculate_rmse(y_true, y_pred) -> float:
    """Version-compatible RMSE calculation."""
    return mean_squared_error(y_true, y_pred) ** 0.5


def apply_data_source_selection(
    df: pd.DataFrame,
    config: dict
) -> pd.DataFrame:
    """Remove optional feature groups according to the configuration."""
    df = df.copy()

    if not config.get("include_weather", False):
        df = df.drop(
            columns=[c for c in WEATHER_COLS if c in df.columns],
            errors="ignore",
        )

    # hour, dayofweek, and month remain basic calendar predictors.
    # is_weekend is controlled separately by include_holiday.
    if not config.get("include_holiday", False):
        df = df.drop(columns=[WEEKEND_COL], errors="ignore")

    if not config.get("include_social", False):
        df = df.drop(
            columns=[c for c in SOCIAL_COLS if c in df.columns],
            errors="ignore",
        )

    if not config.get("include_meta", False):
        df = df.drop(
            columns=[c for c in POKEMON_META_COLS if c in df.columns],
            errors="ignore",
        )

    return df


def detect_real_external_columns(df: pd.DataFrame) -> List[str]:
    """
    Detect genuine auxiliary-source columns before target-history
    features are generated.
    """
    base_cols = {
        DATETIME_COL,
        TARGET_COL,
        RAW_TARGET_COL,
        PANEL_GROUP_COL,
        *ALL_CALENDAR_COLS,
    }

    external_cols = []

    for col in df.columns:
        if col in base_cols:
            continue
        if col.startswith(f"{TARGET_COL}_lag_"):
            continue
        if col.startswith(f"{TARGET_COL}_roll_"):
            continue
        external_cols.append(col)

    return external_cols


def get_temporal_split_date(df: pd.DataFrame) -> pd.Timestamp:
    """Determine the train/test boundary from ordered unique timestamps."""
    if DATETIME_COL not in df.columns:
        raise ValueError(
            f"Required datetime column '{DATETIME_COL}' is missing."
        )

    unique_dates = (
        pd.to_datetime(df[DATETIME_COL], errors="coerce")
        .dropna()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    split_index = int(TRAIN_RATIO * len(unique_dates))

    if split_index <= 0 or split_index >= len(unique_dates):
        raise ValueError(
            "Not enough distinct dates for temporal train/test split."
        )

    return unique_dates.iloc[split_index]


def _feature_columns_for_imputation(df: pd.DataFrame) -> List[str]:
    """Return predictor columns that may be imputed."""
    excluded = {
        DATETIME_COL,
        TARGET_COL,
        RAW_TARGET_COL,
        PANEL_GROUP_COL,
    }

    return [col for col in df.columns if col not in excluded]


def apply_missing_strategy(
    df: pd.DataFrame,
    strategy: str,
    test_start_date: pd.Timestamp
) -> pd.DataFrame:
    """
    Apply leakage-aware missing-value handling.

    ``ffill`` is causal. ``interpolate`` is fitted only within the
    training period; test-period gaps are filled from previous values.
    ``mean`` uses training-period statistics.
    """
    df = df.copy()
    feature_cols = _feature_columns_for_imputation(df)

    if strategy == "none" or not feature_cols:
        return df

    train_mask = df[DATETIME_COL] < test_start_date
    test_mask = ~train_mask

    if not train_mask.any() or not test_mask.any():
        raise ValueError(
            "Missing-value handling received an empty training or test period."
        )

    if strategy == "ffill":
        if PANEL_GROUP_COL in df.columns:
            df = df.sort_values(
                [PANEL_GROUP_COL, DATETIME_COL]
            ).copy()
            df[feature_cols] = (
                df.groupby(PANEL_GROUP_COL, sort=False)[feature_cols]
                .ffill()
            )
            return df.reset_index(drop=True)

        df = df.sort_values(DATETIME_COL).copy()
        df[feature_cols] = df[feature_cols].ffill()
        return df.reset_index(drop=True)

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    numeric_cols = [
        col
        for col in feature_cols
        if pd.api.types.is_numeric_dtype(train_df[col])
    ]
    non_numeric_cols = [
        col for col in feature_cols if col not in numeric_cols
    ]

    if strategy == "interpolate":
        if PANEL_GROUP_COL in df.columns:
            raise ValueError(
                "Interpolation is not enabled for panel data."
            )

        if numeric_cols:
            train_df[numeric_cols] = (
                train_df[numeric_cols]
                .interpolate(
                    method="linear",
                    limit_direction="forward",
                )
                .ffill()
            )

        if non_numeric_cols:
            train_df[non_numeric_cols] = train_df[non_numeric_cols].ffill()

        # Seed the causal test-period forward fill with the final
        # processed training row.
        seed = train_df[feature_cols].tail(1)
        test_values = pd.concat(
            [seed, test_df[feature_cols]],
            ignore_index=True,
        ).ffill()

        test_df.loc[:, feature_cols] = test_values.iloc[1:].to_numpy()

        return (
            pd.concat([train_df, test_df], ignore_index=True)
            .sort_values(DATETIME_COL)
            .reset_index(drop=True)
        )

    if strategy == "mean":
        if numeric_cols:
            train_means = train_df[numeric_cols].mean()
            train_df[numeric_cols] = train_df[numeric_cols].fillna(
                train_means
            )
            test_df[numeric_cols] = test_df[numeric_cols].fillna(
                train_means
            )

        for col in non_numeric_cols:
            modes = train_df[col].dropna().mode()
            fill_value = modes.iloc[0] if not modes.empty else "__missing__"
            train_df[col] = train_df[col].fillna(fill_value)
            test_df[col] = test_df[col].fillna(fill_value)

        return (
            pd.concat([train_df, test_df], ignore_index=True)
            .sort_values(DATETIME_COL)
            .reset_index(drop=True)
        )

    raise ValueError(f"Unknown missing strategy: {strategy}")


def fit_target_outlier_bounds(
    train_df: pd.DataFrame
) -> Tuple[float, float]:
    """Estimate clipping bounds from the training target only."""
    lower = train_df[TARGET_COL].quantile(OUTLIER_LOWER_QUANTILE)
    upper = train_df[TARGET_COL].quantile(OUTLIER_UPPER_QUANTILE)

    if pd.isna(lower) or pd.isna(upper):
        raise ValueError(
            "Unable to estimate target outlier bounds from training data."
        )

    return float(lower), float(upper)


def apply_target_outlier_clipping(
    df: pd.DataFrame,
    lower: float,
    upper: float
) -> pd.DataFrame:
    """
    Apply training-derived clipping bounds to the modelling target.
    RAW_TARGET_COL remains unchanged for evaluation.
    """
    df = df.copy()
    df[TARGET_COL] = df[TARGET_COL].clip(lower=lower, upper=upper)
    return df


def add_lag_features(
    df: pd.DataFrame,
    lags: List[int]
) -> pd.DataFrame:
    """Add target lags, grouped by entity for panel data."""
    df = df.copy()

    if PANEL_GROUP_COL in df.columns:
        df = df.sort_values(
            [PANEL_GROUP_COL, DATETIME_COL]
        ).reset_index(drop=True)

        grouped_target = df.groupby(
            PANEL_GROUP_COL,
            sort=False,
        )[TARGET_COL]

        for lag in lags or []:
            df[f"{TARGET_COL}_lag_{lag}"] = grouped_target.shift(lag)

    else:
        df = df.sort_values(DATETIME_COL).reset_index(drop=True)

        for lag in lags or []:
            df[f"{TARGET_COL}_lag_{lag}"] = df[TARGET_COL].shift(lag)

    return df


def add_rolling_features(
    df: pd.DataFrame,
    rolling_windows: List[int]
) -> pd.DataFrame:
    """Add rolling target features based on a one-step shifted target."""
    df = df.copy()

    if PANEL_GROUP_COL in df.columns:
        df = df.sort_values(
            [PANEL_GROUP_COL, DATETIME_COL]
        ).reset_index(drop=True)

        shifted = (
            df.groupby(PANEL_GROUP_COL, sort=False)[TARGET_COL]
            .shift(1)
        )

        for window in rolling_windows or []:
            grouped_shifted = shifted.groupby(
                df[PANEL_GROUP_COL],
                sort=False,
            )

            df[f"{TARGET_COL}_roll_mean_{window}"] = (
                grouped_shifted.transform(
                    lambda s: s.rolling(window).mean()
                )
            )
            df[f"{TARGET_COL}_roll_std_{window}"] = (
                grouped_shifted.transform(
                    lambda s: s.rolling(window).std()
                )
            )

    else:
        df = df.sort_values(DATETIME_COL).reset_index(drop=True)
        shifted = df[TARGET_COL].shift(1)

        for window in rolling_windows or []:
            df[f"{TARGET_COL}_roll_mean_{window}"] = (
                shifted.rolling(window).mean()
            )
            df[f"{TARGET_COL}_roll_std_{window}"] = (
                shifted.rolling(window).std()
            )

    return df


def encode_train_test_non_numeric_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    Dict[str, Dict[str, float]],
]:
    """
    Fit categorical mappings on training data only.

    Categories not observed during training receive code -1.
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    excluded = {
        DATETIME_COL,
        TARGET_COL,
        RAW_TARGET_COL,
        PANEL_GROUP_COL,
    }

    candidate_cols = [
        col for col in train_df.columns if col not in excluded
    ]

    category_mappings = {}

    for col in candidate_cols:
        if (
            pd.api.types.is_numeric_dtype(train_df[col])
            and pd.api.types.is_numeric_dtype(test_df[col])
        ):
            continue

        train_values = train_df[col].astype("string")
        test_values = test_df[col].astype("string")

        categories = sorted(
            train_values.dropna().unique().tolist()
        )
        mapping = {
            category: float(index)
            for index, category in enumerate(categories)
        }
        category_mappings[col] = mapping

        train_df[col] = (
            train_values.map(mapping).fillna(-1.0).astype(float)
        )
        test_df[col] = (
            test_values.map(mapping).fillna(-1.0).astype(float)
        )

    return train_df, test_df, category_mappings


def prepare_pipeline_data(
    config: dict,
    data_df: pd.DataFrame
) -> dict:
    """
    Prepare one configuration with a leakage-aware temporal procedure.

    This shared path is used by both offline evaluation and recommendation.
    """
    if DATETIME_COL not in data_df.columns:
        raise ValueError(
            f"Required datetime column '{DATETIME_COL}' is missing."
        )
    if TARGET_COL not in data_df.columns:
        raise ValueError(
            f"Required target column '{TARGET_COL}' is missing."
        )

    df = data_df.copy()
    df[DATETIME_COL] = pd.to_datetime(
        df[DATETIME_COL],
        errors="coerce",
    )
    df[TARGET_COL] = pd.to_numeric(
        df[TARGET_COL],
        errors="coerce",
    )
    df = df.dropna(
        subset=[DATETIME_COL, TARGET_COL]
    ).copy()
    df = df.sort_values(DATETIME_COL).reset_index(drop=True)

    # 1. Select optional input groups.
    df = apply_data_source_selection(df, config)

    # 2. Detect real external columns before generated features.
    real_external_cols = detect_real_external_columns(df)

    # 3. Determine the split before data-dependent preprocessing.
    test_start_date = get_temporal_split_date(df)

    # Pre-imputation training data for missingness descriptors.
    raw_train_df = df.loc[
        df[DATETIME_COL] < test_start_date
    ].copy()

    # Preserve the original target for evaluation.
    df[RAW_TARGET_COL] = df[TARGET_COL].astype(float)

    # 4. Missing-value handling.
    df = apply_missing_strategy(
        df=df,
        strategy=config.get("missing_strategy", "none"),
        test_start_date=test_start_date,
    )

    # 5. Training-fitted outlier handling.
    if config.get("outlier", False):
        outlier_train_df = df.loc[
            df[DATETIME_COL] < test_start_date
        ].copy()

        lower, upper = fit_target_outlier_bounds(outlier_train_df)

        df = apply_target_outlier_clipping(
            df=df,
            lower=lower,
            upper=upper,
        )

    # These transformations are inactive in the final search grids.
    if config.get("log", False):
        raise NotImplementedError(
            "Log-target transformation requires inverse transformation "
            "before forecast evaluation."
        )

    if config.get("diff24", False):
        raise NotImplementedError(
            "Target differencing requires reconstruction before "
            "forecast evaluation."
        )

    # 6. Target-history features.
    df = add_lag_features(
        df,
        config.get("lags", []),
    )
    df = add_rolling_features(
        df,
        config.get("rolling_windows", []),
    )

    # Rows with unavailable predictors cannot be modelled.
    df = df.dropna().reset_index(drop=True)

    if len(df) < MIN_ROWS_AFTER_PREPROCESS:
        raise ValueError("Not enough rows after preprocessing.")

    # 7. Fixed chronological split.
    train_df = df.loc[
        df[DATETIME_COL] < test_start_date
    ].copy()
    test_df = df.loc[
        df[DATETIME_COL] >= test_start_date
    ].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Temporal split produced an empty training or test set."
        )

    # 8. Training-fitted categorical encoding.
    (
        train_df,
        test_df,
        category_mappings,
    ) = encode_train_test_non_numeric_features(
        train_df=train_df,
        test_df=test_df,
    )

    feature_cols = [
        col
        for col in train_df.columns
        if col not in {
            TARGET_COL,
            RAW_TARGET_COL,
            DATETIME_COL,
            PANEL_GROUP_COL,
        }
    ]

    if not feature_cols:
        raise ValueError(
            "No forecasting feature columns remain after preprocessing."
        )

    real_external_cols_for_train = [
        col
        for col in real_external_cols
        if col in train_df.columns
    ]

    full_processed_df = pd.concat(
        [train_df, test_df],
        ignore_index=True,
    )

    return {
        "train_df": train_df,
        "test_df": test_df,
        "raw_train_df": raw_train_df,
        "full_processed_df": full_processed_df,
        "feature_cols": feature_cols,
        "real_external_cols_for_train": real_external_cols_for_train,
        "category_mappings": category_mappings,
        "test_start_date": test_start_date,
    }


def compute_naive_baseline(
    y_train: np.ndarray,
    y_test: np.ndarray
) -> np.ndarray:
    """Persistence baseline for a single time series."""
    if len(y_train) == 0:
        raise ValueError("The training target is empty.")
    if len(y_test) == 0:
        return np.array([])

    return np.concatenate(([y_train[-1]], y_test[:-1]))


def compute_grouped_naive_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = PANEL_GROUP_COL,
    target_col: str = RAW_TARGET_COL
) -> np.ndarray:
    """Persistence baseline calculated independently for each entity."""
    predictions = pd.Series(index=test_df.index, dtype=float)

    for entity_id, entity_test in test_df.groupby(
        group_col,
        sort=False,
    ):
        entity_test = entity_test.sort_values(DATETIME_COL)
        entity_train = train_df[
            train_df[group_col] == entity_id
        ].sort_values(DATETIME_COL)

        if entity_train.empty:
            predictions.loc[entity_test.index] = (
                train_df[target_col].iloc[-1]
            )
            continue

        last_train_value = entity_train[target_col].iloc[-1]

        entity_predictions = np.concatenate(
            (
                [last_train_value],
                entity_test[target_col].iloc[:-1].values,
            )
        )
        predictions.loc[entity_test.index] = entity_predictions

    return predictions.loc[test_df.index].values


def evaluate_pipeline(
    config: dict,
    data_df: pd.DataFrame,
    experiment_id: str = None
) -> dict:
    """Evaluate one forecasting-pipeline configuration."""
    if experiment_id is None:
        experiment_id = str(uuid.uuid4())

    df_original = data_df.copy()

    prepared = prepare_pipeline_data(
        config=config,
        data_df=data_df,
    )

    train_df = prepared["train_df"]
    test_df = prepared["test_df"]
    raw_train_df = prepared["raw_train_df"]
    full_processed_df = prepared["full_processed_df"]
    feature_cols = prepared["feature_cols"]
    real_external_cols_for_train = prepared[
        "real_external_cols_for_train"
    ]

    feature_cols_used = feature_cols.copy()

    y_train = train_df[TARGET_COL].to_numpy(dtype=float)
    # Final errors are always calculated against the original target.
    y_test = test_df[RAW_TARGET_COL].to_numpy(dtype=float)

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    X_test = test_df[feature_cols].to_numpy(dtype=float)

    from forecast_meta.meta_features import build_meta_feature_row

    feats = build_meta_feature_row(
        df=train_df,
        config=config,
        external_columns=real_external_cols_for_train,
        raw_df=raw_train_df,
    )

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
                enforce_invertibility=False,
            )
            fitted = model.fit(disp=False)
        else:
            model = ARIMA(y_train, order=order)
            fitted = model.fit()

        y_pred = fitted.forecast(steps=len(y_test))

    else:
        model = clone(config["model"])

        if config.get("scale", False):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    rmse_val = calculate_rmse(y_test, y_pred)
    mae_val = mean_absolute_error(y_test, y_pred)

    if (
        PANEL_GROUP_COL in train_df.columns
        and PANEL_GROUP_COL in test_df.columns
    ):
        y_naive = compute_grouped_naive_baseline(
            train_df=train_df,
            test_df=test_df,
            group_col=PANEL_GROUP_COL,
            target_col=RAW_TARGET_COL,
        )
    else:
        y_naive = compute_naive_baseline(
            train_df[RAW_TARGET_COL].to_numpy(dtype=float),
            y_test,
        )

    baseline_rmse = calculate_rmse(y_test, y_naive)
    delta_rmse = baseline_rmse - rmse_val

    delta_rmse_pct = (
        (delta_rmse / baseline_rmse) * 100
        if baseline_rmse != 0
        else 0.0
    )

    result = {
        "experiment_id": experiment_id,
        "run_timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_features_used": len(feature_cols_used),
        "features_used": ",".join(feature_cols_used),
        "real_external_cols": ",".join(
            real_external_cols_for_train
        ),
        "config_id": config["id"],
        "scenario": config["scenario"],
        "model_name": config["model_name"],
        "include_weather": int(
            config.get("include_weather", False)
        ),
        "include_holiday": int(
            config.get("include_holiday", False)
        ),
        "include_social": int(
            config.get("include_social", False)
        ),
        "include_meta": int(
            config.get("include_meta", False)
        ),
        "missing_strategy": config.get(
            "missing_strategy",
            "none",
        ),
        "scale": int(config.get("scale", False)),
        "outlier": int(config.get("outlier", False)),
        "log": int(config.get("log", False)),
        "diff24": int(config.get("diff24", False)),
        "n_lags": len(config.get("lags", []) or []),
        "n_rolling": len(
            config.get("rolling_windows", []) or []
        ),
        "data_n_rows_original": int(len(df_original)),
        "data_n_rows_after_preprocess": int(
            len(full_processed_df)
        ),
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
        "rmse": float(rmse_val),
        "mae": float(mae_val),
        "baseline_rmse": float(baseline_rmse),
        "delta_rmse": float(delta_rmse),
        "delta_rmse_pct": float(delta_rmse_pct),
        **feats,
    }

    return result