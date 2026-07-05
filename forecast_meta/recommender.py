# forecast_meta/recommender.py

import joblib
import numpy as np
import pandas as pd

from forecast_meta.config import (
    META_FEATURE_COLUMNS_FILE,
    META_MODEL_FILE,
    MIN_ROWS_AFTER_PREPROCESS,
    TARGET_COL,
    DATETIME_COL,
    WEATHER_COLS,
    SOCIAL_COLS,
    POKEMON_META_COLS,
    TRAIN_RATIO,
    WEEKEND_COL,
    SCENARIO_POKEMON,
)

from forecast_meta.meta_features import build_meta_feature_row
from forecast_meta.pipeline_gen import config_generator

from forecast_meta.forecaster import (
    apply_data_source_selection,
    apply_missing_strategy,
    apply_target_outlier_clipping,
    add_lag_features,
    add_rolling_features,
    encode_non_numeric_features,
    detect_real_external_columns,
)


# ---------------------------------------------------------------------
# Input standardization
# ---------------------------------------------------------------------
def standardize_recommendation_input(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    datetime_col: str = DATETIME_COL
) -> pd.DataFrame:
    """
    Convert any user-provided dataset into the internal standard format.

    Internal format:
        - DATETIME_COL, currently "Start date"
        - TARGET_COL, currently "target"

    Example:
        Electricity raw target: "total_generation"
        Pokemon raw target: "price"

    After this function, both become:
        - target
        - Start date
    """

    df = df.copy()

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    if datetime_col not in df.columns:
        raise ValueError(
            f"Datetime column '{datetime_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    rename_map = {}

    if target_col != TARGET_COL:
        rename_map[target_col] = TARGET_COL

    if datetime_col != DATETIME_COL:
        rename_map[datetime_col] = DATETIME_COL

    df = df.rename(columns=rename_map)

    df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    df = df.dropna(subset=[DATETIME_COL, TARGET_COL])
    df = df.sort_values(DATETIME_COL).reset_index(drop=True)

    return df


# ---------------------------------------------------------------------
# Effective config handling
# ---------------------------------------------------------------------
def make_effective_config(df: pd.DataFrame, config: dict) -> dict:
    """
    Adjust config flags based on data that actually exists.

    Example:
    If config says include_weather=True but the uploaded dataset has no
    weather columns, then include_weather becomes False.

    This prevents misleading recommendations.
    """

    effective_config = config.copy()

    has_weather = any(c in df.columns for c in WEATHER_COLS)
    has_social = any(c in df.columns for c in SOCIAL_COLS)
    has_meta = any(c in df.columns for c in POKEMON_META_COLS)
    has_holiday = WEEKEND_COL in df.columns

    if not has_weather:
        effective_config["include_weather"] = False

    if not has_social:
        effective_config["include_social"] = False

    if not has_meta:
        effective_config["include_meta"] = False

    if not has_holiday:
        effective_config["include_holiday"] = False

    return effective_config


# ---------------------------------------------------------------------
# Meta-model loading
# ---------------------------------------------------------------------
def load_meta_model(
    model_path: str = META_MODEL_FILE,
    columns_path: str = META_FEATURE_COLUMNS_FILE
):
    """
    Load trained meta-model and meta-feature column order.
    """

    meta_model = joblib.load(model_path)
    meta_columns = joblib.load(columns_path)

    return meta_model, meta_columns


# ---------------------------------------------------------------------
# IMPORTANT FIX:
# Prepare recommendation input exactly like training pipeline
# ---------------------------------------------------------------------
def prepare_meta_feature_input_for_recommendation(
    df: pd.DataFrame,
    config: dict
):
    """
    Prepare the dataframe for meta-feature extraction in the same way as
    evaluate_pipeline() does during experiment training.

    During training, meta-features are extracted after:
        1. data-source selection
        2. missing-value handling
        3. outlier handling
        4. log/diff transformation
        5. lag/rolling feature creation
        6. dropna
        7. non-numeric encoding
        8. temporal train split

    The recommender must do the same. Otherwise the meta-model receives
    different feature distributions than it saw during training.
    """

    df = df.copy()
    df = df.sort_values(DATETIME_COL).reset_index(drop=True)

    # -------------------------------------------------------------
    # 1. Select data sources
    # -------------------------------------------------------------
    df = apply_data_source_selection(df, config)

    # -------------------------------------------------------------
    # 2. Missing-value handling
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
    # Detect real external columns BEFORE lag/rolling creation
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
    df = add_lag_features(
        df,
        config.get("lags", [])
    )

    df = add_rolling_features(
        df,
        config.get("rolling_windows", [])
    )

    # -------------------------------------------------------------
    # 7. Drop rows created by lag/diff/rolling
    # -------------------------------------------------------------
    df = df.dropna().reset_index(drop=True)

    if len(df) < MIN_ROWS_AFTER_PREPROCESS:
        raise ValueError(
            "Not enough rows after recommendation preprocessing."
        )

    # -------------------------------------------------------------
    # 8. Encode categorical/non-numeric features
    # This mirrors evaluate_pipeline()
    # -------------------------------------------------------------
    df = encode_non_numeric_features(df)

    # -------------------------------------------------------------
    # 9. Temporal train split
    # Meta-features during training were extracted from train_df only.
    # -------------------------------------------------------------
    unique_dates = (
        df[DATETIME_COL]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    date_split_index = int(TRAIN_RATIO * len(unique_dates))

    if date_split_index <= 0 or date_split_index >= len(unique_dates):
        raise ValueError(
            "Not enough distinct dates for recommendation temporal split."
        )

    test_start_date = unique_dates.iloc[date_split_index]

    train_df = df.loc[
        df[DATETIME_COL] < test_start_date
    ].copy()

    real_external_cols_for_train = [
        c for c in real_external_cols
        if c in train_df.columns
    ]

    return train_df, real_external_cols_for_train


# ---------------------------------------------------------------------
# Predict one config
# ---------------------------------------------------------------------
def predict_config_improvement(
    df: pd.DataFrame,
    config: dict,
    meta_model,
    meta_columns
) -> float:
    """
    Predict expected delta_rmse_pct for one configuration.

    This version prepares the dataframe exactly like evaluate_pipeline()
    before extracting meta-features.
    """

    effective_config = make_effective_config(df, config)

    train_df, real_external_cols_for_train = (
        prepare_meta_feature_input_for_recommendation(
            df=df,
            config=effective_config
        )
    )

    feats = build_meta_feature_row(
        train_df,
        effective_config,
        real_external_cols_for_train
    )

    X_new = np.array([
        feats.get(col, 0.0)
        for col in meta_columns
    ]).reshape(1, -1)

    pred = float(meta_model.predict(X_new)[0])

    return pred


# ---------------------------------------------------------------------
# Recommend top-k pipelines
# ---------------------------------------------------------------------
def recommend_pipelines(
    df: pd.DataFrame,
    scenario: str,
    top_k: int = 10,
    allowed_models=None,
    max_configs=None,
    target_col: str = TARGET_COL,
    datetime_col: str = DATETIME_COL
) -> pd.DataFrame:
    """
    Recommend top forecasting pipeline configurations.

    The user can provide:
        - target_col
        - datetime_col

    Internally, the system converts them to:
        - TARGET_COL = "target"
        - DATETIME_COL = "Start date"
    """

    df = standardize_recommendation_input(
        df=df,
        target_col=target_col,
        datetime_col=datetime_col
    )

    meta_model, meta_columns = load_meta_model()

    configs = config_generator(scenario)

    if allowed_models is not None:
        configs = [
            c for c in configs
            if c["model_name"] in allowed_models
        ]

    if max_configs is not None:
        configs = configs[:max_configs]

    recommendations = []

    for config in configs:
        try:
            effective_config = make_effective_config(df, config)

            pred_delta_pct = predict_config_improvement(
                df=df,
                config=effective_config,
                meta_model=meta_model,
                meta_columns=meta_columns
            )

            recommendations.append({
                "config_id": effective_config["id"],
                "scenario": effective_config["scenario"],
                "model_name": effective_config["model_name"],

                "include_weather": int(
                    effective_config.get("include_weather", False)
                ),
                "include_holiday": int(
                    effective_config.get("include_holiday", False)
                ),
                "include_social": int(
                    effective_config.get("include_social", False)
                ),
                "include_meta": int(
                    effective_config.get("include_meta", False)
                ),

                "missing_strategy": effective_config.get(
                    "missing_strategy", "none"
                ),
                "scale": int(effective_config.get("scale", False)),
                "outlier": int(effective_config.get("outlier", False)),
                "log": int(effective_config.get("log", False)),
                "diff24": int(effective_config.get("diff24", False)),

                "n_lags": len(effective_config.get("lags", []) or []),
                "lags": str(effective_config.get("lags", [])),

                "n_rolling": len(
                    effective_config.get("rolling_windows", []) or []
                ),
                "rolling_windows": str(
                    effective_config.get("rolling_windows", [])
                ),

                "predicted_delta_rmse_pct": pred_delta_pct,
            })

        except Exception as e:
            print(
                f"Recommendation failed for "
                f"config_id={config.get('id')}: {e}"
            )

    rec_df = pd.DataFrame(recommendations)

    if rec_df.empty:
        raise ValueError("No recommendations were generated.")

    rec_df = rec_df.sort_values(
        "predicted_delta_rmse_pct",
        ascending=False
    ).reset_index(drop=True)

    return rec_df.head(top_k)


# ---------------------------------------------------------------------
# Explanation
# ---------------------------------------------------------------------
def explain_recommendation(row) -> str:
    """
    Produce a scenario-independent human-readable explanation.
    """

    predicted_delta = float(
        row["predicted_delta_rmse_pct"]
    )

    if predicted_delta >= 0:
        performance_text = (
            f"improve RMSE by approximately "
            f"{predicted_delta:.2f}%"
        )
    else:
        performance_text = (
            f"perform approximately "
            f"{abs(predicted_delta):.2f}% worse"
        )

    external_sources = []

    if int(row.get("include_weather", 0)) == 1:
        external_sources.append("weather")

    if int(row.get("include_holiday", 0)) == 1:
        external_sources.append("holiday/calendar")

    if int(row.get("include_social", 0)) == 1:
        external_sources.append("social/YouTube")

    if int(row.get("include_meta", 0)) == 1:
        external_sources.append("card metadata")

    if external_sources:
        external_text = ", ".join(external_sources)
    else:
        external_text = "no external data"

    return (
        f"Config {row['config_id']} uses "
        f"{row['model_name']} with "
        f"{external_text}, "
        f"missing_strategy={row['missing_strategy']}, "
        f"lags={row['lags']}, "
        f"rolling_windows={row['rolling_windows']}, "
        f"log={int(row.get('log', 0))}, "
        f"outlier={int(row.get('outlier', 0))}, "
        f"scale={int(row.get('scale', 0))}. "
        f"The meta-model predicts that this pipeline will "
        f"{performance_text} compared with the naïve baseline."
    )


# ---------------------------------------------------------------------
# Compare usefulness of external data
# ---------------------------------------------------------------------
def compare_external_data_usefulness(
    df: pd.DataFrame,
    scenario: str,
    top_k: int = 10000,
    allowed_models=None,
    target_col: str = TARGET_COL,
    datetime_col: str = DATETIME_COL
) -> dict:
    """
    Compare the best predicted pipeline without external data
    against the best predicted pipeline with weather.

    For electricity:
        external data = weather
        holiday/weekend is treated separately as calendar context.
    """

    recs = recommend_pipelines(
        df=df,
        scenario=scenario,
        top_k=top_k,
        allowed_models=allowed_models,
        max_configs=None,
        target_col=target_col,
        datetime_col=datetime_col
    )

    # Strict no-external baseline:
    # no weather, no social, no metadata.
    # Holiday is excluded here to make the comparison clean.
    without_external = recs[
        (recs["include_weather"] == 0)
        & (recs["include_holiday"] == 0)
        & (recs["include_social"] == 0)
        & (recs["include_meta"] == 0)
    ]

    # Weather-based candidates
    with_weather = recs[
        recs["include_weather"] == 1
    ]

    best_without_external = (
        without_external.iloc[0].to_dict()
        if not without_external.empty
        else None
    )

    best_with_weather = (
        with_weather.iloc[0].to_dict()
        if not with_weather.empty
        else None
    )

    if best_without_external is not None and best_with_weather is not None:
        weather_gain = (
            best_with_weather["predicted_delta_rmse_pct"]
            - best_without_external["predicted_delta_rmse_pct"]
        )
    else:
        weather_gain = None

    return {
        "best_without_external": best_without_external,
        "best_with_weather": best_with_weather,
        "weather_gain": weather_gain,
        "is_weather_useful": (
            weather_gain is not None and weather_gain > 0
        ),
    }


# ---------------------------------------------------------------------
# Optional: compare best with/without holiday
# ---------------------------------------------------------------------
def compare_holiday_usefulness(
    df: pd.DataFrame,
    scenario: str,
    top_k: int = 10000,
    allowed_models=None,
    target_col: str = TARGET_COL,
    datetime_col: str = DATETIME_COL
) -> dict:
    """
    Compare the best predicted pipeline without holiday/weekend feature
    against the best predicted pipeline with holiday/weekend feature.
    """

    recs = recommend_pipelines(
        df=df,
        scenario=scenario,
        top_k=top_k,
        allowed_models=allowed_models,
        max_configs=None,
        target_col=target_col,
        datetime_col=datetime_col
    )

    without_holiday = recs[
        recs["include_holiday"] == 0
    ]

    with_holiday = recs[
        recs["include_holiday"] == 1
    ]

    best_without_holiday = (
        without_holiday.iloc[0].to_dict()
        if not without_holiday.empty
        else None
    )

    best_with_holiday = (
        with_holiday.iloc[0].to_dict()
        if not with_holiday.empty
        else None
    )

    if best_without_holiday is not None and best_with_holiday is not None:
        holiday_gain = (
            best_with_holiday["predicted_delta_rmse_pct"]
            - best_without_holiday["predicted_delta_rmse_pct"]
        )
    else:
        holiday_gain = None

    return {
        "best_without_holiday": best_without_holiday,
        "best_with_holiday": best_with_holiday,
        "holiday_gain": holiday_gain,
        "is_holiday_useful": (
            holiday_gain is not None and holiday_gain > 0
        ),
    }

def compare_social_data_usefulness(
    df: pd.DataFrame,
    scenario: str = SCENARIO_POKEMON,
    top_k: int = 10000,
    allowed_models=None,
    target_col: str = TARGET_COL,
    datetime_col: str = DATETIME_COL
) -> dict:
    """
    Compare the best predicted Pokémon pipeline without social data
    against the best predicted pipeline with social data.
    """

    recs = recommend_pipelines(
        df=df,
        scenario=scenario,
        top_k=top_k,
        allowed_models=allowed_models,
        max_configs=None,
        target_col=target_col,
        datetime_col=datetime_col
    )

    without_social = recs[
        recs["include_social"] == 0
    ]

    with_social = recs[
        recs["include_social"] == 1
    ]

    best_without_social = (
        without_social.iloc[0].to_dict()
        if not without_social.empty
        else None
    )

    best_with_social = (
        with_social.iloc[0].to_dict()
        if not with_social.empty
        else None
    )

    if (
        best_without_social is not None
        and best_with_social is not None
    ):
        social_gain = (
            best_with_social["predicted_delta_rmse_pct"]
            - best_without_social["predicted_delta_rmse_pct"]
        )
    else:
        social_gain = None

    return {
        "best_without_social": best_without_social,
        "best_with_social": best_with_social,
        "social_gain": social_gain,
        "is_social_useful": (
            social_gain is not None
            and social_gain > 0
        ),
    }


def compare_metadata_usefulness(
    df: pd.DataFrame,
    scenario: str = SCENARIO_POKEMON,
    top_k: int = 10000,
    allowed_models=None,
    target_col: str = TARGET_COL,
    datetime_col: str = DATETIME_COL
) -> dict:
    """
    Compare the best predicted Pokémon pipeline without metadata
    against the best predicted pipeline with metadata.
    """

    recs = recommend_pipelines(
        df=df,
        scenario=scenario,
        top_k=top_k,
        allowed_models=allowed_models,
        max_configs=None,
        target_col=target_col,
        datetime_col=datetime_col
    )

    without_metadata = recs[
        recs["include_meta"] == 0
    ]

    with_metadata = recs[
        recs["include_meta"] == 1
    ]

    best_without_metadata = (
        without_metadata.iloc[0].to_dict()
        if not without_metadata.empty
        else None
    )

    best_with_metadata = (
        with_metadata.iloc[0].to_dict()
        if not with_metadata.empty
        else None
    )

    if (
        best_without_metadata is not None
        and best_with_metadata is not None
    ):
        metadata_gain = (
            best_with_metadata["predicted_delta_rmse_pct"]
            - best_without_metadata["predicted_delta_rmse_pct"]
        )
    else:
        metadata_gain = None

    return {
        "best_without_metadata": best_without_metadata,
        "best_with_metadata": best_with_metadata,
        "metadata_gain": metadata_gain,
        "is_metadata_useful": (
            metadata_gain is not None
            and metadata_gain > 0
        ),
    }