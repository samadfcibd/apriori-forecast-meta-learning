# forecast_meta/recommender.py

import joblib
import numpy as np
import pandas as pd

from forecast_meta.config import (
    DATETIME_COL,
    META_FEATURE_COLUMNS_FILE,
    META_MODEL_FILE,
    POKEMON_META_COLS,
    SCENARIO_POKEMON,
    SOCIAL_COLS,
    TARGET_COL,
    WEATHER_COLS,
    WEEKEND_COL,
)
from forecast_meta.forecaster import prepare_pipeline_data
from forecast_meta.meta_features import build_meta_feature_row
from forecast_meta.pipeline_gen import config_generator


def standardize_recommendation_input(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    datetime_col: str = DATETIME_COL
) -> pd.DataFrame:
    """Convert input target and datetime columns to the common schema."""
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
    )
    df = df.sort_values(
        DATETIME_COL
    ).reset_index(drop=True)

    return df


def make_effective_config(
    df: pd.DataFrame,
    config: dict
) -> dict:
    """Disable source flags when their columns are unavailable."""
    effective_config = config.copy()

    has_weather = any(
        col in df.columns for col in WEATHER_COLS
    )
    has_social = any(
        col in df.columns for col in SOCIAL_COLS
    )
    has_meta = any(
        col in df.columns for col in POKEMON_META_COLS
    )
    has_weekend = WEEKEND_COL in df.columns

    if not has_weather:
        effective_config["include_weather"] = False
    if not has_social:
        effective_config["include_social"] = False
    if not has_meta:
        effective_config["include_meta"] = False
    if not has_weekend:
        effective_config["include_holiday"] = False

    return effective_config


def load_meta_model(
    model_path: str = META_MODEL_FILE,
    columns_path: str = META_FEATURE_COLUMNS_FILE
):
    """Load the trained meta-model and required feature order."""
    meta_model = joblib.load(model_path)
    meta_columns = joblib.load(columns_path)

    return meta_model, meta_columns


def prepare_meta_feature_input_for_recommendation(
    df: pd.DataFrame,
    config: dict
):
    """
    Reuse exactly the same leakage-aware preparation path as offline
    forecasting evaluation.
    """
    prepared = prepare_pipeline_data(
        config=config,
        data_df=df,
    )

    return (
        prepared["train_df"],
        prepared["raw_train_df"],
        prepared["real_external_cols_for_train"],
    )


def predict_config_improvement(
    df: pd.DataFrame,
    config: dict,
    meta_model,
    meta_columns
) -> float:
    """Predict expected percentage RMSE improvement for one config."""
    effective_config = make_effective_config(df, config)

    (
        train_df,
        raw_train_df,
        real_external_cols_for_train,
    ) = prepare_meta_feature_input_for_recommendation(
        df=df,
        config=effective_config,
    )

    features = build_meta_feature_row(
        df=train_df,
        config=effective_config,
        external_columns=real_external_cols_for_train,
        raw_df=raw_train_df,
    )

    X_new = np.array(
        [
            features.get(col, 0.0)
            for col in meta_columns
        ],
        dtype=float,
    ).reshape(1, -1)

    return float(meta_model.predict(X_new)[0])


def recommend_pipelines(
    df: pd.DataFrame,
    scenario: str,
    top_k: int = 10,
    allowed_models=None,
    max_configs=None,
    target_col: str = TARGET_COL,
    datetime_col: str = DATETIME_COL
) -> pd.DataFrame:
    """Score and rank candidate forecasting-pipeline configurations."""
    df = standardize_recommendation_input(
        df=df,
        target_col=target_col,
        datetime_col=datetime_col,
    )

    meta_model, meta_columns = load_meta_model()
    configs = config_generator(scenario)

    if allowed_models is not None:
        configs = [
            config
            for config in configs
            if config["model_name"] in allowed_models
        ]

    if max_configs is not None:
        configs = configs[:max_configs]

    recommendations = []

    for config in configs:
        try:
            effective_config = make_effective_config(
                df,
                config,
            )

            predicted_delta_pct = predict_config_improvement(
                df=df,
                config=effective_config,
                meta_model=meta_model,
                meta_columns=meta_columns,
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
                    "missing_strategy",
                    "none",
                ),
                "scale": int(
                    effective_config.get("scale", False)
                ),
                "outlier": int(
                    effective_config.get("outlier", False)
                ),
                "log": int(
                    effective_config.get("log", False)
                ),
                "diff24": int(
                    effective_config.get("diff24", False)
                ),
                "n_lags": len(
                    effective_config.get("lags", []) or []
                ),
                "lags": str(
                    effective_config.get("lags", [])
                ),
                "n_rolling": len(
                    effective_config.get(
                        "rolling_windows",
                        [],
                    ) or []
                ),
                "rolling_windows": str(
                    effective_config.get(
                        "rolling_windows",
                        [],
                    )
                ),
                "predicted_delta_rmse_pct": predicted_delta_pct,
            })

        except Exception as exc:
            print(
                "Recommendation failed for "
                f"config_id={config.get('id')}: {exc}"
            )

    recommendations_df = pd.DataFrame(recommendations)

    if recommendations_df.empty:
        raise ValueError("No recommendations were generated.")

    recommendations_df = (
        recommendations_df
        .sort_values(
            "predicted_delta_rmse_pct",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    return recommendations_df.head(top_k)


def explain_recommendation(row) -> str:
    """Produce a scenario-independent explanation."""
    predicted_delta = float(
        row["predicted_delta_rmse_pct"]
    )

    if predicted_delta >= 0:
        performance_text = (
            "improve RMSE by approximately "
            f"{predicted_delta:.2f}%"
        )
    else:
        performance_text = (
            "perform approximately "
            f"{abs(predicted_delta):.2f}% worse"
        )

    additional_inputs = []

    if int(row.get("include_weather", 0)) == 1:
        additional_inputs.append("weather")
    if int(row.get("include_holiday", 0)) == 1:
        additional_inputs.append("weekend/calendar")
    if int(row.get("include_social", 0)) == 1:
        additional_inputs.append("social/YouTube")
    if int(row.get("include_meta", 0)) == 1:
        additional_inputs.append("card metadata")

    if additional_inputs:
        input_text = ", ".join(additional_inputs)
    else:
        input_text = "no optional source or weekend feature"

    return (
        f"Config {row['config_id']} uses "
        f"{row['model_name']} with {input_text}, "
        f"missing_strategy={row['missing_strategy']}, "
        f"lags={row['lags']}, "
        f"rolling_windows={row['rolling_windows']}, "
        f"log={int(row.get('log', 0))}, "
        f"outlier={int(row.get('outlier', 0))}, "
        f"scale={int(row.get('scale', 0))}. "
        "The meta-model predicts that this pipeline will "
        f"{performance_text} compared with the naïve baseline."
    )


def compare_external_data_usefulness(
    df: pd.DataFrame,
    scenario: str,
    top_k: int = 10000,
    allowed_models=None,
    target_col: str = TARGET_COL,
    datetime_col: str = DATETIME_COL
) -> dict:
    """Compare strict no-external and weather-enabled candidates."""
    recs = recommend_pipelines(
        df=df,
        scenario=scenario,
        top_k=top_k,
        allowed_models=allowed_models,
        max_configs=None,
        target_col=target_col,
        datetime_col=datetime_col,
    )

    without_external = recs[
        (recs["include_weather"] == 0)
        & (recs["include_holiday"] == 0)
        & (recs["include_social"] == 0)
        & (recs["include_meta"] == 0)
    ]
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

    if (
        best_without_external is not None
        and best_with_weather is not None
    ):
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


def compare_holiday_usefulness(
    df: pd.DataFrame,
    scenario: str,
    top_k: int = 10000,
    allowed_models=None,
    target_col: str = TARGET_COL,
    datetime_col: str = DATETIME_COL
) -> dict:
    """Compare candidates without and with the weekend indicator."""
    recs = recommend_pipelines(
        df=df,
        scenario=scenario,
        top_k=top_k,
        allowed_models=allowed_models,
        max_configs=None,
        target_col=target_col,
        datetime_col=datetime_col,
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

    if (
        best_without_holiday is not None
        and best_with_holiday is not None
    ):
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
    """Compare Pokémon candidates without and with social data."""
    recs = recommend_pipelines(
        df=df,
        scenario=scenario,
        top_k=top_k,
        allowed_models=allowed_models,
        max_configs=None,
        target_col=target_col,
        datetime_col=datetime_col,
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
            social_gain is not None and social_gain > 0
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
    """Compare Pokémon candidates without and with metadata."""
    recs = recommend_pipelines(
        df=df,
        scenario=scenario,
        top_k=top_k,
        allowed_models=allowed_models,
        max_configs=None,
        target_col=target_col,
        datetime_col=datetime_col,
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
            metadata_gain is not None and metadata_gain > 0
        ),
    }