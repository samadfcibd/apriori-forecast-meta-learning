# forecast_meta/recommender.py

import joblib
import numpy as np
import pandas as pd

from forecast_meta.config import TARGET_COL, DATETIME_COL
from forecast_meta.meta_features import build_meta_feature_row
from forecast_meta.pipeline_gen import config_generator


def get_real_external_columns(df: pd.DataFrame, config: dict) -> list:
    """
    Detect real external columns for recommendation.

    Do not count:
        - timestamp
        - target
        - basic calendar features
        - generated lag/rolling features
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

        if col.startswith(f"{TARGET_COL}_lag_"):
            continue

        if col.startswith(f"{TARGET_COL}_roll_"):
            continue

        external_cols.append(col)

    # Respect config flags
    if not config.get("include_weather", False):
        external_cols = [
            c for c in external_cols
            if not c.startswith("temperature")
            and not c.startswith("windspeed")
            and not c.startswith("cloudcover")
            and not c.startswith("shortwave")
        ]

    return external_cols


def load_meta_model(
    model_path="outputs/meta_model.pkl",
    columns_path="outputs/meta_feature_columns.pkl"
):
    """
    Load trained meta-model and feature column order.
    """

    meta_model = joblib.load(model_path)
    meta_columns = joblib.load(columns_path)

    return meta_model, meta_columns


def predict_config_improvement(
    df: pd.DataFrame,
    config: dict,
    meta_model,
    meta_columns
) -> float:
    """
    Predict expected delta_rmse_pct for one configuration.
    """

    external_cols = get_real_external_columns(df, config)

    feats = build_meta_feature_row(
        df,
        config,
        external_cols
    )

    X_new = np.array([
        feats.get(col, 0.0)
        for col in meta_columns
    ]).reshape(1, -1)

    pred = float(meta_model.predict(X_new)[0])

    return pred


def recommend_pipelines(
    df: pd.DataFrame,
    scenario: str,
    top_k: int = 10,
    allowed_models=None,
    max_configs=None
) -> pd.DataFrame:
    """
    Recommend top forecasting pipeline configurations.

    Returns a dataframe sorted by predicted improvement.
    """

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
            pred_delta_pct = predict_config_improvement(
                df=df,
                config=config,
                meta_model=meta_model,
                meta_columns=meta_columns
            )

            recommendations.append({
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
                "lags": str(config.get("lags", [])),
                "n_rolling": len(config.get("rolling_windows", []) or []),
                "rolling_windows": str(config.get("rolling_windows", [])),
                "predicted_delta_rmse_pct": pred_delta_pct,
            })

        except Exception as e:
            print(f"Recommendation failed for config_id={config.get('id')}: {e}")

    rec_df = pd.DataFrame(recommendations)

    if rec_df.empty:
        raise ValueError("No recommendations were generated.")

    rec_df = rec_df.sort_values(
        "predicted_delta_rmse_pct",
        ascending=False
    ).reset_index(drop=True)

    return rec_df.head(top_k)


def explain_recommendation(row) -> str:
    """
    Human-readable explanation for one recommended config.
    """

    pred = row["predicted_delta_rmse_pct"]

    if pred >= 0:
        direction = f"improve RMSE by approximately {pred:.2f}%"
    else:
        direction = f"reduce performance by approximately {abs(pred):.2f}%"

    explanation = (
        f"Config {row['config_id']} uses {row['model_name']} with "
        f"missing_strategy={row['missing_strategy']}, "
        f"lags={row['lags']}, rolling_windows={row['rolling_windows']}, "
        f"include_weather={row['include_weather']}. "
        f"The meta-model predicts this configuration will {direction} "
        f"compared with the naive baseline."
    )

    return explanation