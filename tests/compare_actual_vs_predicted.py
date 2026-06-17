import pandas as pd
from sqlalchemy import create_engine
from urllib.parse import quote_plus

from forecast_meta.config import (
    MYSQL_USER, MYSQL_PASSWORD, MYSQL_HOST, MYSQL_PORT, MYSQL_DB
)
from forecast_meta.etl import load_data
from forecast_meta.recommender import recommend_pipelines

EXPERIMENT_ID = "electricity_May2025_Apr2026"

DATABASE_URL = (
    f"mysql+pymysql://{MYSQL_USER}:{quote_plus(MYSQL_PASSWORD)}"
    f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
)

engine = create_engine(DATABASE_URL)

actual = pd.read_sql(
    f"""
    SELECT
        config_id,
        model_name,
        include_weather,
        include_holiday,
        missing_strategy,
        scale,
        outlier,
        log,
        diff24,
        n_lags,
        n_rolling,
        delta_rmse_pct AS actual_delta_rmse_pct
    FROM performance
    WHERE experiment_id = '{EXPERIMENT_ID}'
    """,
    engine
)

df = load_data("electricity")

pred = recommend_pipelines(
    df=df,
    scenario="electricity",
    top_k=10000,
    allowed_models=["ridge", "random_forest", "xgboost"],
    max_configs=None
)

merged = actual.merge(
    pred[["config_id", "predicted_delta_rmse_pct"]],
    on="config_id",
    how="left"
)

merged["abs_error"] = (
    merged["actual_delta_rmse_pct"] - merged["predicted_delta_rmse_pct"]
).abs()

print("\nTop actual configs:")
print(
    merged.sort_values("actual_delta_rmse_pct", ascending=False)
    .head(10)
    .to_string(index=False)
)

print("\nTop predicted configs:")
print(
    merged.sort_values("predicted_delta_rmse_pct", ascending=False)
    .head(10)
    .to_string(index=False)
)

print("\nPrediction quality:")
print("MAE:", merged["abs_error"].mean())
print("Correlation:", merged[["actual_delta_rmse_pct", "predicted_delta_rmse_pct"]].corr().iloc[0, 1])

print("\nWeather actual mean:")
print(merged.groupby("include_weather")["actual_delta_rmse_pct"].mean())

print("\nWeather predicted mean:")
print(merged.groupby("include_weather")["predicted_delta_rmse_pct"].mean())