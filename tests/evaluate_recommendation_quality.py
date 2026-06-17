import pandas as pd
from sqlalchemy import create_engine
from urllib.parse import quote_plus

from forecast_meta.config import (
    MYSQL_USER,
    MYSQL_PASSWORD,
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_DB,
)
from forecast_meta.etl import load_data
from forecast_meta.recommender import recommend_pipelines


EXPERIMENT_ID = "electricity_May2025_Apr2026"  # change if needed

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
    how="inner"
)

merged["actual_rank"] = merged["actual_delta_rmse_pct"].rank(
    ascending=False,
    method="min"
)

merged["predicted_rank"] = merged["predicted_delta_rmse_pct"].rank(
    ascending=False,
    method="min"
)

merged["abs_error"] = (
    merged["actual_delta_rmse_pct"]
    - merged["predicted_delta_rmse_pct"]
).abs()

# Basic prediction quality
mae = merged["abs_error"].mean()
corr = merged[
    ["actual_delta_rmse_pct", "predicted_delta_rmse_pct"]
].corr().iloc[0, 1]

# Top-k hit rate
actual_top_10 = set(
    merged.sort_values("actual_delta_rmse_pct", ascending=False)
    .head(10)["config_id"]
)

pred_top_10 = set(
    merged.sort_values("predicted_delta_rmse_pct", ascending=False)
    .head(10)["config_id"]
)

top10_overlap = actual_top_10.intersection(pred_top_10)

# Regret: actual best vs actual performance of predicted best
actual_best = merged.sort_values(
    "actual_delta_rmse_pct",
    ascending=False
).iloc[0]

predicted_best = merged.sort_values(
    "predicted_delta_rmse_pct",
    ascending=False
).iloc[0]

regret = (
    actual_best["actual_delta_rmse_pct"]
    - predicted_best["actual_delta_rmse_pct"]
)

print("=" * 80)
print("Recommendation quality")
print("=" * 80)

print(f"Rows compared: {len(merged)}")
print(f"MAE: {mae:.4f}")
print(f"Correlation: {corr:.4f}")

print("\nTop-10 overlap:")
print(f"{len(top10_overlap)} / 10")
print("Overlapping config IDs:", sorted(top10_overlap))

print("\nActual best config:")
print(actual_best.to_string())

print("\nPredicted best config:")
print(predicted_best.to_string())

print(f"\nRegret: {regret:.4f} percentage points")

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

print("\nActual mean by weather:")
print(
    merged.groupby("include_weather")["actual_delta_rmse_pct"]
    .agg(["count", "mean", "max"])
)

print("\nPredicted mean by weather:")
print(
    merged.groupby("include_weather")["predicted_delta_rmse_pct"]
    .agg(["count", "mean", "max"])
)