# tests/validate_recommendation.py

from forecast_meta.etl import load_data
from forecast_meta.pipeline_gen import config_generator
from forecast_meta.forecaster import evaluate_pipeline
from forecast_meta.recommender import recommend_pipelines

df = load_data("electricity")

recommendations = recommend_pipelines(
    df=df,
    scenario="electricity",
    top_k=5,
    allowed_models=["ridge", "random_forest", "xgboost"],
    max_configs=None
)

print("\nTop recommendations:")
print(recommendations.to_string(index=False))

configs = config_generator("electricity")
configs = [
    c for c in configs
    if c["model_name"] in ["ridge", "random_forest", "xgboost"]
]

for _, rec in recommendations.iterrows():
    config_id = int(rec["config_id"])
    config = configs[config_id]

    result = evaluate_pipeline(
        config=config,
        data_df=df,
        experiment_id="recommendation_validation"
    )

    print("=" * 80)
    print(f"Config ID: {config_id}")
    print(f"Predicted improvement: {rec['predicted_delta_rmse_pct']:.2f}%")
    print(f"Actual improvement: {result['delta_rmse_pct']:.2f}%")
    print(f"Actual RMSE: {result['rmse']:.4f}")
    print(f"Baseline RMSE: {result['baseline_rmse']:.4f}")