# tests/test_recommender.py

from forecast_meta.etl import load_data
from forecast_meta.recommender import recommend_pipelines, explain_recommendation

df = load_data("electricity")

recommendations = recommend_pipelines(
    df=df,
    scenario="electricity",
    top_k=10,
    allowed_models=["ridge", "random_forest", "xgboost"],
    max_configs=200
)

print("\nTop recommended forecasting pipelines:")
print(recommendations.to_string(index=False))

print("\nExplanations:")
for _, row in recommendations.iterrows():
    print("-", explain_recommendation(row))