from forecast_meta.etl import load_data
from forecast_meta.recommender import (
    recommend_pipelines,
    explain_recommendation,
    compare_external_data_usefulness,
)

df = load_data("electricity")

recommendations = recommend_pipelines(
    df=df,
    scenario="electricity",
    top_k=10,
    allowed_models=["ridge", "random_forest", "xgboost"],
    max_configs=None
)

print("\nTop recommended forecasting pipelines:")
print(recommendations.to_string(index=False))

print("\nExplanations:")
for _, row in recommendations.iterrows():
    print("-", explain_recommendation(row))

# comparison = compare_external_data_usefulness(
#     df=df,
#     scenario="electricity",
#     allowed_models=["ridge", "random_forest", "xgboost"]
# )

# print("\nExternal data usefulness comparison:")
# print("Best without external data:")
# print(comparison["best_without_external"])

# print("\nBest with weather:")
# print(comparison["best_with_weather"])

# print("\nWeather gain:")
# print(comparison["weather_gain"])

# print("\nIs weather useful?")
# print(comparison["is_weather_useful"])