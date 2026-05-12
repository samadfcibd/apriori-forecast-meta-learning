# tests/test_recommender.py

import joblib
from forecast_meta.etl import load_data
from forecast_meta.recommender import predict_improvement

model = joblib.load("outputs/meta_model.pkl")

df = load_data("electricity")

pred = predict_improvement(df, "electricity", model)

print(pred)