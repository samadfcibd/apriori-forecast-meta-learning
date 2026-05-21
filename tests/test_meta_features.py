# tests/test_meta_features.py

from forecast_meta.etl import load_data
from forecast_meta.pipeline_gen import config_generator
from forecast_meta.meta_features import build_meta_feature_row
from forecast_meta.config import TARGET_COL, DATETIME_COL

df = load_data("electricity")
config = config_generator("electricity")[0]

external_cols = [
    c for c in df.columns
    if c not in [DATETIME_COL, TARGET_COL, "hour", "dayofweek", "month", "is_weekend"]
]

features = build_meta_feature_row(df, config, external_cols)

print(features)
print(f"Number of features: {len(features)}")

assert len(features) > 0
assert "meta_n_obs" in features
assert "cfg_model_xgb" in features