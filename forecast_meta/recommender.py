# forecast_meta/recommender.py

import numpy as np
import joblib

# List of meta-feature names, in order, used by the meta-model
# META_FEATURE_COLUMNS = [
#     'length','mean','std','skew','kurtosis','pct_missing','acf1','trend_slope',
#     'dom_freq','price_volatility','social_corr','daily_var','temp_corr','spike_pct',
#     # plus encoded config flags:
#     'include_social','include_meta','include_weather','include_holiday',
#     'scale','outlier','log','diff24','n_lags','model_type','scenario'
# ]

meta_columns = joblib.load(
    "outputs/meta_feature_columns.pkl"
)

def predict_improvement(new_df, scenario, meta_model):

    from forecast_meta.meta_features import build_meta_feature_row

    external_cols = [
        c for c in new_df.columns
        if c not in ["Start date", "target", "hour", "dayofweek", "month"]
    ]

    class DummyConfig:
        pass

    dummy = DummyConfig()

    dummy.use_external_features = True
    dummy.scale = False
    dummy.clip_outliers = False
    dummy.add_lags = False
    dummy.lag_values = []
    dummy.add_rolling = False
    dummy.rolling_windows = []
    dummy.model_name = "xgboost"

    feats = build_meta_feature_row(
        new_df,
        dummy,
        external_cols
    )

    # match training feature order
    X_new = np.array([
        feats.get(f, 0.0)
        for f in meta_columns
    ]).reshape(1, -1)

    pred_delta = meta_model.predict(X_new)[0]

    return pred_delta
