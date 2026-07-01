# forecast_meta/pipeline_gen.py

from itertools import product

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

def config_generator(scenario: str):
    """
    Generate forecasting pipeline configurations.

    Each config contains:
        - data-source choices
        - preprocessing choices
        - feature engineering choices
        - model choice
    """
    if scenario == "pokemon":
        
        data_opts = [
        {
            "include_social": False,
            "include_meta": False,
            "include_weather": False,
            "include_holiday": False,
        },
        {
            "include_social": True,
            "include_meta": False,
            "include_weather": False,
            "include_holiday": False,
        },
        {
            "include_social": False,
            "include_meta": True,
            "include_weather": False,
            "include_holiday": False,
        },
        {
            "include_social": True,
            "include_meta": True,
            "include_weather": False,
            "include_holiday": False,
        },
    ]

        # preprocessing_opts = [
        #     {"missing_strategy": "none",        "log": False, "outlier": False, "scale": False, "diff24": False},
        #     {"missing_strategy": "ffill",       "log": False, "outlier": False, "scale": False, "diff24": False},
        #     {"missing_strategy": "interpolate", "log": False, "outlier": False, "scale": False, "diff24": False},
        #     {"missing_strategy": "ffill",       "log": True,  "outlier": False, "scale": False, "diff24": False},
        #     {"missing_strategy": "ffill",       "log": False, "outlier": True,  "scale": False, "diff24": False},
        # ]
        preprocessing_opts = [
            {"missing_strategy": "none",  "log": False, "outlier": False, "scale": False, "diff24": False},
            {"missing_strategy": "ffill", "log": False, "outlier": False, "scale": False, "diff24": False},
            {"missing_strategy": "ffill", "log": False, "outlier": True,  "scale": False, "diff24": False},
        ]

        feature_opts = [
            {"lags": [],       "rolling_windows": []},
            {"lags": [1],      "rolling_windows": []},
            {"lags": [7],      "rolling_windows": []},
            {"lags": [1, 7],   "rolling_windows": [7]},
            {"lags": [7, 14],  "rolling_windows": [7, 14]},
        ]

    elif scenario == "electricity":
        data_opts = [
            {
                "include_weather": False,
                "include_holiday": False,
                "include_social": False,
                "include_meta": False,
            },
            {
                "include_weather": False,
                "include_holiday": True,
                "include_social": False,
                "include_meta": False,
            },
            {
                "include_weather": True,
                "include_holiday": False,
                "include_social": False,
                "include_meta": False,
            },
            {
                "include_weather": True,
                "include_holiday": True,
                "include_social": False,
                "include_meta": False,
            },
        ]
        
        # preprocessing_opts = [
        #     {"missing_strategy": "none",        "log": False, "outlier": False, "scale": False, "diff24": False},
        #     {"missing_strategy": "ffill",       "log": False, "outlier": False, "scale": False, "diff24": False},
        #     {"missing_strategy": "interpolate", "log": False, "outlier": False, "scale": False, "diff24": False},
        #     {"missing_strategy": "ffill",       "log": False, "outlier": True,  "scale": False, "diff24": False},
        #     {"missing_strategy": "ffill",       "log": False, "outlier": False, "scale": True,  "diff24": False},
        #     {"missing_strategy": "ffill",       "log": False, "outlier": False, "scale": False, "diff24": True},
        # ]
        preprocessing_opts = [
            {"missing_strategy": "none",        "log": False, "outlier": False, "scale": False, "diff24": False},
            {"missing_strategy": "ffill",       "log": False, "outlier": False, "scale": False, "diff24": False},
            {"missing_strategy": "interpolate", "log": False, "outlier": False, "scale": False, "diff24": False},
            {"missing_strategy": "ffill",       "log": False, "outlier": True,  "scale": False, "diff24": False},
            {"missing_strategy": "ffill",       "log": False, "outlier": False, "scale": True,  "diff24": False},
        ]
        feature_opts = [
            {"lags": [],             "rolling_windows": []},
            {"lags": [1],            "rolling_windows": []},
            {"lags": [24],           "rolling_windows": []},
            {"lags": [1, 24],        "rolling_windows": [24]},
            {"lags": [24, 48],       "rolling_windows": [24, 48]},
            {"lags": [24, 168],      "rolling_windows": [24, 168]},
        ]
        # models = [
        #     {"name": "arima", "order": (1, 0, 1), "seasonal_order": (1, 1, 1, 24), "model": None},
        #     {"name": "xgboost", "model": XGBRegressor(n_estimators=80, learning_rate=0.05, max_depth=4, random_state=42)},
        #     {"name": "random_forest", "model": RandomForestRegressor(n_estimators=100, random_state=42)},
        #     {"name": "ridge", "model": Ridge(alpha=1.0)},
        # ]
    else:
        raise ValueError(f"Unknown scenario: {scenario}")


    model_opts = [
        {
            "model_name": "ridge",
            "model": Ridge()
        },
        {
            "model_name": "random_forest",
            "model": RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        },
        {
            "model_name": "xgboost",
            "model": XGBRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=42
            )
        },
        # {
        #     "model_name": "arima",
        #     "model": None,
        #     "order": (1, 0, 1),
        #     "seasonal_order": (1, 1, 1, 24) if scenario == "electricity" else None
        # }
    ]

    configs = []
    config_id = 0
    
    for data_opt, preprocessing_opt, feature_opt, model_opt in product(
        data_opts,
        preprocessing_opts,
        feature_opts,
        model_opts
    ):
        config = {
            "id": config_id,
            "scenario": scenario,
        }

        config.update(data_opt)
        config.update(preprocessing_opt)
        config.update(feature_opt)
        config.update(model_opt)

        configs.append(config)
        config_id += 1

    return configs