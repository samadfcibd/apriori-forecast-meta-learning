# forecast_meta/pipeline_gen.py

from itertools import product

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from forecast_meta.config import (
    SCENARIO_POKEMON,
    SCENARIO_ELECTRICITY,
    POKEMON_DATA_OPTIONS,
    POKEMON_PREPROCESSING_OPTIONS,
    POKEMON_FEATURE_OPTIONS,
    ELECTRICITY_DATA_OPTIONS,
    ELECTRICITY_PREPROCESSING_OPTIONS,
    ELECTRICITY_FEATURE_OPTIONS,
    RIDGE_PARAMS,
    RANDOM_FOREST_PARAMS,
    XGBOOST_PARAMS,
)

def config_generator(scenario: str):
    """
    Generate forecasting pipeline configurations.

    Each config contains:
        - data-source choices
        - preprocessing choices
        - feature engineering choices
        - model choice
    """
    if scenario == SCENARIO_POKEMON:
        data_opts = POKEMON_DATA_OPTIONS
        preprocessing_opts = POKEMON_PREPROCESSING_OPTIONS
        feature_opts = POKEMON_FEATURE_OPTIONS

    elif scenario == SCENARIO_ELECTRICITY:
        data_opts = ELECTRICITY_DATA_OPTIONS
        preprocessing_opts = ELECTRICITY_PREPROCESSING_OPTIONS
        feature_opts = ELECTRICITY_FEATURE_OPTIONS
        
    else:
        raise ValueError(f"Unknown scenario: {scenario}")


    model_opts = [
        {
            "model_name": "ridge",
            "model": Ridge(**RIDGE_PARAMS),
        },
        {
            "model_name": "random_forest",
            "model": RandomForestRegressor(**RANDOM_FOREST_PARAMS),
        },
        {
            "model_name": "xgboost",
            "model": XGBRegressor(**XGBOOST_PARAMS),
        }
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