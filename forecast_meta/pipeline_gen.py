# forecast_meta/pipeline_gen.py

from itertools import product
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

def config_generator(scenario):
    """
    Yields configurations (dicts) for the given scenario ('pokemon' or 'electricity').
    Each config includes data options, preprocessing flags, and model specs.
    """
    if scenario == 'pokemon':
        data_opts = [
            {'include_social': False, 'include_meta': False},
            {'include_social': True,  'include_meta': False},
            {'include_social': True,  'include_meta': True}
        ]
        pre_opts = [
            {'log': False, 'outlier': False, 'scale': False, 'lags': []},
            {'log': True,  'outlier': False, 'scale': False, 'lags': [1]},
            {'log': False, 'outlier': True,  'scale': False, 'lags': [7]},
            {'log': True,  'outlier': True,  'scale': False, 'lags': [1,7]},
        ]
        models = [
            {'name': 'arima', 'order': (1,1,1), 'seasonal_order': None},
            {'name': 'xgb',   'model': XGBRegressor(n_estimators=50, random_state=0)}
        ]
    elif scenario == 'electricity':
        data_opts = [
            {'include_weather': False, 'include_holiday': False},
            {'include_weather': True,  'include_holiday': False},
            {'include_weather': True,  'include_holiday': True}
        ]
        pre_opts = [
            {'diff24': False, 'outlier': False, 'scale': False, 'lags': []},
            {'diff24': True,  'outlier': False, 'scale': False, 'lags': [24]},
            {'diff24': False, 'outlier': True,  'scale': False, 'lags': [1]},
            {'diff24': True,  'outlier': True,  'scale': False, 'lags': [1,24]},
        ]
        models = [
            {'name': 'arima', 'order': (1,0,1), 'seasonal_order': (1,1,1,24)},
            {'name': 'xgb',   'model': XGBRegressor(n_estimators=50, random_state=0)}
        ]
    else:
        raise ValueError("Unknown scenario")

    configs = []
    i = 0
    for data_opt, pre_opt, model_opt in product(data_opts, pre_opts, models):
        config = {'id': i, 'scenario': scenario}
        config.update(data_opt)
        config.update(pre_opt)
        # Model specs
        if model_opt['name'] == 'arima':
            config['model_name'] = 'arima'
            config['order'] = model_opt['order']
            config['seasonal_order'] = model_opt.get('seasonal_order')
            config['model'] = None  # placeholder
        else:
            config['model_name'] = 'xgb'
            config['model'] = model_opt['model']
        configs.append(config)
        i += 1
    return configs

# Example:
# configs_pkmn = config_generator('pokemon')
# configs_elec = config_generator('electricity')
