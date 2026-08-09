# tests/test_meta_features.py

from forecast_meta.etl import load_data
from forecast_meta.pipeline_gen import config_generator
from forecast_meta.meta_features import build_meta_feature_row
from forecast_meta.forecaster import prepare_pipeline_data


def test_scenario_meta_features(scenario):
    print("=" * 80)
    print(f"Testing meta-features: {scenario}")
    print("=" * 80)

    df = load_data(scenario)

    config = config_generator(scenario)[0]

    prepared = prepare_pipeline_data(
        config=config,
        data_df=df,
    )

    features = build_meta_feature_row(
        df=prepared["train_df"],
        config=config,
        external_columns=prepared[
            "real_external_cols_for_train"
        ],
        raw_df=prepared["raw_train_df"],
    )

    print(features)
    print(f"Number of features: {len(features)}")

    # General meta-feature checks
    assert len(features) > 0

    assert "meta_n_obs" in features

    # New meta-features
    assert "meta_n_series" in features
    assert "meta_mean_series_length" in features

    # Config features
    assert "cfg_model_ridge" in features
    assert "cfg_model_rf" in features
    assert "cfg_model_xgb" in features

    # Basic sanity checks
    assert features["meta_n_series"] > 0
    assert features["meta_mean_series_length"] > 0

    print(
        f"meta_n_series = "
        f"{features['meta_n_series']}"
    )

    print(
        f"meta_mean_series_length = "
        f"{features['meta_mean_series_length']}"
    )

    print(f"{scenario}: PASSED")


if __name__ == "__main__":

    test_scenario_meta_features(
        "electricity"
    )

    test_scenario_meta_features(
        "pokemon"
    )

    print("\n" + "=" * 80)
    print("ALL META-FEATURE TESTS PASSED")
    print("=" * 80)