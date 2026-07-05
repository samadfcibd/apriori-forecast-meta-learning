from pathlib import Path

import argparse

from forecast_meta.etl import load_data

from forecast_meta.recommender import (
    recommend_pipelines,
    explain_recommendation,
    compare_external_data_usefulness,
    compare_social_data_usefulness,
    compare_metadata_usefulness,
)


from forecast_meta.config import (
    FINAL_RECOMMENDATION_DIR, TARGET_COL, DATETIME_COL, MODEL_NAMES, SCENARIO_ELECTRICITY,
    SCENARIO_POKEMON,
)

ALLOWED_MODELS = MODEL_NAMES

TOP_K = 10

OUTPUT_DIR = FINAL_RECOMMENDATION_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def print_config(config):
    if config is None:
        print("  No configuration available.")
        return

    print(f"  Config ID: {config['config_id']}")
    print(f"  Model: {config['model_name']}")

    if "include_weather" in config:
        print(f"  Weather: {config['include_weather']}")

    if "include_holiday" in config:
        print(f"  Holiday: {config['include_holiday']}")

    if "include_social" in config:
        print(f"  Social: {config['include_social']}")

    if "include_meta" in config:
        print(f"  Metadata: {config['include_meta']}")

    print(f"  Missing strategy: {config['missing_strategy']}")
    print(f"  Lags: {config['lags']}")
    print(f"  Rolling windows: {config['rolling_windows']}")
    print(
        "  Predicted delta RMSE %: "
        f"{config['predicted_delta_rmse_pct']:.4f}"
    )


def show_recommendations(
    scenario,
    target_col=TARGET_COL,
    datetime_col=DATETIME_COL,
):
    print("\n" + "=" * 100)
    print(f"FINAL RECOMMENDATIONS FOR SCENARIO: {scenario.upper()}")
    print("=" * 100)

    df = load_data(scenario)

    recommendations = recommend_pipelines(
        df=df,
        scenario=scenario,
        top_k=TOP_K,
        allowed_models=ALLOWED_MODELS,
        max_configs=None,
        target_col=target_col,
        datetime_col=datetime_col,
    )

    output_path = OUTPUT_DIR / f"{scenario}_top_{TOP_K}_recommendations.csv"
    recommendations.to_csv(output_path, index=False)

    common_columns = [
        "config_id",
        "model_name",
        "include_weather",
        "include_holiday",
        "include_social",
        "include_meta",
        "missing_strategy",
        "scale",
        "outlier",
        "log",
        "diff24",
        "lags",
        "rolling_windows",
        "predicted_delta_rmse_pct",
    ]

    columns_to_show = [
        col for col in common_columns
        if col in recommendations.columns
    ]

    print("\nTop recommended forecasting pipelines:")
    print(
        recommendations[
            columns_to_show
        ].to_string(index=False)
    )

    print(f"\nSaved recommendations to: {output_path}")

    print("\n" + "-" * 100)
    print("RECOMMENDATION EXPLANATIONS")
    print("-" * 100)

    for rank, (_, row) in enumerate(
        recommendations.iterrows(),
        start=1
    ):
        print(f"\nRank {rank}")
        print(explain_recommendation(row))

    return df, recommendations


def show_electricity_usefulness(df):
    print("\n" + "=" * 100)
    print("ELECTRICITY: WEATHER DATA USEFULNESS")
    print("=" * 100)

    result = compare_external_data_usefulness(
        df=df,
        scenario=SCENARIO_ELECTRICITY,
        allowed_models=ALLOWED_MODELS,
        target_col=TARGET_COL,
        datetime_col=DATETIME_COL,
    )

    print("\nBest without external data:")
    print_config(result["best_without_external"])

    print("\nBest with weather:")
    print_config(result["best_with_weather"])

    print(
        "\nPredicted weather gain: "
        f"{result['weather_gain']}"
    )

    print(
        "Is weather predicted useful? "
        f"{result['is_weather_useful']}"
    )


def show_pokemon_usefulness(df):
    print("\n" + "=" * 100)
    print("POKÉMON: SOCIAL DATA USEFULNESS")
    print("=" * 100)

    social_result = compare_social_data_usefulness(
        df=df,
        scenario=SCENARIO_POKEMON,
        allowed_models=ALLOWED_MODELS,
        target_col=TARGET_COL,
        datetime_col=DATETIME_COL,
    )

    print("\nBest without social:")
    print_config(social_result["best_without_social"])

    print("\nBest with social:")
    print_config(social_result["best_with_social"])

    print(
        "\nPredicted social gain: "
        f"{social_result['social_gain']}"
    )

    print(
        "Is social data predicted useful? "
        f"{social_result['is_social_useful']}"
    )

    print("\n" + "=" * 100)
    print("POKÉMON: METADATA USEFULNESS")
    print("=" * 100)

    metadata_result = compare_metadata_usefulness(
        df=df,
        scenario=SCENARIO_POKEMON,
        allowed_models=ALLOWED_MODELS,
        target_col=TARGET_COL,
        datetime_col=DATETIME_COL,
    )

    print("\nBest without metadata:")
    print_config(metadata_result["best_without_metadata"])

    print("\nBest with metadata:")
    print_config(metadata_result["best_with_metadata"])

    print(
        "\nPredicted metadata gain: "
        f"{metadata_result['metadata_gain']}"
    )

    print(
        "Is metadata predicted useful? "
        f"{metadata_result['is_metadata_useful']}"
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=[
            SCENARIO_ELECTRICITY,
            SCENARIO_POKEMON,
            "both",
        ],
        default="both",
        help=(
            "Choose which scenario to generate recommendations for. "
            "Options: electricity, pokemon, both. Default: both."
        ),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.scenario in [SCENARIO_ELECTRICITY, "both"]:
        electricity_df, _ = show_recommendations(
            scenario=SCENARIO_ELECTRICITY,
            target_col=TARGET_COL,
            datetime_col=DATETIME_COL,
        )

        show_electricity_usefulness(electricity_df)

    if args.scenario in [SCENARIO_POKEMON, "both"]:
        pokemon_df, _ = show_recommendations(
            scenario=SCENARIO_POKEMON,
            target_col=TARGET_COL,
            datetime_col=DATETIME_COL,
        )

        show_pokemon_usefulness(pokemon_df)

    print("\n" + "=" * 100)
    print("FINAL RECOMMENDATION GENERATION COMPLETE")
    print("=" * 100)

if __name__ == "__main__":
    main()