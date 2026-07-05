from pathlib import Path

import pandas as pd
import argparse

from forecast_meta.etl import load_data
from forecast_meta.recommender import (
    recommend_pipelines,
    explain_recommendation,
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
    print(f"  Weather: {config.get('include_weather', 0)}")
    print(f"  Holiday: {config.get('include_holiday', 0)}")
    print(f"  Social: {config.get('include_social', 0)}")
    print(f"  Metadata: {config.get('include_meta', 0)}")
    print(f"  Missing strategy: {config['missing_strategy']}")
    print(f"  Scale: {config.get('scale', 0)}")
    print(f"  Outlier: {config.get('outlier', 0)}")
    print(f"  Lags: {config['lags']}")
    print(f"  Rolling windows: {config['rolling_windows']}")
    print(
        "  Predicted delta RMSE %: "
        f"{config['predicted_delta_rmse_pct']:.4f}"
    )


def save_recommendations(
    scenario: str,
    recommendations: pd.DataFrame
):
    full_path = (
        OUTPUT_DIR
        / f"{scenario}_all_recommendations.csv"
    )

    top_path = (
        OUTPUT_DIR
        / f"{scenario}_top_{TOP_K}_recommendations.csv"
    )

    recommendations.to_csv(
        full_path,
        index=False
    )

    recommendations.head(TOP_K).to_csv(
        top_path,
        index=False
    )

    print(f"\nSaved all recommendations to: {full_path}")
    print(f"Saved top-{TOP_K} recommendations to: {top_path}")


def show_top_recommendations(
    scenario: str,
    recommendations: pd.DataFrame
):
    print("\n" + "=" * 100)
    print(f"TOP {TOP_K} RECOMMENDATIONS FOR: {scenario.upper()}")
    print("=" * 100)

    columns_to_show = [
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
        col for col in columns_to_show
        if col in recommendations.columns
    ]

    print(
        recommendations
        .head(TOP_K)[columns_to_show]
        .to_string(index=False)
    )

    print("\n" + "-" * 100)
    print("RECOMMENDATION EXPLANATIONS")
    print("-" * 100)

    for rank, (_, row) in enumerate(
        recommendations.head(TOP_K).iterrows(),
        start=1
    ):
        print(f"\nRank {rank}")
        print(explain_recommendation(row))


def get_best_config(
    recommendations: pd.DataFrame,
    condition
):
    subset = recommendations[condition]

    if subset.empty:
        return None

    return subset.iloc[0].to_dict()


def show_electricity_usefulness(
    recommendations: pd.DataFrame
):
    print("\n" + "=" * 100)
    print("ELECTRICITY: WEATHER DATA USEFULNESS")
    print("=" * 100)

    best_without_external = get_best_config(
        recommendations,
        (
            (recommendations["include_weather"] == 0)
            & (recommendations["include_holiday"] == 0)
            & (recommendations["include_social"] == 0)
            & (recommendations["include_meta"] == 0)
        )
    )

    best_with_weather = get_best_config(
        recommendations,
        recommendations["include_weather"] == 1
    )

    print("\nBest without external data:")
    print_config(best_without_external)

    print("\nBest with weather:")
    print_config(best_with_weather)

    if (
        best_without_external is not None
        and best_with_weather is not None
    ):
        weather_gain = (
            best_with_weather["predicted_delta_rmse_pct"]
            - best_without_external["predicted_delta_rmse_pct"]
        )

        is_weather_useful = weather_gain > 0
    else:
        weather_gain = None
        is_weather_useful = False

    print(
        "\nPredicted weather gain: "
        f"{weather_gain}"
    )

    print(
        "Is weather predicted useful? "
        f"{is_weather_useful}"
    )


def show_pokemon_social_usefulness(
    recommendations: pd.DataFrame
):
    print("\n" + "=" * 100)
    print("POKÉMON: SOCIAL DATA USEFULNESS")
    print("=" * 100)

    best_without_social = get_best_config(
        recommendations,
        recommendations["include_social"] == 0
    )

    best_with_social = get_best_config(
        recommendations,
        recommendations["include_social"] == 1
    )

    print("\nBest without social:")
    print_config(best_without_social)

    print("\nBest with social:")
    print_config(best_with_social)

    if (
        best_without_social is not None
        and best_with_social is not None
    ):
        social_gain = (
            best_with_social["predicted_delta_rmse_pct"]
            - best_without_social["predicted_delta_rmse_pct"]
        )

        is_social_useful = social_gain > 0
    else:
        social_gain = None
        is_social_useful = False

    print(
        "\nPredicted social gain: "
        f"{social_gain}"
    )

    print(
        "Is social data predicted useful? "
        f"{is_social_useful}"
    )


def show_pokemon_metadata_usefulness(
    recommendations: pd.DataFrame
):
    print("\n" + "=" * 100)
    print("POKÉMON: METADATA USEFULNESS")
    print("=" * 100)

    best_without_metadata = get_best_config(
        recommendations,
        recommendations["include_meta"] == 0
    )

    best_with_metadata = get_best_config(
        recommendations,
        recommendations["include_meta"] == 1
    )

    print("\nBest without metadata:")
    print_config(best_without_metadata)

    print("\nBest with metadata:")
    print_config(best_with_metadata)

    if (
        best_without_metadata is not None
        and best_with_metadata is not None
    ):
        metadata_gain = (
            best_with_metadata["predicted_delta_rmse_pct"]
            - best_without_metadata["predicted_delta_rmse_pct"]
        )

        is_metadata_useful = metadata_gain > 0
    else:
        metadata_gain = None
        is_metadata_useful = False

    print(
        "\nPredicted metadata gain: "
        f"{metadata_gain}"
    )

    print(
        "Is metadata predicted useful? "
        f"{is_metadata_useful}"
    )


def generate_recommendations_for_scenario(
    scenario: str
):
    print("\n" + "=" * 100)
    print(f"GENERATING RECOMMENDATIONS FOR: {scenario.upper()}")
    print("=" * 100)

    df = load_data(scenario)

    recommendations = recommend_pipelines(
        df=df,
        scenario=scenario,
        top_k=10000,   # return all configs, not only top 10
        allowed_models=ALLOWED_MODELS,
        max_configs=None,
        target_col=TARGET_COL,
        datetime_col=DATETIME_COL,
    )

    save_recommendations(
        scenario=scenario,
        recommendations=recommendations
    )

    show_top_recommendations(
        scenario=scenario,
        recommendations=recommendations
    )

    return recommendations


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
        electricity_recommendations = (
            generate_recommendations_for_scenario(
                SCENARIO_ELECTRICITY
            )
        )

        show_electricity_usefulness(
            electricity_recommendations
        )

    if args.scenario in [SCENARIO_POKEMON, "both"]:
        pokemon_recommendations = (
            generate_recommendations_for_scenario(
                SCENARIO_POKEMON
            )
        )

        show_pokemon_social_usefulness(
            pokemon_recommendations
        )

        show_pokemon_metadata_usefulness(
            pokemon_recommendations
        )

    print("\n" + "=" * 100)
    print("FAST FINAL RECOMMENDATION GENERATION COMPLETE")
    print("=" * 100)

if __name__ == "__main__":
    main()