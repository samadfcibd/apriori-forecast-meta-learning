from forecast_meta.etl import load_data

from forecast_meta.recommender import (
    recommend_pipelines,
    explain_recommendation,
    compare_social_data_usefulness,
    compare_metadata_usefulness,
)


def print_config(config):
    if config is None:
        print("  No configuration available.")
        return

    print(f"  Config ID: {config['config_id']}")
    print(f"  Model: {config['model_name']}")
    print(f"  Social: {config['include_social']}")
    print(f"  Metadata: {config['include_meta']}")
    print(f"  Missing strategy: {config['missing_strategy']}")
    print(f"  Lags: {config['lags']}")
    print(f"  Rolling windows: {config['rolling_windows']}")
    print(
        "  Predicted delta RMSE %: "
        f"{config['predicted_delta_rmse_pct']:.4f}"
    )


def main():
    df = load_data("pokemon")

    print("=" * 80)
    print("TOP POKÉMON PIPELINE RECOMMENDATIONS")
    print("=" * 80)

    recommendations = recommend_pipelines(
        df=df,
        scenario="pokemon",
        top_k=10,
        allowed_models=[
            "ridge",
            "random_forest",
            "xgboost",
        ],
        target_col="target",
        datetime_col="Start date",
    )

    columns_to_show = [
        "config_id",
        "model_name",
        "include_social",
        "include_meta",
        "missing_strategy",
        "scale",
        "outlier",
        "log",
        "lags",
        "rolling_windows",
        "predicted_delta_rmse_pct",
    ]

    print(
        recommendations[
            columns_to_show
        ].to_string(index=False)
    )

    print("\n" + "=" * 80)
    print("RECOMMENDATION EXPLANATIONS")
    print("=" * 80)

    for rank, (_, row) in enumerate(
        recommendations.iterrows(),
        start=1
    ):
        print(f"\nRank {rank}")
        print(explain_recommendation(row))

    print("\n" + "=" * 80)
    print("SOCIAL-DATA USEFULNESS")
    print("=" * 80)

    social_result = compare_social_data_usefulness(
        df=df,
        scenario="pokemon",
        allowed_models=[
            "ridge",
            "random_forest",
            "xgboost",
        ],
        target_col="target",
        datetime_col="Start date",
    )

    print("\nBest without social:")
    print_config(
        social_result["best_without_social"]
    )

    print("\nBest with social:")
    print_config(
        social_result["best_with_social"]
    )

    print(
        "\nPredicted social gain: "
        f"{social_result['social_gain']}"
    )

    print(
        "Is social data predicted useful? "
        f"{social_result['is_social_useful']}"
    )

    print("\n" + "=" * 80)
    print("METADATA USEFULNESS")
    print("=" * 80)

    metadata_result = compare_metadata_usefulness(
        df=df,
        scenario="pokemon",
        allowed_models=[
            "ridge",
            "random_forest",
            "xgboost",
        ],
        target_col="target",
        datetime_col="Start date",
    )

    print("\nBest without metadata:")
    print_config(
        metadata_result["best_without_metadata"]
    )

    print("\nBest with metadata:")
    print_config(
        metadata_result["best_with_metadata"]
    )

    print(
        "\nPredicted metadata gain: "
        f"{metadata_result['metadata_gain']}"
    )

    print(
        "Is metadata predicted useful? "
        f"{metadata_result['is_metadata_useful']}"
    )


if __name__ == "__main__":
    main()