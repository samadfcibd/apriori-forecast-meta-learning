import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr

from forecast_meta.etl import load_data
from forecast_meta.recommender import recommend_pipelines
from forecast_meta.storage import engine

EXPERIMENT_ID = "pokemon_final_2026_06_28"

def main():
    df = load_data("pokemon")

    predicted = recommend_pipelines(
        df=df,
        scenario="pokemon",
        top_k=10000,
        allowed_models=[
            "ridge",
            "random_forest",
            "xgboost",
        ],
        target_col="target",
        datetime_col="Start date",
    )

    actual = pd.read_sql(
        f"""
        SELECT
            config_id,
            delta_rmse_pct AS actual_delta_rmse_pct
        FROM performance
        WHERE scenario = 'pokemon'
        AND experiment_id = '{EXPERIMENT_ID}'
        """,
        engine
    )

    actual = (
        actual
        .sort_values("config_id")
        .drop_duplicates(
            subset=["config_id"],
            keep="last"
        )
    )

    comparison = predicted.merge(
        actual,
        on="config_id",
        how="inner"
    )

    if comparison.empty:
        raise ValueError(
            "No matching predicted and actual configurations."
        )

    y_pred = comparison[
        "predicted_delta_rmse_pct"
    ].values

    y_actual = comparison[
        "actual_delta_rmse_pct"
    ].values

    rmse = np.sqrt(
        np.mean((y_actual - y_pred) ** 2)
    )

    mae = np.mean(
        np.abs(y_actual - y_pred)
    )

    pearson = pearsonr(
        y_actual,
        y_pred
    )[0]

    spearman = spearmanr(
        y_actual,
        y_pred
    )[0]

    actual_best_config = int(
        comparison.loc[
            comparison[
                "actual_delta_rmse_pct"
            ].idxmax(),
            "config_id"
        ]
    )

    predicted_best_config = int(
        comparison.loc[
            comparison[
                "predicted_delta_rmse_pct"
            ].idxmax(),
            "config_id"
        ]
    )

    actual_top_10 = set(
        comparison.nlargest(
            10,
            "actual_delta_rmse_pct"
        )["config_id"]
    )

    predicted_top_10 = set(
        comparison.nlargest(
            10,
            "predicted_delta_rmse_pct"
        )["config_id"]
    )

    top_10_overlap = len(
        actual_top_10
        & predicted_top_10
    )

    best_actual_value = comparison[
        "actual_delta_rmse_pct"
    ].max()

    predicted_choice_actual_value = (
        comparison.loc[
            comparison["config_id"]
            == predicted_best_config,
            "actual_delta_rmse_pct"
        ].iloc[0]
    )

    recommendation_regret = (
        best_actual_value
        - predicted_choice_actual_value
    )

    print("=" * 80)
    print("POKÉMON RECOMMENDATION EVALUATION")
    print("=" * 80)

    print(
        f"Compared configurations: {len(comparison)}"
    )

    print(f"Prediction RMSE: {rmse:.4f}")
    print(f"Prediction MAE: {mae:.4f}")
    print(f"Pearson correlation: {pearson:.4f}")
    print(f"Spearman correlation: {spearman:.4f}")

    print(
        f"Actual best config: "
        f"{actual_best_config}"
    )

    print(
        f"Predicted best config: "
        f"{predicted_best_config}"
    )

    print(
        f"Top-10 overlap: "
        f"{top_10_overlap}/10"
    )

    print(
        f"Recommendation regret: "
        f"{recommendation_regret:.4f} "
        "percentage points"
    )

    print("\nTop predicted configurations:")

    print(
        comparison.nlargest(
            10,
            "predicted_delta_rmse_pct"
        )[
            [
                "config_id",
                "model_name",
                "include_social",
                "include_meta",
                "predicted_delta_rmse_pct",
                "actual_delta_rmse_pct",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()