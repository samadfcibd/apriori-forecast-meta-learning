# tests/validate_recommendation.py

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)

from forecast_meta.config import (
    FINAL_EXPERIMENT_ID,
    FINAL_RECOMMENDATION_DIR,
    META_SPLIT_FILE,
    META_HOLDOUT_PREDICTIONS_FILE,
    MODEL_NAMES,
    SCENARIO_ELECTRICITY,
    SCENARIO_POKEMON,
)

from forecast_meta.etl import load_data
from forecast_meta.forecaster import evaluate_pipeline
from forecast_meta.pipeline_gen import config_generator
from forecast_meta.recommender import recommend_pipelines


# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------

ALLOWED_MODELS = MODEL_NAMES

SUPPORTED_SCENARIOS = [
    SCENARIO_ELECTRICITY,
    SCENARIO_POKEMON,
]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def calculate_rmse(y_true, y_pred) -> float:
    return float(
        mean_squared_error(
            y_true,
            y_pred,
        ) ** 0.5
    )


def safe_pearson(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) <= 1:
        return np.nan

    if (
        np.std(y_true) == 0
        or np.std(y_pred) == 0
    ):
        return np.nan

    return float(
        np.corrcoef(
            y_true,
            y_pred,
        )[0, 1]
    )


def safe_spearman(y_true, y_pred) -> float:
    if len(y_true) <= 1:
        return np.nan

    result = spearmanr(
        y_true,
        y_pred,
    )

    statistic = getattr(
        result,
        "statistic",
        result[0],
    )

    return float(statistic)


def filter_final_experiment(
    df: pd.DataFrame,
    file_description: str,
) -> pd.DataFrame:
    """
    Keep only rows belonging to FINAL_EXPERIMENT_ID.
    """

    df = df.copy()

    if "experiment_id" not in df.columns:
        raise ValueError(
            f"{file_description} does not contain "
            "'experiment_id'."
        )

    mask = (
        df["experiment_id"].astype(str)
        == str(FINAL_EXPERIMENT_ID)
    )

    if not mask.any():
        available_ids = sorted(
            df["experiment_id"]
            .astype(str)
            .unique()
            .tolist()
        )

        raise ValueError(
            f"No rows for FINAL_EXPERIMENT_ID="
            f"'{FINAL_EXPERIMENT_ID}' were found in "
            f"{file_description}.\n"
            f"Available experiment IDs: {available_ids}"
        )

    return df.loc[mask].copy()


# ---------------------------------------------------------------------
# Load held-out split
# ---------------------------------------------------------------------

def load_heldout_ids(
    scenario: str,
) -> pd.DataFrame:

    split_path = Path(
        META_SPLIT_FILE
    )

    if not split_path.exists():
        raise FileNotFoundError(
            f"Meta-model split file not found: "
            f"{split_path}\n"
            "Train the official meta-model first."
        )

    split_df = pd.read_csv(
        split_path
    )

    required_columns = {
        "experiment_id",
        "scenario",
        "config_id",
        "meta_split",
    }

    missing_columns = (
        required_columns
        - set(split_df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Meta-model split file is missing: "
            f"{sorted(missing_columns)}"
        )

    split_df = filter_final_experiment(
        split_df,
        "meta-model split file",
    )

    split_df["scenario"] = (
        split_df["scenario"]
        .astype(str)
        .str.lower()
    )

    split_df["meta_split"] = (
        split_df["meta_split"]
        .astype(str)
        .str.lower()
    )

    split_df["config_id"] = (
        pd.to_numeric(
            split_df["config_id"],
            errors="raise",
        )
        .astype(int)
    )

    scenario_df = split_df[
        split_df["scenario"] == scenario
    ].copy()

    if scenario_df.empty:
        raise ValueError(
            f"No split rows found for "
            f"scenario '{scenario}'."
        )

    # One configuration must never occur in both
    # training and test sets.
    conflicts = (
        scenario_df
        .groupby("config_id")[
            "meta_split"
        ]
        .nunique()
    )

    conflicting_ids = (
        conflicts[
            conflicts > 1
        ]
        .index
        .tolist()
    )

    if conflicting_ids:
        raise ValueError(
            "Configurations found in both "
            "meta-training and meta-test sets: "
            f"{conflicting_ids}"
        )

    heldout_df = (
        scenario_df[
            scenario_df["meta_split"]
            == "test"
        ][
            [
                "scenario",
                "config_id",
            ]
        ]
        .drop_duplicates()
        .sort_values("config_id")
        .reset_index(drop=True)
    )

    if heldout_df.empty:
        raise ValueError(
            f"No held-out configurations found "
            f"for '{scenario}'."
        )

    return heldout_df


# ---------------------------------------------------------------------
# Load saved holdout predictions
# ---------------------------------------------------------------------

def load_holdout_predictions(
    scenario: str,
) -> pd.DataFrame:

    path = Path(
        META_HOLDOUT_PREDICTIONS_FILE
    )

    if not path.exists():
        raise FileNotFoundError(
            "Meta-model holdout prediction file "
            f"not found: {path}"
        )

    df = pd.read_csv(
        path
    )

    required_columns = {
        "experiment_id",
        "scenario",
        "config_id",
        "actual_delta_rmse_pct",
        "predicted_delta_rmse_pct",
    }

    missing_columns = (
        required_columns
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Holdout prediction file is missing: "
            f"{sorted(missing_columns)}"
        )

    df = filter_final_experiment(
        df,
        "meta-model holdout prediction file",
    )

    df["scenario"] = (
        df["scenario"]
        .astype(str)
        .str.lower()
    )

    df["config_id"] = (
        pd.to_numeric(
            df["config_id"],
            errors="raise",
        )
        .astype(int)
    )

    df = df[
        df["scenario"] == scenario
    ].copy()

    if df.empty:
        raise ValueError(
            f"No saved holdout predictions "
            f"for '{scenario}'."
        )

    duplicate_count = int(
        df.duplicated(
            subset=["config_id"]
        ).sum()
    )

    if duplicate_count > 0:
        raise ValueError(
            f"{scenario} contains duplicate "
            "config IDs in holdout predictions."
        )

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------
# Holdout prediction metrics
# ---------------------------------------------------------------------

def evaluate_holdout_predictions(
    holdout_df: pd.DataFrame,
    top_k: int,
) -> dict:

    y_actual = (
        holdout_df[
            "actual_delta_rmse_pct"
        ]
        .to_numpy(dtype=float)
    )

    y_pred = (
        holdout_df[
            "predicted_delta_rmse_pct"
        ]
        .to_numpy(dtype=float)
    )

    rmse = calculate_rmse(
        y_actual,
        y_pred,
    )

    mae = float(
        mean_absolute_error(
            y_actual,
            y_pred,
        )
    )

    pearson = safe_pearson(
        y_actual,
        y_pred,
    )

    spearman = safe_spearman(
        y_actual,
        y_pred,
    )

    effective_k = min(
        top_k,
        len(holdout_df),
    )

    predicted_sorted = (
        holdout_df
        .sort_values(
            "predicted_delta_rmse_pct",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    actual_sorted = (
        holdout_df
        .sort_values(
            "actual_delta_rmse_pct",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    predicted_top_ids = set(
        predicted_sorted
        .head(effective_k)[
            "config_id"
        ]
        .tolist()
    )

    actual_top_ids = set(
        actual_sorted
        .head(effective_k)[
            "config_id"
        ]
        .tolist()
    )

    overlap_count = len(
        predicted_top_ids
        & actual_top_ids
    )

    overlap_ratio = (
        overlap_count / effective_k
        if effective_k > 0
        else np.nan
    )

    predicted_best_config = int(
        predicted_sorted.iloc[0][
            "config_id"
        ]
    )

    predicted_best_actual_rank = int(
        actual_sorted.index[
            actual_sorted["config_id"]
            == predicted_best_config
        ][0]
    ) + 1

    actual_best_value = float(
        actual_sorted.iloc[0][
            "actual_delta_rmse_pct"
        ]
    )

    actual_value_of_predicted_best = float(
        predicted_sorted.iloc[0][
            "actual_delta_rmse_pct"
        ]
    )

    regret = (
        actual_best_value
        - actual_value_of_predicted_best
    )

    sign_accuracy = float(
        np.mean(
            (y_actual > 0)
            == (y_pred > 0)
        )
    )

    return {
        "n_test": len(holdout_df),
        "rmse": rmse,
        "mae": mae,
        "pearson": pearson,
        "spearman": spearman,
        "top_k": effective_k,
        "top_k_overlap_count":
            overlap_count,
        "top_k_overlap_ratio":
            overlap_ratio,
        "predicted_best_config":
            predicted_best_config,
        "predicted_best_actual_rank":
            predicted_best_actual_rank,
        "recommendation_regret":
            regret,
        "sign_accuracy":
            sign_accuracy,
    }


# ---------------------------------------------------------------------
# Scenario validation
# ---------------------------------------------------------------------

def validate_scenario(
    scenario: str,
    top_k: int,
):

    print("\n" + "=" * 100)
    print(
        f"HELD-OUT RECOMMENDATION VALIDATION: "
        f"{scenario.upper()}"
    )
    print("=" * 100)

    print(
        f"Final experiment ID: "
        f"{FINAL_EXPERIMENT_ID}"
    )

    # -----------------------------------------------------------------
    # 1. Load official test IDs
    # -----------------------------------------------------------------

    heldout_ids_df = (
        load_heldout_ids(
            scenario
        )
    )

    heldout_ids = set(
        heldout_ids_df[
            "config_id"
        ].tolist()
    )

    print(
        f"Held-out configurations: "
        f"{len(heldout_ids)}"
    )

    # -----------------------------------------------------------------
    # 2. Load saved holdout predictions
    # -----------------------------------------------------------------

    holdout_df = (
        load_holdout_predictions(
            scenario
        )
    )

    prediction_ids = set(
        holdout_df[
            "config_id"
        ].tolist()
    )

    if prediction_ids != heldout_ids:
        missing_predictions = sorted(
            heldout_ids
            - prediction_ids
        )

        extra_predictions = sorted(
            prediction_ids
            - heldout_ids
        )

        raise ValueError(
            "Saved holdout predictions do not match "
            "the official test split.\n"
            f"Missing: {missing_predictions}\n"
            f"Extra: {extra_predictions}"
        )

    # -----------------------------------------------------------------
    # 3. Saved meta-test quality
    # -----------------------------------------------------------------

    metrics = (
        evaluate_holdout_predictions(
            holdout_df=holdout_df,
            top_k=top_k,
        )
    )

    print("\nSaved meta-test quality")
    print("-" * 100)

    print(
        f"Holdout RMSE: "
        f"{metrics['rmse']:.4f}"
    )

    print(
        f"Holdout MAE: "
        f"{metrics['mae']:.4f}"
    )

    print(
        f"Pearson: "
        f"{metrics['pearson']:.4f}"
    )

    print(
        f"Spearman: "
        f"{metrics['spearman']:.4f}"
    )

    print(
        f"Top-{metrics['top_k']} overlap: "
        f"{metrics['top_k_overlap_count']}/"
        f"{metrics['top_k']} "
        f"({metrics['top_k_overlap_ratio']:.2%})"
    )

    print(
        "Actual rank of predicted best: "
        f"{metrics['predicted_best_actual_rank']}"
    )

    print(
        "Recommendation regret: "
        f"{metrics['recommendation_regret']:.4f}"
    )

    print(
        "Improvement/degradation sign accuracy: "
        f"{metrics['sign_accuracy']:.2%}"
    )

    # -----------------------------------------------------------------
    # 4. Generate complete recommendation grid
    # -----------------------------------------------------------------

    scenario_df = load_data(
        scenario
    )

    all_recommendations = (
        recommend_pipelines(
            df=scenario_df,
            scenario=scenario,
            top_k=10000,
            allowed_models=ALLOWED_MODELS,
            max_configs=None,
        )
    )

    all_recommendations[
        "scenario"
    ] = (
        all_recommendations[
            "scenario"
        ]
        .astype(str)
        .str.lower()
    )

    all_recommendations[
        "config_id"
    ] = (
        pd.to_numeric(
            all_recommendations[
                "config_id"
            ],
            errors="raise",
        )
        .astype(int)
    )

    recommendation_ids = set(
        all_recommendations[
            "config_id"
        ]
    )

    missing_heldout_recommendations = (
        heldout_ids
        - recommendation_ids
    )

    if missing_heldout_recommendations:
        raise ValueError(
            "Some held-out configurations could "
            "not be scored by the recommender: "
            f"{sorted(missing_heldout_recommendations)}"
        )

    # -----------------------------------------------------------------
    # 5. Restrict to official held-out configurations
    # -----------------------------------------------------------------

    heldout_recommendations = (
        all_recommendations
        .merge(
            heldout_ids_df,
            on=[
                "scenario",
                "config_id",
            ],
            how="inner",
        )
        .sort_values(
            "predicted_delta_rmse_pct",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    selected = (
        heldout_recommendations
        .head(top_k)
        .copy()
    )

    print(
        f"\nTop {len(selected)} recommendations "
        "from HELD-OUT configurations:"
    )

    print(
        selected.to_string(
            index=False
        )
    )

    # -----------------------------------------------------------------
    # 6. Re-execute top held-out configurations
    # -----------------------------------------------------------------

    configs = [
        config
        for config
        in config_generator(scenario)
        if config["model_name"]
        in ALLOWED_MODELS
    ]

    config_map = {
        int(config["id"]):
            config
        for config in configs
    }

    saved_holdout_map = (
        holdout_df
        .set_index("config_id")
    )

    validation_rows = []

    for rank, (_, recommendation) in enumerate(
        selected.iterrows(),
        start=1,
    ):

        config_id = int(
            recommendation[
                "config_id"
            ]
        )

        if config_id not in config_map:
            raise KeyError(
                f"Configuration {config_id} "
                "was not found."
            )

        config = config_map[
            config_id
        ]

        reexecuted = evaluate_pipeline(
            config=config,
            data_df=scenario_df,
            experiment_id=(
                f"{FINAL_EXPERIMENT_ID}_"
                "heldout_reexecution"
            ),
        )

        recommender_prediction = float(
            recommendation[
                "predicted_delta_rmse_pct"
            ]
        )

        saved_prediction = float(
            saved_holdout_map.loc[
                config_id,
                "predicted_delta_rmse_pct",
            ]
        )

        stored_actual = float(
            saved_holdout_map.loc[
                config_id,
                "actual_delta_rmse_pct",
            ]
        )

        reexecuted_actual = float(
            reexecuted[
                "delta_rmse_pct"
            ]
        )

        validation_rows.append({
            "rank": rank,
            "scenario": scenario,
            "config_id": config_id,
            "model_name":
                recommendation[
                    "model_name"
                ],

            "predicted_delta_rmse_pct":
                recommender_prediction,

            "saved_holdout_predicted_delta_rmse_pct":
                saved_prediction,

            "prediction_rebuild_difference_pct_points":
                (
                    recommender_prediction
                    - saved_prediction
                ),

            "stored_actual_delta_rmse_pct":
                stored_actual,

            "reexecuted_actual_delta_rmse_pct":
                reexecuted_actual,

            "reexecution_difference_pct_points":
                (
                    reexecuted_actual
                    - stored_actual
                ),

            "prediction_error_pct_points":
                (
                    reexecuted_actual
                    - recommender_prediction
                ),

            "absolute_prediction_error_pct_points":
                abs(
                    reexecuted_actual
                    - recommender_prediction
                ),

            "actual_rmse":
                float(
                    reexecuted["rmse"]
                ),

            "baseline_rmse":
                float(
                    reexecuted[
                        "baseline_rmse"
                    ]
                ),
        })

    validation_df = pd.DataFrame(
        validation_rows
    )

    # -----------------------------------------------------------------
    # 7. Save
    # -----------------------------------------------------------------

    output_dir = Path(
        FINAL_RECOMMENDATION_DIR
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    validation_file = (
        output_dir
        / (
            f"{scenario}_"
            "heldout_recommendation_validation.csv"
        )
    )

    validation_df.to_csv(
        validation_file,
        index=False,
    )

    mean_reexecution_difference = float(
        validation_df[
            "reexecution_difference_pct_points"
        ]
        .abs()
        .mean()
    )

    max_reexecution_difference = float(
        validation_df[
            "reexecution_difference_pct_points"
        ]
        .abs()
        .max()
    )

    mean_prediction_rebuild_difference = float(
        validation_df[
            "prediction_rebuild_difference_pct_points"
        ]
        .abs()
        .mean()
    )

    summary = {
        "scenario": scenario,
        "experiment_id":
            FINAL_EXPERIMENT_ID,
        "n_test":
            metrics["n_test"],
        "top_k":
            metrics["top_k"],
        "holdout_rmse":
            metrics["rmse"],
        "holdout_mae":
            metrics["mae"],
        "holdout_pearson":
            metrics["pearson"],
        "holdout_spearman":
            metrics["spearman"],
        "top_k_overlap_count":
            metrics[
                "top_k_overlap_count"
            ],
        "top_k_overlap_ratio":
            metrics[
                "top_k_overlap_ratio"
            ],
        "predicted_best_config":
            metrics[
                "predicted_best_config"
            ],
        "predicted_best_actual_rank":
            metrics[
                "predicted_best_actual_rank"
            ],
        "recommendation_regret":
            metrics[
                "recommendation_regret"
            ],
        "sign_accuracy":
            metrics[
                "sign_accuracy"
            ],
        "mean_abs_reexecution_difference":
            mean_reexecution_difference,
        "max_abs_reexecution_difference":
            max_reexecution_difference,
        "mean_abs_prediction_rebuild_difference":
            mean_prediction_rebuild_difference,
    }

    summary_df = pd.DataFrame(
        [summary]
    )

    summary_file = (
        output_dir
        / (
            f"{scenario}_"
            "heldout_validation_summary.csv"
        )
    )

    summary_df.to_csv(
        summary_file,
        index=False,
    )

    print("\n" + "=" * 100)
    print("HELD-OUT VALIDATION COMPLETE")
    print("=" * 100)

    print(
        f"Saved validation rows: "
        f"{validation_file}"
    )

    print(
        f"Saved summary: "
        f"{summary_file}"
    )

    print("\nRe-executed recommendations:")

    print(
        validation_df.to_string(
            index=False
        )
    )

    return summary_df


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Validate recommendations using only "
            "official held-out meta-test configurations."
        )
    )

    parser.add_argument(
        "--scenario",
        choices=[
            SCENARIO_ELECTRICITY,
            SCENARIO_POKEMON,
            "both",
        ],
        default="both",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
    )

    return parser.parse_args()


def main():

    args = parse_args()

    if args.top_k <= 0:
        raise ValueError(
            "--top-k must be > 0"
        )

    scenarios = []

    if args.scenario == "both":
        scenarios = (
            SUPPORTED_SCENARIOS
        )
    else:
        scenarios = [
            args.scenario
        ]

    summaries = []

    for scenario in scenarios:

        summary = validate_scenario(
            scenario=scenario,
            top_k=args.top_k,
        )

        summaries.append(
            summary
        )

    if len(summaries) > 1:

        combined = pd.concat(
            summaries,
            ignore_index=True,
        )

        combined_path = (
            Path(
                FINAL_RECOMMENDATION_DIR
            )
            / (
                "heldout_recommendation_"
                "validation_summary.csv"
            )
        )

        combined.to_csv(
            combined_path,
            index=False,
        )

        print(
            f"\nSaved combined summary: "
            f"{combined_path}"
        )


if __name__ == "__main__":
    main()