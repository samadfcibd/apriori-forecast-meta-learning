# experiments/meta_training_size_experiment.py

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from forecast_meta.config import (
    FINAL_EXPERIMENT_ID,
    META_TARGET_COL,
    META_TEST_SIZE,
    META_XGBOOST_PARAMS,
    OUTPUT_DIR,
    RANDOM_STATE,
)

from forecast_meta.meta_model import (
    load_performance_data,
    get_meta_feature_columns,
    make_meta_train_test_indices,
)


# ---------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------

TRAINING_FRACTIONS = [
    0.20,
    0.40,
    0.60,
    0.80,
    1.00,
]

# Ten repetitions of the training-pool sampling.
# The fixed 20% holdout remains identical for every repetition.
SAMPLING_SEEDS = [
    42,
    52,
    62,
    72,
    82,
    92,
    102,
    112,
    122,
    132,
]

TOP_K_VALUES = [5, 10]

EXPERIMENT_OUTPUT_DIR = (
    Path(OUTPUT_DIR)
    / "training_size"
)

RUNS_FILE = (
    EXPERIMENT_OUTPUT_DIR
    / "meta_training_size_runs.csv"
)

SUMMARY_FILE = (
    EXPERIMENT_OUTPUT_DIR
    / "meta_training_size_summary.csv"
)

PREDICTIONS_FILE = (
    EXPERIMENT_OUTPUT_DIR
    / "meta_training_size_predictions.csv"
)

FIXED_HOLDOUT_FILE = (
    EXPERIMENT_OUTPUT_DIR
    / "meta_training_size_fixed_holdout.csv"
)

MEMBERSHIP_FILE = (
    EXPERIMENT_OUTPUT_DIR
    / "meta_training_size_membership.csv"
)


# ---------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------

def calculate_rmse(y_true, y_pred) -> float:
    """
    Version-compatible RMSE calculation.
    """
    return float(
        mean_squared_error(
            y_true,
            y_pred,
        ) ** 0.5
    )


def safe_pearson(y_true, y_pred) -> float:
    """
    Calculate Pearson correlation safely.
    """
    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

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
    """
    Calculate Spearman rank correlation safely.
    """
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


# ---------------------------------------------------------------------
# Nested training subsets
# ---------------------------------------------------------------------

def build_nested_training_subset(
    df: pd.DataFrame,
    train_pool_indices,
    fraction: float,
    seed: int,
):
    """
    Select a nested fraction of the available meta-training pool.

    Sampling is performed separately for each scenario so that the
    scenario composition remains approximately constant.

    For one seed, the same scenario-specific shuffled order is used
    for every fraction. Therefore:

        T20 ⊂ T40 ⊂ T60 ⊂ T80 ⊂ T100
    """

    train_pool = df.loc[
        train_pool_indices
    ].copy()

    selected_indices = []

    scenarios = sorted(
        train_pool["scenario"]
        .astype(str)
        .unique()
        .tolist()
    )

    for scenario_position, scenario in enumerate(
        scenarios
    ):
        scenario_indices = (
            train_pool[
                train_pool["scenario"].astype(str)
                == scenario
            ]
            .index
            .to_numpy()
        )

        # A deterministic scenario-specific RNG.
        scenario_seed = (
            seed
            + scenario_position * 10000
        )

        rng = np.random.RandomState(
            scenario_seed
        )

        shuffled_indices = (
            scenario_indices.copy()
        )

        rng.shuffle(
            shuffled_indices
        )

        if fraction >= 1.0:
            n_selected = len(
                shuffled_indices
            )
        else:
            n_selected = max(
                1,
                int(
                    round(
                        len(shuffled_indices)
                        * fraction
                    )
                ),
            )

        selected_indices.extend(
            shuffled_indices[
                :n_selected
            ].tolist()
        )

    selected_set = set(selected_indices)

    return np.asarray(
        [
            idx
            for idx in train_pool_indices
            if idx in selected_set
        ],
        dtype=int,
    )


# ---------------------------------------------------------------------
# Ranking/recommendation metrics
# ---------------------------------------------------------------------

def calculate_ranking_metrics(
    scope_df: pd.DataFrame,
):
    """
    Calculate recommendation-oriented metrics for one test subset.
    """

    if scope_df.empty:
        return {}

    actual_sorted = (
        scope_df
        .sort_values(
            "actual_delta_rmse_pct",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    predicted_sorted = (
        scope_df
        .sort_values(
            "predicted_delta_rmse_pct",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    result = {}

    for requested_k in TOP_K_VALUES:

        effective_k = min(
            requested_k,
            len(scope_df),
        )

        if effective_k == 0:
            result[
                f"top_{requested_k}_overlap_count"
            ] = np.nan

            result[
                f"top_{requested_k}_overlap_ratio"
            ] = np.nan

            continue

        actual_top_ids = set(
            actual_sorted
            .head(effective_k)[
                "config_id"
            ]
            .tolist()
        )

        predicted_top_ids = set(
            predicted_sorted
            .head(effective_k)[
                "config_id"
            ]
            .tolist()
        )

        overlap_count = len(
            actual_top_ids
            & predicted_top_ids
        )

        result[
            f"top_{requested_k}_overlap_count"
        ] = overlap_count

        result[
            f"top_{requested_k}_overlap_ratio"
        ] = (
            overlap_count
            / effective_k
        )

    predicted_best_config_id = int(
        predicted_sorted.iloc[0][
            "config_id"
        ]
    )

    actual_best_value = float(
        actual_sorted.iloc[0][
            "actual_delta_rmse_pct"
        ]
    )

    predicted_best_row = (
        scope_df[
            scope_df["config_id"]
            == predicted_best_config_id
        ]
        .iloc[0]
    )

    actual_value_of_predicted_best = float(
        predicted_best_row[
            "actual_delta_rmse_pct"
        ]
    )

    actual_rank_matches = (
        actual_sorted.index[
            actual_sorted["config_id"]
            == predicted_best_config_id
        ]
        .tolist()
    )

    if actual_rank_matches:
        predicted_best_actual_rank = (
            actual_rank_matches[0]
            + 1
        )
    else:
        predicted_best_actual_rank = np.nan

    recommendation_regret = (
        actual_best_value
        - actual_value_of_predicted_best
    )

    result.update({
        "predicted_best_config_id":
            predicted_best_config_id,

        "predicted_best_actual_rank":
            predicted_best_actual_rank,

        "actual_best_delta_rmse_pct":
            actual_best_value,

        "actual_delta_of_predicted_best":
            actual_value_of_predicted_best,

        "recommendation_regret":
            recommendation_regret,
    })

    return result


# ---------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------

def evaluate_predictions(
    prediction_df: pd.DataFrame,
    scope: str,
):
    """
    Evaluate prediction quality for either:
        - all holdout rows;
        - electricity holdout rows;
        - pokemon holdout rows.
    """

    if scope == "all":
        scope_df = (
            prediction_df.copy()
        )
    else:
        scope_df = (
            prediction_df[
                prediction_df["scenario"]
                == scope
            ]
            .copy()
        )

    if scope_df.empty:
        return None

    actual = (
        scope_df[
            "actual_delta_rmse_pct"
        ]
        .to_numpy(dtype=float)
    )

    predicted = (
        scope_df[
            "predicted_delta_rmse_pct"
        ]
        .to_numpy(dtype=float)
    )

    metrics = {
        "scope": scope,
        "n_test": len(scope_df),

        "rmse": calculate_rmse(
            actual,
            predicted,
        ),

        "mae": float(
            mean_absolute_error(
                actual,
                predicted,
            )
        ),

        "pearson": safe_pearson(
            actual,
            predicted,
        ),

        "spearman": safe_spearman(
            actual,
            predicted,
        ),
    }

    # Recommendation metrics are most meaningful per scenario.
    if scope != "all":
        metrics.update(
            calculate_ranking_metrics(
                scope_df
            )
        )

    return metrics


# ---------------------------------------------------------------------
# Summary helper
# ---------------------------------------------------------------------

def create_summary(
    runs_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Aggregate the repeated runs into mean/std results suitable for
    thesis tables and learning-curve plots.
    """

    metric_columns = [
        "n_train",
        "n_test",
        "rmse",
        "mae",
        "pearson",
        "spearman",
        "top_5_overlap_count",
        "top_5_overlap_ratio",
        "top_10_overlap_count",
        "top_10_overlap_ratio",
        "predicted_best_actual_rank",
        "recommendation_regret",
    ]

    available_metrics = [
        col
        for col in metric_columns
        if col in runs_df.columns
    ]

    grouped = runs_df.groupby(
        [
            "training_fraction",
            "training_percent",
            "scope",
        ],
        dropna=False,
    )

    summary_parts = []

    for metric in available_metrics:

        metric_summary = (
            grouped[metric]
            .agg(
                ["mean", "std"]
            )
            .reset_index()
            .rename(
                columns={
                    "mean":
                        f"mean_{metric}",
                    "std":
                        f"std_{metric}",
                }
            )
        )

        summary_parts.append(
            metric_summary
        )

    if not summary_parts:
        return pd.DataFrame()

    summary = summary_parts[0]

    for part in summary_parts[1:]:
        summary = summary.merge(
            part,
            on=[
                "training_fraction",
                "training_percent",
                "scope",
            ],
            how="outer",
        )

    return (
        summary
        .sort_values(
            [
                "scope",
                "training_fraction",
            ]
        )
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def main():

    EXPERIMENT_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)
    print("META-MODEL TRAINING-SIZE EXPERIMENT")
    print("=" * 100)

    print(
        f"Final experiment ID: "
        f"{FINAL_EXPERIMENT_ID}"
    )

    print(
        f"Meta target: "
        f"{META_TARGET_COL}"
    )

    print(
        f"Fixed meta-test size: "
        f"{META_TEST_SIZE:.0%}"
    )

    print(
        f"Fixed holdout random state: "
        f"{RANDOM_STATE}"
    )

    print(
        "Training fractions: "
        f"{TRAINING_FRACTIONS}"
    )

    print(
        f"Sampling repetitions: "
        f"{len(SAMPLING_SEEDS)}"
    )

    print("=" * 100)

    # -----------------------------------------------------------------
    # 1. Load final experiment data only
    # -----------------------------------------------------------------

    df = load_performance_data(
        experiment_id=FINAL_EXPERIMENT_ID
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No performance rows were found for "
            f"FINAL_EXPERIMENT_ID="
            f"'{FINAL_EXPERIMENT_ID}'."
        )

    print(
        f"Loaded final performance rows: "
        f"{len(df)}"
    )

    # Stable row identifier used throughout this experiment.
    df["meta_row_index"] = np.arange(
        len(df)
    )

    # -----------------------------------------------------------------
    # 2. Validate final dataset
    # -----------------------------------------------------------------

    required_columns = {
        "experiment_id",
        "scenario",
        "config_id",
        META_TARGET_COL,
    }

    missing_required = (
        required_columns
        - set(df.columns)
    )

    if missing_required:
        raise ValueError(
            "Required performance columns are missing: "
            f"{sorted(missing_required)}"
        )

    duplicate_mask = df.duplicated(
        subset=[
            "scenario",
            "config_id",
        ],
        keep=False,
    )

    if duplicate_mask.any():
        duplicates = (
            df.loc[
                duplicate_mask,
                [
                    "scenario",
                    "config_id",
                ]
            ]
            .sort_values(
                [
                    "scenario",
                    "config_id",
                ]
            )
        )

        raise ValueError(
            "Duplicate scenario/config_id rows were found "
            "in the final experiment dataset.\n"
            f"{duplicates.head(30).to_string(index=False)}"
        )

    if df[META_TARGET_COL].isna().any():
        raise ValueError(
            f"Target column '{META_TARGET_COL}' "
            "contains missing values."
        )

    print("\nRows by scenario:")

    print(
        df.groupby("scenario")
        .size()
        .to_string()
    )

    # -----------------------------------------------------------------
    # 3. Prepare feature matrix
    # -----------------------------------------------------------------

    feature_cols = (
        get_meta_feature_columns(df)
    )

    if not feature_cols:
        raise ValueError(
            "No meta-model features were found."
        )

    print(
        f"\nNumber of meta-model features: "
        f"{len(feature_cols)}"
    )

    X = (
        df[feature_cols]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .fillna(0.0)
        .astype(float)
    )

    y = (
        df[META_TARGET_COL]
        .to_numpy(dtype=float)
    )

    # -----------------------------------------------------------------
    # 4. Create ONE fixed stratified holdout
    # -----------------------------------------------------------------

    (
        train_pool_indices,
        test_indices,
    ) = make_meta_train_test_indices(
        df=df,
    )

    train_pool_df = (
        df.loc[
            train_pool_indices
        ]
        .copy()
    )

    holdout_df = (
        df.loc[
            test_indices
        ]
        .copy()
    )

    print("\nFixed meta split:")
    print(
        f"  Training pool: "
        f"{len(train_pool_df)}"
    )

    print(
        f"  Fixed holdout: "
        f"{len(holdout_df)}"
    )

    print("\nTraining-pool rows by scenario:")

    print(
        train_pool_df
        .groupby("scenario")
        .size()
        .to_string()
    )

    print("\nHoldout rows by scenario:")

    print(
        holdout_df
        .groupby("scenario")
        .size()
        .to_string()
    )

    # Save the fixed test set so the thesis experiment is auditable.
    fixed_holdout_export = (
        holdout_df[
            [
                "meta_row_index",
                "experiment_id",
                "scenario",
                "config_id",
                META_TARGET_COL,
            ]
        ]
        .copy()
        .rename(
            columns={
                META_TARGET_COL:
                    "actual_delta_rmse_pct"
            }
        )
        .sort_values(
            [
                "scenario",
                "config_id",
            ]
        )
        .reset_index(drop=True)
    )

    fixed_holdout_export.to_csv(
        FIXED_HOLDOUT_FILE,
        index=False,
    )

    # -----------------------------------------------------------------
    # 5. Run training-size experiment
    # -----------------------------------------------------------------

    run_rows = []
    prediction_rows = []
    membership_rows = []

    scopes = [
        "all",
        *sorted(
            df["scenario"]
            .astype(str)
            .unique()
            .tolist()
        ),
    ]

    total_runs = (
        len(SAMPLING_SEEDS)
        * len(TRAINING_FRACTIONS)
    )

    run_number = 0

    for seed in SAMPLING_SEEDS:

        for fraction in TRAINING_FRACTIONS:

            run_number += 1

            print("\n" + "-" * 100)

            print(
                f"Run {run_number}/{total_runs} | "
                f"seed={seed} | "
                f"training_fraction="
                f"{fraction:.0%}"
            )

            # ---------------------------------------------------------
            # Create nested training subset
            # ---------------------------------------------------------

            selected_train_indices = (
                build_nested_training_subset(
                    df=df,
                    train_pool_indices=train_pool_indices,
                    fraction=fraction,
                    seed=seed,
                )
            )

            X_train = X.loc[
                selected_train_indices
            ]

            y_train = y[
                selected_train_indices
            ]

            X_test = X.loc[
                test_indices
            ]

            y_test = y[
                test_indices
            ]

            print(
                f"Training rows: "
                f"{len(selected_train_indices)}"
            )

            # Save training membership.
            for meta_row_index in (
                selected_train_indices
            ):
                membership_rows.append({
                    "seed": seed,
                    "training_fraction":
                        fraction,
                    "training_percent":
                        int(round(
                            fraction * 100
                        )),
                    "meta_row_index":
                        int(meta_row_index),
                    "experiment_id":
                        df.loc[
                            meta_row_index,
                            "experiment_id",
                        ],
                    "scenario":
                        df.loc[
                            meta_row_index,
                            "scenario",
                        ],
                    "config_id":
                        int(
                            df.loc[
                                meta_row_index,
                                "config_id",
                            ]
                        ),
                })

            # ---------------------------------------------------------
            # Train same XGBoost meta-model
            # ---------------------------------------------------------

            model = XGBRegressor(
                **META_XGBOOST_PARAMS
            )

            model.fit(
                X_train,
                y_train,
            )

            predictions = model.predict(
                X_test
            )

            # ---------------------------------------------------------
            # Build prediction table
            # ---------------------------------------------------------

            current_prediction_df = (
                df.loc[
                    test_indices,
                    [
                        "meta_row_index",
                        "experiment_id",
                        "scenario",
                        "config_id",
                    ]
                ]
                .copy()
                .reset_index(drop=True)
            )

            current_prediction_df[
                "actual_delta_rmse_pct"
            ] = y_test

            current_prediction_df[
                "predicted_delta_rmse_pct"
            ] = predictions

            current_prediction_df[
                "seed"
            ] = seed

            current_prediction_df[
                "training_fraction"
            ] = fraction

            current_prediction_df[
                "training_percent"
            ] = int(
                round(
                    fraction * 100
                )
            )

            prediction_rows.extend(
                current_prediction_df
                .to_dict(
                    orient="records"
                )
            )

            # ---------------------------------------------------------
            # Evaluate overall + scenario-specific performance
            # ---------------------------------------------------------

            for scope in scopes:

                metrics = (
                    evaluate_predictions(
                        prediction_df=(
                            current_prediction_df
                        ),
                        scope=scope,
                    )
                )

                if metrics is None:
                    continue

                scope_train_count = len(
                    df.loc[
                        selected_train_indices
                    ][
                        df.loc[
                            selected_train_indices,
                            "scenario",
                        ].astype(str)
                        == scope
                    ]
                ) if scope != "all" else len(
                    selected_train_indices
                )

                row = {
                    "seed": seed,
                    "training_fraction":
                        fraction,
                    "training_percent":
                        int(round(
                            fraction * 100
                        )),
                    "scope": scope,
                    "n_train":
                        scope_train_count,
                    **metrics,
                }

                run_rows.append(
                    row
                )

                print(
                    f"  {scope:12s} | "
                    f"n_train="
                    f"{scope_train_count:3d} | "
                    f"n_test="
                    f"{metrics['n_test']:3d} | "
                    f"RMSE="
                    f"{metrics['rmse']:.4f} | "
                    f"MAE="
                    f"{metrics['mae']:.4f} | "
                    f"Pearson="
                    f"{metrics['pearson']:.4f} | "
                    f"Spearman="
                    f"{metrics['spearman']:.4f}"
                )

    # -----------------------------------------------------------------
    # 6. Save raw experiment results
    # -----------------------------------------------------------------

    runs_df = pd.DataFrame(
        run_rows
    )

    predictions_df = pd.DataFrame(
        prediction_rows
    )

    membership_df = pd.DataFrame(
        membership_rows
    )

    runs_df.to_csv(
        RUNS_FILE,
        index=False,
    )

    predictions_df.to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    membership_df.to_csv(
        MEMBERSHIP_FILE,
        index=False,
    )

    # -----------------------------------------------------------------
    # 7. Create and save aggregated summary
    # -----------------------------------------------------------------

    summary_df = create_summary(
        runs_df
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    # -----------------------------------------------------------------
    # 8. Final report
    # -----------------------------------------------------------------

    print("\n" + "=" * 100)
    print("TRAINING-SIZE EXPERIMENT COMPLETE")
    print("=" * 100)

    print("\nSaved:")

    print(
        f"  {RUNS_FILE}"
    )

    print(
        f"  {SUMMARY_FILE}"
    )

    print(
        f"  {PREDICTIONS_FILE}"
    )

    print(
        f"  {FIXED_HOLDOUT_FILE}"
    )

    print(
        f"  {MEMBERSHIP_FILE}"
    )

    print("\nAggregated results:")

    display_columns = [
        "training_percent",
        "scope",
        "mean_rmse",
        "std_rmse",
        "mean_mae",
        "std_mae",
        "mean_pearson",
        "std_pearson",
        "mean_spearman",
        "std_spearman",
    ]

    display_columns = [
        col
        for col in display_columns
        if col in summary_df.columns
    ]

    print(
        summary_df[
            display_columns
        ].to_string(
            index=False
        )
    )

    print("=" * 100)


if __name__ == "__main__":
    main()