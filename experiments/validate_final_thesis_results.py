# experiments/validate_final_thesis_results.py

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sqlalchemy import text

from forecast_meta.pipeline_gen import (
    config_generator,
)

from forecast_meta.storage import (
    engine,
    get_database_backend,
    get_database_url,
)

from forecast_meta.config import (
    PERFORMANCE_TABLE,
    SCENARIO_ELECTRICITY,
    SCENARIO_POKEMON,
    FINAL_RECOMMENDATION_DIR,
    FINAL_EXPERIMENT_ID,
    META_SPLIT_FILE,
)


SCENARIOS = [
    SCENARIO_ELECTRICITY,
    SCENARIO_POKEMON,
]

RECOMMENDATION_DIR = (
    FINAL_RECOMMENDATION_DIR
)


# ---------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------

def safe_pearson(a, b):

    a = np.asarray(
        a,
        dtype=float,
    )

    b = np.asarray(
        b,
        dtype=float,
    )

    if len(a) <= 1:
        return np.nan

    if (
        np.std(a) == 0
        or np.std(b) == 0
    ):
        return np.nan

    return float(
        np.corrcoef(
            a,
            b,
        )[0, 1]
    )


def safe_spearman(a, b):

    if len(a) <= 1:
        return np.nan

    result = spearmanr(
        a,
        b,
    )

    statistic = getattr(
        result,
        "statistic",
        result[0],
    )

    return float(statistic)


# ---------------------------------------------------------------------
# Load official meta-model split
# ---------------------------------------------------------------------

def load_meta_split():

    path = Path(
        META_SPLIT_FILE
    )

    if not path.exists():
        raise FileNotFoundError(
            "Official meta-model split file "
            f"not found: {path}"
        )

    split_df = pd.read_csv(
        path
    )

    required_columns = {
        "experiment_id",
        "scenario",
        "config_id",
        "meta_split",
    }

    missing = (
        required_columns
        - set(split_df.columns)
    )

    if missing:
        raise ValueError(
            "Meta-model split file is missing: "
            f"{sorted(missing)}"
        )

    split_df = split_df[
        split_df["experiment_id"]
        .astype(str)
        == str(FINAL_EXPERIMENT_ID)
    ].copy()

    if split_df.empty:
        raise ValueError(
            "No split rows found for "
            f"FINAL_EXPERIMENT_ID="
            f"'{FINAL_EXPERIMENT_ID}'."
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

    return split_df


# ---------------------------------------------------------------------
# Load actual final experiment rows
# ---------------------------------------------------------------------

def load_actual_results(
    scenario: str,
):

    query = text(
        f"""
        SELECT
            experiment_id,
            run_timestamp,
            config_id,
            scenario,
            model_name,
            include_weather,
            include_holiday,
            include_social,
            include_meta,
            missing_strategy,
            scale,
            outlier,
            log,
            diff24,
            n_lags,
            n_rolling,
            rmse,
            mae,
            baseline_rmse,
            delta_rmse,
            delta_rmse_pct
                AS actual_delta_rmse_pct
        FROM {PERFORMANCE_TABLE}
        WHERE
            experiment_id = :experiment_id
            AND scenario = :scenario
        ORDER BY config_id
        """
    )

    actual = pd.read_sql(
        query,
        engine,
        params={
            "experiment_id":
                FINAL_EXPERIMENT_ID,
            "scenario":
                scenario,
        },
    )

    if actual.empty:
        raise ValueError(
            f"No final experiment rows found "
            f"for '{scenario}'."
        )

    actual["config_id"] = (
        pd.to_numeric(
            actual["config_id"],
            errors="raise",
        )
        .astype(int)
    )

    duplicate_count = int(
        actual.duplicated(
            subset=["config_id"]
        ).sum()
    )

    if duplicate_count > 0:
        duplicate_ids = (
            actual[
                actual.duplicated(
                    subset=["config_id"],
                    keep=False,
                )
            ][
                "config_id"
            ]
            .sort_values()
            .unique()
            .tolist()
        )

        raise ValueError(
            f"{scenario} final experiment "
            "contains duplicate config IDs.\n"
            f"Duplicates: {duplicate_ids[:30]}"
        )

    return actual.reset_index(
        drop=True
    )


# ---------------------------------------------------------------------
# Load prediction/recommendation file
# ---------------------------------------------------------------------

def load_predicted_recommendations(
    scenario: str,
):

    path = (
        RECOMMENDATION_DIR
        / f"{scenario}_all_recommendations.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Recommendation file not found: "
            f"{path}\n"
            "Generate final recommendations first."
        )

    predicted = pd.read_csv(
        path
    )

    required_columns = {
        "config_id",
        "predicted_delta_rmse_pct",
    }

    missing = (
        required_columns
        - set(predicted.columns)
    )

    if missing:
        raise ValueError(
            "Recommendation file is missing: "
            f"{sorted(missing)}"
        )

    predicted["config_id"] = (
        pd.to_numeric(
            predicted["config_id"],
            errors="raise",
        )
        .astype(int)
    )

    duplicate_count = int(
        predicted.duplicated(
            subset=["config_id"]
        ).sum()
    )

    if duplicate_count > 0:
        raise ValueError(
            f"{scenario} recommendation file "
            "contains duplicate config IDs."
        )

    return predicted.reset_index(
        drop=True
    )


# ---------------------------------------------------------------------
# Full-grid completeness validation
# ---------------------------------------------------------------------

def validate_completeness(
    scenario,
    actual,
    predicted,
    scenario_split,
):

    expected_configs = len(
        config_generator(
            scenario
        )
    )

    expected_ids = set(
        range(expected_configs)
    )

    actual_ids = set(
        actual["config_id"]
    )

    predicted_ids = set(
        predicted["config_id"]
    )

    split_ids = set(
        scenario_split[
            "config_id"
        ]
    )

    required_actual_columns = [
        "rmse",
        "mae",
        "baseline_rmse",
        "delta_rmse",
        "actual_delta_rmse_pct",
    ]

    null_actual = (
        actual[
            required_actual_columns
        ]
        .isna()
        .sum()
    )

    null_predicted = int(
        predicted[
            "predicted_delta_rmse_pct"
        ]
        .isna()
        .sum()
    )

    split_conflicts = (
        scenario_split
        .groupby(
            "config_id"
        )[
            "meta_split"
        ]
        .nunique()
    )

    conflicting_split_ids = (
        split_conflicts[
            split_conflicts > 1
        ]
        .index
        .tolist()
    )

    train_count = int(
        (
            scenario_split[
                "meta_split"
            ]
            == "train"
        ).sum()
    )

    test_count = int(
        (
            scenario_split[
                "meta_split"
            ]
            == "test"
        ).sum()
    )

    print("\n" + "=" * 100)
    print(
        f"FULL-GRID COMPLETENESS: "
        f"{scenario.upper()}"
    )
    print("=" * 100)

    print(
        f"Expected configs: "
        f"{expected_configs}"
    )

    print(
        f"Actual final rows: "
        f"{len(actual)}"
    )

    print(
        f"Predicted recommendation rows: "
        f"{len(predicted)}"
    )

    print(
        f"Meta split rows: "
        f"{len(scenario_split)}"
    )

    print(
        f"Meta train rows: "
        f"{train_count}"
    )

    print(
        f"Meta test rows: "
        f"{test_count}"
    )

    print(
        "Missing actual IDs: "
        f"{sorted(expected_ids - actual_ids)[:20]}"
    )

    print(
        "Missing predicted IDs: "
        f"{sorted(expected_ids - predicted_ids)[:20]}"
    )

    print(
        "Missing split IDs: "
        f"{sorted(expected_ids - split_ids)[:20]}"
    )

    print(
        "Split conflicts: "
        f"{conflicting_split_ids[:20]}"
    )

    print("\nActual result null counts:")
    print(
        null_actual.to_string()
    )

    print(
        "\nPredicted delta null count: "
        f"{null_predicted}"
    )

    passed = bool(
        len(actual)
        == expected_configs

        and actual[
            "config_id"
        ].nunique()
        == expected_configs

        and len(predicted)
        == expected_configs

        and predicted[
            "config_id"
        ].nunique()
        == expected_configs

        and len(scenario_split)
        == expected_configs

        and scenario_split[
            "config_id"
        ].nunique()
        == expected_configs

        and actual_ids
        == expected_ids

        and predicted_ids
        == expected_ids

        and split_ids
        == expected_ids

        and len(
            conflicting_split_ids
        )
        == 0

        and int(
            null_actual.sum()
        )
        == 0

        and null_predicted
        == 0

        and (
            train_count
            + test_count
        )
        == expected_configs
    )

    print(
        f"\nCompleteness passed: "
        f"{passed}"
    )

    return {
        "passed": passed,
        "expected_configs":
            expected_configs,
        "train_count":
            train_count,
        "test_count":
            test_count,
    }


# ---------------------------------------------------------------------
# HELD-OUT prediction quality only
# ---------------------------------------------------------------------

def validate_prediction_quality(
    scenario,
    actual,
    predicted,
    scenario_split,
):

    heldout_ids = set(
        scenario_split[
            scenario_split[
                "meta_split"
            ]
            == "test"
        ][
            "config_id"
        ]
        .tolist()
    )

    if not heldout_ids:
        raise ValueError(
            f"No held-out meta-test configs "
            f"for {scenario}."
        )

    actual_test = (
        actual[
            actual["config_id"]
            .isin(heldout_ids)
        ]
        .copy()
    )

    predicted_test = (
        predicted[
            predicted["config_id"]
            .isin(heldout_ids)
        ]
        .copy()
    )

    comparison = (
        predicted_test
        .merge(
            actual_test,
            on="config_id",
            how="inner",
            suffixes=(
                "_pred",
                "_actual",
            ),
        )
    )

    if len(comparison) != len(
        heldout_ids
    ):
        matched_ids = set(
            comparison[
                "config_id"
            ]
        )

        missing_ids = sorted(
            heldout_ids
            - matched_ids
        )

        raise ValueError(
            "Not every held-out config has "
            "both actual and predicted values.\n"
            f"Missing IDs: {missing_ids}"
        )

    y_actual = (
        comparison[
            "actual_delta_rmse_pct"
        ]
        .to_numpy(dtype=float)
    )

    y_pred = (
        comparison[
            "predicted_delta_rmse_pct"
        ]
        .to_numpy(dtype=float)
    )

    mae = float(
        np.mean(
            np.abs(
                y_actual
                - y_pred
            )
        )
    )

    rmse = float(
        np.sqrt(
            np.mean(
                (
                    y_actual
                    - y_pred
                ) ** 2
            )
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

    sign_accuracy = float(
        np.mean(
            (y_actual > 0)
            == (y_pred > 0)
        )
    )

    actual_sorted = (
        comparison
        .sort_values(
            "actual_delta_rmse_pct",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    predicted_sorted = (
        comparison
        .sort_values(
            "predicted_delta_rmse_pct",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    ranking_metrics = {}

    for requested_k in [
        5,
        10,
    ]:

        effective_k = min(
            requested_k,
            len(comparison),
        )

        actual_top = set(
            actual_sorted
            .head(effective_k)[
                "config_id"
            ]
        )

        predicted_top = set(
            predicted_sorted
            .head(effective_k)[
                "config_id"
            ]
        )

        overlap = len(
            actual_top
            & predicted_top
        )

        ranking_metrics[
            f"top_{requested_k}_overlap_count"
        ] = overlap

        ranking_metrics[
            f"top_{requested_k}_overlap_ratio"
        ] = (
            overlap
            / effective_k
            if effective_k > 0
            else np.nan
        )

    actual_best = (
        actual_sorted.iloc[0]
    )

    predicted_best = (
        predicted_sorted.iloc[0]
    )

    predicted_best_config = int(
        predicted_best[
            "config_id"
        ]
    )

    predicted_best_actual_rank = (
        int(
            actual_sorted.index[
                actual_sorted[
                    "config_id"
                ]
                == predicted_best_config
            ][0]
        )
        + 1
    )

    recommendation_regret = float(
        actual_best[
            "actual_delta_rmse_pct"
        ]
        - predicted_best[
            "actual_delta_rmse_pct"
        ]
    )

    print("\n" + "=" * 100)
    print(
        f"HELD-OUT PREDICTION QUALITY: "
        f"{scenario.upper()}"
    )
    print("=" * 100)

    print(
        f"Held-out rows: "
        f"{len(comparison)}"
    )

    print(
        f"Prediction MAE: "
        f"{mae:.4f}"
    )

    print(
        f"Prediction RMSE: "
        f"{rmse:.4f}"
    )

    print(
        f"Pearson: "
        f"{pearson:.4f}"
    )

    print(
        f"Spearman: "
        f"{spearman:.4f}"
    )

    print(
        f"Sign accuracy: "
        f"{sign_accuracy:.2%}"
    )

    print(
        "Top-5 overlap: "
        f"{ranking_metrics['top_5_overlap_count']}/"
        f"{min(5, len(comparison))}"
    )

    print(
        "Top-10 overlap: "
        f"{ranking_metrics['top_10_overlap_count']}/"
        f"{min(10, len(comparison))}"
    )

    print(
        "Predicted best config: "
        f"{predicted_best_config}"
    )

    print(
        "Actual rank of predicted best: "
        f"{predicted_best_actual_rank}"
    )

    print(
        "Recommendation regret: "
        f"{recommendation_regret:.4f} "
        "percentage points"
    )

    return {
        "comparison":
            comparison,
        "n_test":
            len(comparison),
        "mae":
            mae,
        "rmse":
            rmse,
        "pearson":
            pearson,
        "spearman":
            spearman,
        "sign_accuracy":
            sign_accuracy,
        **ranking_metrics,
        "actual_best_config":
            int(
                actual_best[
                    "config_id"
                ]
            ),
        "predicted_best_config":
            predicted_best_config,
        "predicted_best_actual_rank":
            predicted_best_actual_rank,
        "recommendation_regret":
            recommendation_regret,
    }


# ---------------------------------------------------------------------
# External source usefulness on held-out rows
# ---------------------------------------------------------------------

def best_by_condition(
    df,
    value_col,
    condition,
):

    subset = df[
        condition
    ].copy()

    if subset.empty:
        return None

    return (
        subset
        .sort_values(
            value_col,
            ascending=False,
        )
        .iloc[0]
    )


def validate_external_usefulness(
    scenario,
    comparison,
):

    print("\n" + "=" * 100)
    print(
        "HELD-OUT EXTERNAL-DATA "
        f"USEFULNESS: {scenario.upper()}"
    )
    print("=" * 100)

    if scenario == SCENARIO_ELECTRICITY:

        checks = [
            (
                "weather",
                comparison[
                    "include_weather_pred"
                ] == 0,
                comparison[
                    "include_weather_pred"
                ] == 1,
            )
        ]

    elif scenario == SCENARIO_POKEMON:

        checks = [
            (
                "social",
                comparison[
                    "include_social_pred"
                ] == 0,
                comparison[
                    "include_social_pred"
                ] == 1,
            ),
            (
                "metadata",
                comparison[
                    "include_meta_pred"
                ] == 0,
                comparison[
                    "include_meta_pred"
                ] == 1,
            ),
        ]

    else:
        checks = []

    results = {}

    for (
        name,
        without_condition,
        with_condition,
    ) in checks:

        predicted_without = (
            best_by_condition(
                comparison,
                "predicted_delta_rmse_pct",
                without_condition,
            )
        )

        predicted_with = (
            best_by_condition(
                comparison,
                "predicted_delta_rmse_pct",
                with_condition,
            )
        )

        actual_without = (
            best_by_condition(
                comparison,
                "actual_delta_rmse_pct",
                without_condition,
            )
        )

        actual_with = (
            best_by_condition(
                comparison,
                "actual_delta_rmse_pct",
                with_condition,
            )
        )

        if (
            predicted_without
            is not None

            and predicted_with
            is not None
        ):
            predicted_gain = float(
                predicted_with[
                    "predicted_delta_rmse_pct"
                ]
                - predicted_without[
                    "predicted_delta_rmse_pct"
                ]
            )
        else:
            predicted_gain = np.nan

        if (
            actual_without
            is not None

            and actual_with
            is not None
        ):
            actual_gain = float(
                actual_with[
                    "actual_delta_rmse_pct"
                ]
                - actual_without[
                    "actual_delta_rmse_pct"
                ]
            )
        else:
            actual_gain = np.nan

        print(
            f"\n{name.upper()}"
        )

        print(
            f"Predicted gain: "
            f"{predicted_gain}"
        )

        print(
            f"Actual gain: "
            f"{actual_gain}"
        )

        results[
            f"{name}_predicted_gain"
        ] = predicted_gain

        results[
            f"{name}_actual_gain"
        ] = actual_gain

    return results


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    print("=" * 100)
    print("FINAL THESIS VALIDATION")
    print("=" * 100)

    print(
        f"Final experiment ID: "
        f"{FINAL_EXPERIMENT_ID}"
    )

    print(
        f"Database backend: "
        f"{get_database_backend()}"
    )

    print(
        f"Database URL: "
        f"{get_database_url()}"
    )

    print(
        f"Performance table: "
        f"{PERFORMANCE_TABLE}"
    )

    print(
        f"Recommendation directory: "
        f"{RECOMMENDATION_DIR}"
    )

    print("=" * 100)

    split_df = load_meta_split()

    all_passed = True
    summary_rows = []

    RECOMMENDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for scenario in SCENARIOS:

        actual = load_actual_results(
            scenario
        )

        predicted = (
            load_predicted_recommendations(
                scenario
            )
        )

        scenario_split = (
            split_df[
                split_df[
                    "scenario"
                ]
                == scenario
            ]
            .copy()
        )

        if scenario_split.empty:
            raise ValueError(
                f"No official split rows "
                f"for {scenario}."
            )

        completeness = (
            validate_completeness(
                scenario=scenario,
                actual=actual,
                predicted=predicted,
                scenario_split=
                    scenario_split,
            )
        )

        all_passed = (
            all_passed
            and completeness["passed"]
        )

        quality = (
            validate_prediction_quality(
                scenario=scenario,
                actual=actual,
                predicted=predicted,
                scenario_split=
                    scenario_split,
            )
        )

        external_metrics = (
            validate_external_usefulness(
                scenario=scenario,
                comparison=quality[
                    "comparison"
                ],
            )
        )

        # Save complete held-out predicted vs actual
        # comparison for thesis analysis.
        comparison_file = (
            RECOMMENDATION_DIR
            / (
                f"{scenario}_"
                "holdout_prediction_comparison.csv"
            )
        )

        quality[
            "comparison"
        ].to_csv(
            comparison_file,
            index=False,
        )

        summary_row = {
            "scenario":
                scenario,

            "experiment_id":
                FINAL_EXPERIMENT_ID,

            "completeness_passed":
                completeness["passed"],

            "total_configs":
                completeness[
                    "expected_configs"
                ],

            "meta_train_rows":
                completeness[
                    "train_count"
                ],

            "meta_test_rows":
                completeness[
                    "test_count"
                ],

            "holdout_mae":
                quality["mae"],

            "holdout_rmse":
                quality["rmse"],

            "holdout_pearson":
                quality["pearson"],

            "holdout_spearman":
                quality["spearman"],

            "holdout_sign_accuracy":
                quality[
                    "sign_accuracy"
                ],

            "top_5_overlap_count":
                quality[
                    "top_5_overlap_count"
                ],

            "top_5_overlap_ratio":
                quality[
                    "top_5_overlap_ratio"
                ],

            "top_10_overlap_count":
                quality[
                    "top_10_overlap_count"
                ],

            "top_10_overlap_ratio":
                quality[
                    "top_10_overlap_ratio"
                ],

            "actual_best_config":
                quality[
                    "actual_best_config"
                ],

            "predicted_best_config":
                quality[
                    "predicted_best_config"
                ],

            "predicted_best_actual_rank":
                quality[
                    "predicted_best_actual_rank"
                ],

            "recommendation_regret":
                quality[
                    "recommendation_regret"
                ],

            **external_metrics,
        }

        summary_rows.append(
            summary_row
        )

        print(
            f"\nSaved held-out comparison: "
            f"{comparison_file}"
        )

    summary = pd.DataFrame(
        summary_rows
    )

    summary_path = (
        RECOMMENDATION_DIR
        / "final_validation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 100)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 100)

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        f"\nSaved final validation "
        f"summary to: {summary_path}"
    )

    print(
        f"\nOverall completeness "
        f"passed: {all_passed}"
    )

    if all_passed:

        print(
            "\nAll full-grid completeness "
            "checks passed."
        )

        print(
            "Prediction-quality statistics "
            "above use ONLY unseen meta-test "
            "configurations."
        )

    else:

        print(
            "\nDo not use the results for "
            "final thesis reporting yet."
        )


if __name__ == "__main__":
    main()