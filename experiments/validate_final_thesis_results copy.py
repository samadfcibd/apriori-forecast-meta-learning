from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from forecast_meta.pipeline_gen import config_generator
from forecast_meta.storage import engine, get_database_backend, get_database_url

from forecast_meta.config import (
    PERFORMANCE_TABLE,
    SCENARIO_ELECTRICITY,
    SCENARIO_POKEMON,
    FINAL_RECOMMENDATION_DIR,
)


SCENARIOS = [
    SCENARIO_ELECTRICITY,
    SCENARIO_POKEMON,
]

RECOMMENDATION_DIR = FINAL_RECOMMENDATION_DIR


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def safe_corr(a, b):
    a = pd.Series(a).astype(float)
    b = pd.Series(b).astype(float)

    if len(a) < 2:
        return np.nan

    if a.std() == 0 or b.std() == 0:
        return np.nan

    return a.corr(b)


def select_latest_result_per_config(actual: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """
    The experiment may have been run in batches or repeated with random
    experiment IDs. For validation we need exactly one actual result per
    scenario/config_id, because the recommendation file has one predicted
    value per config_id.

    Rule:
        - use all rows for the scenario;
        - if a config_id appears multiple times, keep the latest row by
          run_timestamp;
        - if run_timestamp is not usable, keep the last inserted/read row.
    """

    if actual.empty:
        return actual

    actual = actual.copy()
    actual["_row_order"] = np.arange(len(actual))

    if "run_timestamp" in actual.columns:
        actual["_run_timestamp_sort"] = pd.to_datetime(
            actual["run_timestamp"],
            errors="coerce",
        )
    else:
        actual["_run_timestamp_sort"] = pd.NaT

    duplicated_count = int(actual.duplicated(subset=["config_id"]).sum())

    if duplicated_count > 0:
        print(
            f"WARNING: {scenario} has repeated config_id rows "
            f"({duplicated_count} duplicate rows). "
            "Keeping the latest row per config_id for validation."
        )

    actual = (
        actual.sort_values(
            ["config_id", "_run_timestamp_sort", "_row_order"],
            ascending=[True, True, True],
        )
        .groupby("config_id", as_index=False)
        .tail(1)
        .sort_values("config_id")
        .reset_index(drop=True)
    )

    actual = actual.drop(
        columns=["_row_order", "_run_timestamp_sort"],
        errors="ignore",
    )

    return actual


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------
def load_actual_results(scenario):
    """
    Load actual experiment results for a scenario from all available rows.

    Important:
    This intentionally does NOT filter by experiment_id. The final experiment
    may have been generated in batches with random experiment IDs. Validation
    should therefore work from all available performance rows.
    """

    query = text(f"""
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
            delta_rmse_pct AS actual_delta_rmse_pct
        FROM {PERFORMANCE_TABLE}
        WHERE scenario = :scenario
    """)

    actual_raw = pd.read_sql(
        query,
        engine,
        params={"scenario": scenario},
    )

    print("\n" + "=" * 100)
    print(f"ACTUAL RESULT LOADING: {scenario.upper()}")
    print("=" * 100)
    print(f"Raw DB rows for scenario: {len(actual_raw)}")

    if not actual_raw.empty and "experiment_id" in actual_raw.columns:
        print("Rows by experiment_id:")
        print(
            actual_raw.groupby("experiment_id")
            .size()
            .sort_values(ascending=False)
            .to_string()
        )

    actual = select_latest_result_per_config(
        actual_raw,
        scenario=scenario,
    )

    print(f"Rows after keeping one per config_id: {len(actual)}")

    return actual


def load_predicted_recommendations(scenario):
    path = RECOMMENDATION_DIR / f"{scenario}_all_recommendations.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Recommendation file not found: {path}\n"
            "Run this first:\n"
            f"  python3 -m experiments.generate_final_recommendations_fast --scenario {scenario}"
        )

    predicted = pd.read_csv(path)

    # Safety: recommendations should already be unique, but keep the best
    # predicted row if duplicates exist.
    duplicated_count = int(predicted.duplicated(subset=["config_id"]).sum())

    if duplicated_count > 0:
        print(
            f"WARNING: {scenario} recommendation file has "
            f"{duplicated_count} duplicate config_id rows. "
            "Keeping the highest predicted value per config_id."
        )

        predicted = (
            predicted.sort_values(
                "predicted_delta_rmse_pct",
                ascending=False,
            )
            .groupby("config_id", as_index=False)
            .head(1)
            .sort_values("config_id")
            .reset_index(drop=True)
        )

    return predicted


# ---------------------------------------------------------------------
# Validation checks
# ---------------------------------------------------------------------
def validate_completeness(scenario, actual, predicted):
    expected_configs = len(config_generator(scenario))

    print("\n" + "=" * 100)
    print(f"COMPLETENESS CHECK: {scenario.upper()}")
    print("=" * 100)

    print(f"Expected configs: {expected_configs}")
    print(f"Actual rows after deduplication: {len(actual)}")
    print(
        "Distinct actual config IDs: "
        f"{actual['config_id'].nunique() if 'config_id' in actual.columns else 0}"
    )
    print(f"Recommendation rows: {len(predicted)}")
    print(
        "Distinct recommendation config IDs: "
        f"{predicted['config_id'].nunique()}"
    )

    required_actual_cols = [
        "rmse",
        "mae",
        "baseline_rmse",
        "delta_rmse",
        "actual_delta_rmse_pct",
    ]

    missing_actual_cols = [
        col for col in required_actual_cols
        if col not in actual.columns
    ]

    if missing_actual_cols:
        raise ValueError(
            f"Actual results are missing required columns: {missing_actual_cols}"
        )

    null_actual = actual[required_actual_cols].isna().sum()

    print("\nNull values in actual performance columns:")
    print(null_actual.to_string())

    if "predicted_delta_rmse_pct" not in predicted.columns:
        raise ValueError(
            "Recommendation file is missing predicted_delta_rmse_pct."
        )

    null_pred = int(
        predicted["predicted_delta_rmse_pct"]
        .isna()
        .sum()
    )

    print(
        "\nNull predicted_delta_rmse_pct: "
        f"{null_pred}"
    )

    actual_ids = set(actual["config_id"])
    predicted_ids = set(predicted["config_id"])
    expected_ids = set(range(expected_configs))

    missing_actual = sorted(expected_ids - actual_ids)
    missing_predicted = sorted(expected_ids - predicted_ids)
    extra_actual = sorted(actual_ids - expected_ids)
    extra_predicted = sorted(predicted_ids - expected_ids)

    print(
        "\nMissing actual config IDs: "
        f"{missing_actual[:20]}"
    )

    print(
        "Missing predicted config IDs: "
        f"{missing_predicted[:20]}"
    )

    print(
        "Extra actual config IDs: "
        f"{extra_actual[:20]}"
    )

    print(
        "Extra predicted config IDs: "
        f"{extra_predicted[:20]}"
    )

    passed = bool(
        len(actual) == expected_configs
        and actual["config_id"].nunique() == expected_configs
        and len(predicted) == expected_configs
        and predicted["config_id"].nunique() == expected_configs
        and len(missing_actual) == 0
        and len(missing_predicted) == 0
        and len(extra_actual) == 0
        and len(extra_predicted) == 0
        and int(null_actual.sum()) == 0
        and null_pred == 0
    )

    print(f"\nCompleteness passed: {passed}")

    return passed


def validate_prediction_quality(scenario, actual, predicted):
    comparison = predicted.merge(
        actual,
        on="config_id",
        how="inner",
        suffixes=("_pred", "_actual"),
    )

    if comparison.empty:
        raise ValueError(
            f"No matching predicted/actual configs for {scenario}"
        )

    y_pred = comparison[
        "predicted_delta_rmse_pct"
    ].astype(float)

    y_actual = comparison[
        "actual_delta_rmse_pct"
    ].astype(float)

    mae = np.mean(np.abs(y_actual - y_pred))
    rmse = np.sqrt(np.mean((y_actual - y_pred) ** 2))

    pearson = safe_corr(y_actual, y_pred)
    spearman = safe_corr(
        y_actual.rank(),
        y_pred.rank(),
    )

    actual_sorted = comparison.sort_values(
        "actual_delta_rmse_pct",
        ascending=False,
    ).reset_index(drop=True)

    predicted_sorted = comparison.sort_values(
        "predicted_delta_rmse_pct",
        ascending=False,
    ).reset_index(drop=True)

    actual_top_10 = set(
        actual_sorted.head(10)["config_id"]
    )

    predicted_top_10 = set(
        predicted_sorted.head(10)["config_id"]
    )

    top_10_overlap = len(
        actual_top_10 & predicted_top_10
    )

    actual_best = actual_sorted.iloc[0]
    predicted_best = predicted_sorted.iloc[0]

    predicted_best_config_id = int(
        predicted_best["config_id"]
    )

    predicted_best_actual_rank = int(
        actual_sorted.index[
            actual_sorted["config_id"] == predicted_best_config_id
        ][0]
    ) + 1

    recommendation_regret = (
        actual_best["actual_delta_rmse_pct"]
        - predicted_best["actual_delta_rmse_pct"]
    )

    print("\n" + "=" * 100)
    print(f"PREDICTION QUALITY CHECK: {scenario.upper()}")
    print("=" * 100)

    print(f"Rows compared: {len(comparison)}")
    print(f"Prediction MAE: {mae:.4f}")
    print(f"Prediction RMSE: {rmse:.4f}")
    print(f"Pearson correlation: {pearson:.4f}")
    print(f"Spearman correlation: {spearman:.4f}")

    print(f"\nTop-10 overlap: {top_10_overlap}/10")

    print("\nActual best config:")
    print(
        actual_best[
            [
                "config_id",
                "model_name_actual",
                "actual_delta_rmse_pct",
                "predicted_delta_rmse_pct",
            ]
        ].to_string()
    )

    print("\nPredicted best config:")
    print(
        predicted_best[
            [
                "config_id",
                "model_name_pred",
                "predicted_delta_rmse_pct",
                "actual_delta_rmse_pct",
            ]
        ].to_string()
    )

    print(
        "\nActual rank of predicted best config: "
        f"{predicted_best_actual_rank}"
    )

    print(
        "Recommendation regret: "
        f"{recommendation_regret:.4f} percentage points"
    )

    print("\nTop 10 predicted configs with actual values:")
    columns = [
        "config_id",
        "model_name_pred",
        "include_weather_pred",
        "include_holiday_pred",
        "include_social_pred",
        "include_meta_pred",
        "missing_strategy_pred",
        "lags",
        "rolling_windows",
        "predicted_delta_rmse_pct",
        "actual_delta_rmse_pct",
    ]

    columns = [
        c for c in columns
        if c in predicted_sorted.columns
    ]

    print(
        predicted_sorted
        .head(10)[columns]
        .to_string(index=False)
    )

    return {
        "comparison": comparison,
        "mae": mae,
        "rmse": rmse,
        "pearson": pearson,
        "spearman": spearman,
        "top_10_overlap": top_10_overlap,
        "actual_best_config": int(actual_best["config_id"]),
        "predicted_best_config": predicted_best_config_id,
        "predicted_best_actual_rank": predicted_best_actual_rank,
        "recommendation_regret": recommendation_regret,
    }


# ---------------------------------------------------------------------
# External-data usefulness
# ---------------------------------------------------------------------
def best_by_condition(df, value_col, condition):
    subset = df[condition].copy()

    if subset.empty:
        return None

    return subset.sort_values(
        value_col,
        ascending=False,
    ).iloc[0]


def validate_external_usefulness(scenario, comparison):
    print("\n" + "=" * 100)
    print(f"EXTERNAL DATA USEFULNESS CHECK: {scenario.upper()}")
    print("=" * 100)

    if scenario == SCENARIO_ELECTRICITY:
        checks = [
            (
                "weather",
                comparison["include_weather_pred"] == 0,
                comparison["include_weather_pred"] == 1,
            )
        ]

    elif scenario == SCENARIO_POKEMON:
        checks = [
            (
                "social",
                comparison["include_social_pred"] == 0,
                comparison["include_social_pred"] == 1,
            ),
            (
                "metadata",
                comparison["include_meta_pred"] == 0,
                comparison["include_meta_pred"] == 1,
            ),
        ]

    else:
        checks = []

    for name, without_condition, with_condition in checks:
        predicted_without = best_by_condition(
            comparison,
            "predicted_delta_rmse_pct",
            without_condition,
        )

        predicted_with = best_by_condition(
            comparison,
            "predicted_delta_rmse_pct",
            with_condition,
        )

        actual_without = best_by_condition(
            comparison,
            "actual_delta_rmse_pct",
            without_condition,
        )

        actual_with = best_by_condition(
            comparison,
            "actual_delta_rmse_pct",
            with_condition,
        )

        print("\n" + "-" * 100)
        print(f"{name.upper()} USEFULNESS")
        print("-" * 100)

        if predicted_without is not None and predicted_with is not None:
            predicted_gain = (
                predicted_with["predicted_delta_rmse_pct"]
                - predicted_without["predicted_delta_rmse_pct"]
            )
        else:
            predicted_gain = None

        if actual_without is not None and actual_with is not None:
            actual_gain = (
                actual_with["actual_delta_rmse_pct"]
                - actual_without["actual_delta_rmse_pct"]
            )
        else:
            actual_gain = None

        print(f"Predicted gain: {predicted_gain}")
        print(f"Actual gain:    {actual_gain}")

        if predicted_gain is not None:
            print(
                "Predicted useful? "
                f"{predicted_gain > 0}"
            )

        if actual_gain is not None:
            print(
                "Actually useful?  "
                f"{actual_gain > 0}"
            )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    print("=" * 100)
    print("FINAL THESIS VALIDATION")
    print("Using all available performance rows; no experiment_id filter.")
    print(f"Database backend: {get_database_backend()}")
    print(f"Database URL: {get_database_url()}")
    print(f"Performance table: {PERFORMANCE_TABLE}")
    print(f"Recommendation dir: {RECOMMENDATION_DIR}")
    print("=" * 100)

    all_passed = True
    summary_rows = []

    for scenario in SCENARIOS:
        actual = load_actual_results(scenario)
        predicted = load_predicted_recommendations(scenario)

        completeness_passed = validate_completeness(
            scenario,
            actual,
            predicted,
        )

        all_passed = all_passed and completeness_passed

        quality = validate_prediction_quality(
            scenario,
            actual,
            predicted,
        )

        validate_external_usefulness(
            scenario,
            quality["comparison"],
        )

        summary_rows.append({
            "scenario": scenario,
            "completeness_passed": completeness_passed,
            "mae": quality["mae"],
            "rmse": quality["rmse"],
            "pearson": quality["pearson"],
            "spearman": quality["spearman"],
            "top_10_overlap": quality["top_10_overlap"],
            "actual_best_config": quality["actual_best_config"],
            "predicted_best_config": quality["predicted_best_config"],
            "predicted_best_actual_rank": quality[
                "predicted_best_actual_rank"
            ],
            "recommendation_regret": quality[
                "recommendation_regret"
            ],
        })

    summary = pd.DataFrame(summary_rows)

    RECOMMENDATION_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RECOMMENDATION_DIR / "final_validation_summary.csv"
    summary.to_csv(output_path, index=False)

    print("\n" + "=" * 100)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 100)
    print(summary.to_string(index=False))

    print(f"\nSaved validation summary to: {output_path}")

    print("\nOverall completeness passed:", all_passed)

    if all_passed:
        print(
            "\nYou can use the results for the thesis report, "
            "but interpret recommendation quality using the metrics above."
        )
    else:
        print(
            "\nDo not write the final results yet. "
            "Some configurations are missing or invalid."
        )


if __name__ == "__main__":
    main()