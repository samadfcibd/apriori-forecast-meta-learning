from pathlib import Path

import numpy as np
import pandas as pd

from forecast_meta.pipeline_gen import config_generator
from forecast_meta.storage import engine


EXPERIMENT_ID = "thesis_final_20260629"

SCENARIOS = ["electricity", "pokemon"]

RECOMMENDATION_DIR = Path("outputs/final_recommendations")


def safe_corr(a, b):
    a = pd.Series(a).astype(float)
    b = pd.Series(b).astype(float)

    if len(a) < 2:
        return np.nan

    if a.std() == 0 or b.std() == 0:
        return np.nan

    return a.corr(b)


def load_actual_results(scenario):
    query = f"""
    SELECT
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
    FROM performance
    WHERE experiment_id = '{EXPERIMENT_ID}'
    AND scenario = '{scenario}'
    """

    actual = pd.read_sql(query, engine)

    return actual


def load_predicted_recommendations(scenario):
    path = (
        RECOMMENDATION_DIR
        / f"{scenario}_all_recommendations.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Recommendation file not found: {path}"
        )

    predicted = pd.read_csv(path)

    return predicted


def validate_completeness(scenario, actual, predicted):
    expected_configs = len(config_generator(scenario))

    print("\n" + "=" * 100)
    print(f"COMPLETENESS CHECK: {scenario.upper()}")
    print("=" * 100)

    print(f"Expected configs: {expected_configs}")
    print(f"Actual DB rows: {len(actual)}")
    print(
        "Distinct actual config IDs: "
        f"{actual['config_id'].nunique()}"
    )
    print(f"Recommendation rows: {len(predicted)}")
    print(
        "Distinct recommendation config IDs: "
        f"{predicted['config_id'].nunique()}"
    )

    null_actual = actual[
        [
            "rmse",
            "mae",
            "baseline_rmse",
            "delta_rmse",
            "actual_delta_rmse_pct",
        ]
    ].isna().sum()

    print("\nNull values in actual performance columns:")
    print(null_actual.to_string())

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

    print(
        "\nMissing actual config IDs: "
        f"{missing_actual[:20]}"
    )

    print(
        "Missing predicted config IDs: "
        f"{missing_predicted[:20]}"
    )

    passed = bool(
        len(actual) == expected_configs
        and actual["config_id"].nunique() == expected_configs
        and len(predicted) == expected_configs
        and predicted["config_id"].nunique() == expected_configs
        and len(missing_actual) == 0
        and len(missing_predicted) == 0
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
        suffixes=("_pred", "_actual")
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
        y_pred.rank()
    )

    actual_sorted = comparison.sort_values(
        "actual_delta_rmse_pct",
        ascending=False
    ).reset_index(drop=True)

    predicted_sorted = comparison.sort_values(
        "predicted_delta_rmse_pct",
        ascending=False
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
            actual_sorted["config_id"]
            == predicted_best_config_id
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


def best_by_condition(df, value_col, condition):
    subset = df[condition].copy()

    if subset.empty:
        return None

    return subset.sort_values(
        value_col,
        ascending=False
    ).iloc[0]


def validate_external_usefulness(scenario, comparison):
    print("\n" + "=" * 100)
    print(f"EXTERNAL DATA USEFULNESS CHECK: {scenario.upper()}")
    print("=" * 100)

    if scenario == "electricity":
        checks = [
            (
                "weather",
                comparison["include_weather_pred"] == 0,
                comparison["include_weather_pred"] == 1,
            )
        ]

    elif scenario == "pokemon":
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
            without_condition
        )

        predicted_with = best_by_condition(
            comparison,
            "predicted_delta_rmse_pct",
            with_condition
        )

        actual_without = best_by_condition(
            comparison,
            "actual_delta_rmse_pct",
            without_condition
        )

        actual_with = best_by_condition(
            comparison,
            "actual_delta_rmse_pct",
            with_condition
        )

        print("\n" + "-" * 100)
        print(f"{name.upper()} USEFULNESS")
        print("-" * 100)

        if (
            predicted_without is not None
            and predicted_with is not None
        ):
            predicted_gain = (
                predicted_with["predicted_delta_rmse_pct"]
                - predicted_without["predicted_delta_rmse_pct"]
            )
        else:
            predicted_gain = None

        if (
            actual_without is not None
            and actual_with is not None
        ):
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


def main():
    all_passed = True
    summary_rows = []

    for scenario in SCENARIOS:
        actual = load_actual_results(scenario)
        predicted = load_predicted_recommendations(scenario)

        completeness_passed = validate_completeness(
            scenario,
            actual,
            predicted
        )

        all_passed = all_passed and completeness_passed

        quality = validate_prediction_quality(
            scenario,
            actual,
            predicted
        )

        validate_external_usefulness(
            scenario,
            quality["comparison"]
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
            "predicted_best_actual_rank": (
                quality["predicted_best_actual_rank"]
            ),
            "recommendation_regret": (
                quality["recommendation_regret"]
            ),
        })

    summary = pd.DataFrame(summary_rows)

    output_path = (
        "outputs/final_recommendations/"
        "final_validation_summary.csv"
    )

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