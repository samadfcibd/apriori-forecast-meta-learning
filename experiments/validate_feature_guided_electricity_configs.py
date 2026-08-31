# experiments/validate_feature_guided_electricity_configs.py

"""
Targeted validation of NEW electricity forecasting configurations synthesized
from the final meta-model interpretability results.

Purpose
-------
This script does NOT rerun the original 360 electricity configurations.

It evaluates four new configurations that were not present in the original
feature-engineering grid. The new combination is:

    lags = [1, 24]
    rolling_windows = []

The original electricity grid contains [1, 24] only together with a 24-hour
rolling window. The remaining choices are based on recurring patterns in the
held-out/full-grid recommendations and the SHAP/feature-importance analysis:
weather enabled, forward fill, no outlier clipping, and RF/XGBoost as the
strongest model families.

For each new candidate, the script:
1. obtains the a-priori predicted Delta RMSE % from the saved meta-model;
2. executes the real forecasting pipeline once;
3. records actual RMSE, baseline RMSE, and actual Delta RMSE %;
4. compares the new result with the best observed electricity result from the
   final experiment, held-out best config 190, and full-grid predicted-best
   config 346.

It also re-executes config 190 as a reproducibility check before interpreting
the new-candidate results.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from forecast_meta.config import (
    FINAL_EXPERIMENT_ID,
    META_TARGET_COL,
    OUTPUT_DIR,
    RANDOM_FOREST_PARAMS,
    SCENARIO_ELECTRICITY,
    XGBOOST_PARAMS,
)
from forecast_meta.etl import load_data
from forecast_meta.forecaster import evaluate_pipeline
from forecast_meta.meta_model import load_performance_data
from forecast_meta.pipeline_gen import config_generator
from forecast_meta.recommender import (
    load_meta_model,
    predict_config_improvement,
)


OUTPUT_PATH = (
    Path(OUTPUT_DIR)
    / "feature_guided_validation"
    / "electricity_synthesized_validation.csv"
)

REFERENCE_PATH = (
    Path(OUTPUT_DIR)
    / "feature_guided_validation"
    / "electricity_reference_reexecution.csv"
)

# Re-execute one known held-out configuration first to verify that the
# current environment reproduces the stored final experiment.
REEXECUTE_REFERENCE = True
REFERENCE_CONFIG_ID = 190

# Full-grid configuration that received the highest predicted score in the
# existing recommendation output.
FULL_GRID_PREDICTED_BEST_ID = 346


def make_candidate(
    candidate_id: int,
    name: str,
    model_name: str,
    include_holiday: bool,
):
    """Construct one new electricity configuration."""

    if model_name == "random_forest":
        model = RandomForestRegressor(**RANDOM_FOREST_PARAMS)
    elif model_name == "xgboost":
        model = XGBRegressor(**XGBOOST_PARAMS)
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    return {
        "id": candidate_id,
        "candidate_name": name,
        "scenario": SCENARIO_ELECTRICITY,

        # Source choices
        "include_weather": True,
        "include_holiday": include_holiday,
        "include_social": False,
        "include_meta": False,

        # Preprocessing choices
        "missing_strategy": "ffill",
        "log": False,
        "outlier": False,
        "scale": False,
        "diff24": False,

        # NEW feature-engineering combination
        "lags": [1, 24],
        "rolling_windows": [],

        # Forecasting model
        "model_name": model_name,
        "model": model,
    }


NEW_CANDIDATES = [
    make_candidate(
        candidate_id=-1,
        name="RF_weather_ffill_lag1_24_no_roll",
        model_name="random_forest",
        include_holiday=False,
    ),
    make_candidate(
        candidate_id=-2,
        name="RF_weather_weekend_ffill_lag1_24_no_roll",
        model_name="random_forest",
        include_holiday=True,
    ),
    make_candidate(
        candidate_id=-3,
        name="XGB_weather_ffill_lag1_24_no_roll",
        model_name="xgboost",
        include_holiday=False,
    ),
    make_candidate(
        candidate_id=-4,
        name="XGB_weather_weekend_ffill_lag1_24_no_roll",
        model_name="xgboost",
        include_holiday=True,
    ),
]


def feature_signature(config):
    """Signature used to confirm the feature combination is genuinely new."""
    return (
        tuple(config.get("lags", []) or []),
        tuple(config.get("rolling_windows", []) or []),
    )


def get_existing_config(configs_by_id, config_id):
    if config_id not in configs_by_id:
        raise ValueError(
            f"Existing electricity config_id={config_id} was not found."
        )
    return configs_by_id[config_id]


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("FEATURE-GUIDED NEW CONFIGURATION VALIDATION")
    print("=" * 100)

    # ------------------------------------------------------------------
    # 1. Load final electricity data and saved meta-model
    # ------------------------------------------------------------------
    df = load_data(SCENARIO_ELECTRICITY)

    meta_model, meta_columns = load_meta_model()

    existing_configs = config_generator(SCENARIO_ELECTRICITY)
    configs_by_id = {
        int(config["id"]): config
        for config in existing_configs
    }

    # ------------------------------------------------------------------
    # 2. Confirm that [1, 24] without rolling was not in original grid
    # ------------------------------------------------------------------
    existing_feature_signatures = {
        feature_signature(config)
        for config in existing_configs
    }

    new_signature = ((1, 24), ())

    if new_signature in existing_feature_signatures:
        raise RuntimeError(
            "The proposed feature combination [1, 24] with no rolling "
            "window already exists in the original grid. The validation "
            "would therefore not represent a genuinely new configuration."
        )

    print(
        "\nConfirmed: lags=[1, 24], rolling_windows=[] "
        "was NOT present in the original electricity grid."
    )

    # ------------------------------------------------------------------
    # 3. Load stored final experiment and establish benchmarks
    # ------------------------------------------------------------------
    performance_df = load_performance_data(
        experiment_id=FINAL_EXPERIMENT_ID
    )

    electricity_perf = (
        performance_df[
            performance_df["scenario"].astype(str)
            == SCENARIO_ELECTRICITY
        ]
        .copy()
    )

    if electricity_perf.empty:
        raise ValueError(
            "No electricity rows were found for the final experiment."
        )

    best_actual_delta = float(
        electricity_perf[META_TARGET_COL].max()
    )

    best_actual_rows = (
        electricity_perf[
            np.isclose(
                electricity_perf[META_TARGET_COL].astype(float),
                best_actual_delta,
                rtol=0.0,
                atol=1e-9,
            )
        ][
            [
                "config_id",
                "model_name",
                META_TARGET_COL,
                "rmse",
                "baseline_rmse",
            ]
        ]
        .sort_values("config_id")
    )

    reference_stored = (
        electricity_perf[
            electricity_perf["config_id"]
            == REFERENCE_CONFIG_ID
        ]
        .iloc[0]
    )

    full_grid_best_stored = (
        electricity_perf[
            electricity_perf["config_id"]
            == FULL_GRID_PREDICTED_BEST_ID
        ]
        .iloc[0]
    )

    print("\nStored benchmark results:")
    print(
        f"  Best observed electricity Delta RMSE %: "
        f"{best_actual_delta:.6f}"
    )
    print(
        "  Best observed config ID(s): "
        + ", ".join(
            best_actual_rows["config_id"]
            .astype(int)
            .astype(str)
            .tolist()
        )
    )
    print(
        f"  Held-out best config {REFERENCE_CONFIG_ID}: "
        f"{float(reference_stored[META_TARGET_COL]):.6f}%"
    )
    print(
        f"  Full-grid predicted-best config "
        f"{FULL_GRID_PREDICTED_BEST_ID}: "
        f"actual={float(full_grid_best_stored[META_TARGET_COL]):.6f}%"
    )

    # Also obtain the meta-model prediction for existing config 346
    full_grid_best_config = get_existing_config(
        configs_by_id,
        FULL_GRID_PREDICTED_BEST_ID,
    )

    existing_best_predicted_delta = predict_config_improvement(
        df=df,
        config=full_grid_best_config,
        meta_model=meta_model,
        meta_columns=meta_columns,
    )

    print(
        f"  Full-grid predicted-best config "
        f"{FULL_GRID_PREDICTED_BEST_ID}: "
        f"predicted={existing_best_predicted_delta:.6f}%"
    )

    # ------------------------------------------------------------------
    # 4. Reproducibility check using held-out config 190
    # ------------------------------------------------------------------
    if REEXECUTE_REFERENCE:
        reference_config = get_existing_config(
            configs_by_id,
            REFERENCE_CONFIG_ID,
        )

        reference_result = evaluate_pipeline(
            config=reference_config,
            data_df=df,
            experiment_id="feature_guided_reference_check",
        )

        reference_difference = (
            float(reference_result["delta_rmse_pct"])
            - float(reference_stored[META_TARGET_COL])
        )

        reference_export = pd.DataFrame([{
            "config_id": REFERENCE_CONFIG_ID,
            "stored_delta_rmse_pct":
                float(reference_stored[META_TARGET_COL]),
            "reexecuted_delta_rmse_pct":
                float(reference_result["delta_rmse_pct"]),
            "absolute_difference":
                abs(reference_difference),
            "stored_rmse":
                float(reference_stored["rmse"]),
            "reexecuted_rmse":
                float(reference_result["rmse"]),
        }])

        reference_export.to_csv(
            REFERENCE_PATH,
            index=False,
        )

        print("\nReference reproducibility check:")
        print(reference_export.to_string(index=False))

        if abs(reference_difference) > 1e-6:
            print(
                "\nWARNING: Config 190 did not reproduce to numerical "
                "precision. Resolve this before interpreting the new "
                "candidate results."
            )
        else:
            print(
                "\nReference check passed: config 190 reproduces the "
                "stored final result to numerical precision."
            )

    # ------------------------------------------------------------------
    # 5. Score and actually evaluate the NEW candidates
    # ------------------------------------------------------------------
    rows = []

    for candidate in NEW_CANDIDATES:
        print("\n" + "-" * 100)
        print(f"Candidate: {candidate['candidate_name']}")

        predicted_delta = predict_config_improvement(
            df=df,
            config=candidate,
            meta_model=meta_model,
            meta_columns=meta_columns,
        )

        actual_result = evaluate_pipeline(
            config=candidate,
            data_df=df,
            experiment_id="feature_guided_new_config_validation",
        )

        actual_delta = float(
            actual_result["delta_rmse_pct"]
        )

        row = {
            "candidate_id": candidate["id"],
            "candidate_name": candidate["candidate_name"],
            "model_name": candidate["model_name"],
            "include_weather":
                int(candidate["include_weather"]),
            "include_holiday":
                int(candidate["include_holiday"]),
            "missing_strategy":
                candidate["missing_strategy"],
            "scale":
                int(candidate["scale"]),
            "outlier":
                int(candidate["outlier"]),
            "lags":
                str(candidate["lags"]),
            "rolling_windows":
                str(candidate["rolling_windows"]),

            "predicted_delta_rmse_pct":
                float(predicted_delta),
            "actual_delta_rmse_pct":
                actual_delta,
            "prediction_error_abs":
                abs(float(predicted_delta) - actual_delta),

            "actual_rmse":
                float(actual_result["rmse"]),
            "baseline_rmse":
                float(actual_result["baseline_rmse"]),
            "actual_mae":
                float(actual_result["mae"]),

            "difference_vs_best_observed_pct_points":
                actual_delta - best_actual_delta,
            "difference_vs_heldout_best_190_pct_points":
                actual_delta
                - float(reference_stored[META_TARGET_COL]),
            "difference_vs_existing_predicted_best_346_pct_points":
                actual_delta
                - float(full_grid_best_stored[META_TARGET_COL]),

            # If positive, the meta-model itself predicts the new config
            # above the old full-grid predicted-best config 346.
            "predicted_difference_vs_config_346_pct_points":
                float(predicted_delta)
                - float(existing_best_predicted_delta),
        }

        rows.append(row)

        print(
            f"  Predicted Delta RMSE %: {predicted_delta:.6f}"
        )
        print(
            f"  Actual Delta RMSE %:    {actual_delta:.6f}"
        )
        print(
            f"  Actual RMSE:             "
            f"{actual_result['rmse']:.6f}"
        )
        print(
            f"  Baseline RMSE:           "
            f"{actual_result['baseline_rmse']:.6f}"
        )
        print(
            f"  Difference vs best observed: "
            f"{actual_delta - best_actual_delta:+.6f} percentage points"
        )

    results_df = (
        pd.DataFrame(rows)
        .sort_values(
            "actual_delta_rmse_pct",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    results_df.insert(
        0,
        "actual_rank_among_new_candidates",
        np.arange(1, len(results_df) + 1),
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # ------------------------------------------------------------------
    # 6. Final interpretation-ready report
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("NEW-CANDIDATE VALIDATION RESULTS")
    print("=" * 100)

    display_cols = [
        "actual_rank_among_new_candidates",
        "candidate_name",
        "predicted_delta_rmse_pct",
        "actual_delta_rmse_pct",
        "prediction_error_abs",
        "difference_vs_best_observed_pct_points",
    ]

    print(
        results_df[display_cols]
        .to_string(index=False)
    )

    best_new = results_df.iloc[0]

    print("\nInterpretation:")
    if (
        best_new["difference_vs_best_observed_pct_points"]
        > 0
    ):
        print(
            "  SUCCESS: At least one synthesized configuration "
            "outperformed the best configuration in the original "
            "electricity grid."
        )
    else:
        print(
            "  The synthesized configurations did not outperform the "
            "best original-grid configuration. They should therefore be "
            "reported as an exploratory feature-guided validation rather "
            "than as a new best pipeline."
        )

    if (
        best_new[
            "predicted_difference_vs_config_346_pct_points"
        ]
        > 0
    ):
        print(
            "  The meta-model predicted at least one new candidate above "
            "the previous full-grid predicted-best config 346."
        )
    else:
        print(
            "  The meta-model did not predict the best new candidate "
            "above the previous full-grid predicted-best config 346."
        )

    print("\nSaved:")
    print(f"  {OUTPUT_PATH}")
    if REEXECUTE_REFERENCE:
        print(f"  {REFERENCE_PATH}")

    print("=" * 100)


if __name__ == "__main__":
    main()
