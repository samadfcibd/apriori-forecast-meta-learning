# experiments/validate_preprocessing_selection.py

from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from forecast_meta.config import (
    FINAL_EXPERIMENT_ID,
    FINAL_RECOMMENDATION_DIR,
    META_SPLIT_FILE,
    OUTPUT_DIR,
    PERFORMANCE_TABLE,
    SCENARIO_ELECTRICITY,
    SCENARIO_POKEMON,
)
from forecast_meta.pipeline_gen import config_generator
from forecast_meta.storage import engine


SCENARIOS = [
    SCENARIO_ELECTRICITY,
    SCENARIO_POKEMON,
]

VALIDATION_DIR = Path(OUTPUT_DIR) / "preprocessing_validation"
DETAIL_FILE = VALIDATION_DIR / "preprocessing_validation_detail.csv"
SUMMARY_FILE = VALIDATION_DIR / "preprocessing_validation_summary.csv"
CANDIDATE_FILE = VALIDATION_DIR / "preprocessing_validation_candidates.csv"

# Numerical tolerance for treating two actual scores as equal.
ZERO_REGRET_TOL = 1e-9
WITHIN_ONE_PP = 1.0


# ---------------------------------------------------------------------
# Canonical configuration descriptors
# ---------------------------------------------------------------------

def build_config_table(scenario: str) -> pd.DataFrame:
    """
    Reconstruct the exact configuration dimensions from config_generator().

    The matched context fixes:
        - scenario
        - input/source choices
        - exact lag set
        - exact rolling-window set
        - forecasting model

    Only preprocessing choices are allowed to vary.
    """
    rows = []

    for config in config_generator(scenario):
        rows.append({
            "scenario": str(config["scenario"]),
            "config_id": int(config["id"]),
            "include_weather": int(bool(config.get("include_weather", False))),
            "include_holiday": int(bool(config.get("include_holiday", False))),
            "include_social": int(bool(config.get("include_social", False))),
            "include_meta": int(bool(config.get("include_meta", False))),
            "model_name": str(config["model_name"]),
            "lags_key": str(tuple(config.get("lags", []) or [])),
            "rolling_key": str(tuple(config.get("rolling_windows", []) or [])),
            "missing_strategy": str(config.get("missing_strategy", "none")),
            "scale": int(bool(config.get("scale", False))),
            "outlier": int(bool(config.get("outlier", False))),
            "log": int(bool(config.get("log", False))),
            "diff24": int(bool(config.get("diff24", False))),
        })

    df = pd.DataFrame(rows)

    if df["config_id"].duplicated().any():
        raise ValueError(
            f"Duplicate config IDs reconstructed for scenario '{scenario}'."
        )

    return df


def preprocessing_label(row: pd.Series) -> str:
    parts = [f"missing={row['missing_strategy']}"]

    if int(row["outlier"]) == 1:
        parts.append("outlier")
    if int(row["scale"]) == 1:
        parts.append("scale")
    if int(row["log"]) == 1:
        parts.append("log")
    if int(row["diff24"]) == 1:
        parts.append("diff24")

    return "+".join(parts)


# ---------------------------------------------------------------------
# Load final experiment artefacts
# ---------------------------------------------------------------------

def load_actual_results() -> pd.DataFrame:
    query = text(
        f"""
        SELECT
            experiment_id,
            scenario,
            config_id,
            delta_rmse_pct
        FROM {PERFORMANCE_TABLE}
        WHERE experiment_id = :experiment_id
        ORDER BY scenario, config_id
        """
    )

    actual = pd.read_sql(
        query,
        engine,
        params={"experiment_id": FINAL_EXPERIMENT_ID},
    )

    if actual.empty:
        raise ValueError(
            "No final experiment rows were found for "
            f"FINAL_EXPERIMENT_ID='{FINAL_EXPERIMENT_ID}'."
        )

    actual["scenario"] = actual["scenario"].astype(str).str.lower()
    actual["config_id"] = pd.to_numeric(
        actual["config_id"], errors="raise"
    ).astype(int)
    actual["actual_delta_rmse_pct"] = pd.to_numeric(
        actual["delta_rmse_pct"], errors="raise"
    ).astype(float)
    actual = actual.drop(columns=["delta_rmse_pct"])

    dup = actual.duplicated(subset=["scenario", "config_id"], keep=False)
    if dup.any():
        raise ValueError(
            "Duplicate scenario/config_id rows found in the final experiment.\n"
            + actual.loc[dup, ["scenario", "config_id"]]
            .head(30)
            .to_string(index=False)
        )

    return actual


def load_meta_split() -> pd.DataFrame:
    path = Path(META_SPLIT_FILE)

    if not path.exists():
        raise FileNotFoundError(
            f"Official meta-model split not found: {path}\n"
            "Run the final meta-model training first."
        )

    split_df = pd.read_csv(path)

    required = {
        "experiment_id",
        "scenario",
        "config_id",
        "meta_split",
    }
    missing = required - set(split_df.columns)
    if missing:
        raise ValueError(
            f"Meta-model split is missing columns: {sorted(missing)}"
        )

    split_df = split_df[
        split_df["experiment_id"].astype(str) == str(FINAL_EXPERIMENT_ID)
    ].copy()

    if split_df.empty:
        raise ValueError(
            "No split rows found for "
            f"FINAL_EXPERIMENT_ID='{FINAL_EXPERIMENT_ID}'."
        )

    split_df["scenario"] = split_df["scenario"].astype(str).str.lower()
    split_df["meta_split"] = split_df["meta_split"].astype(str).str.lower()
    split_df["config_id"] = pd.to_numeric(
        split_df["config_id"], errors="raise"
    ).astype(int)

    dup = split_df.duplicated(subset=["scenario", "config_id"], keep=False)
    if dup.any():
        raise ValueError(
            "Duplicate scenario/config_id rows found in the meta-model split."
        )

    return split_df


def load_recommendations(scenario: str) -> pd.DataFrame:
    path = Path(FINAL_RECOMMENDATION_DIR) / f"{scenario}_all_recommendations.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Recommendation file not found: {path}\n"
            "Run generate_final_recommendations_fast for this scenario first."
        )

    rec = pd.read_csv(path)

    required = {
        "config_id",
        "predicted_delta_rmse_pct",
    }
    missing = required - set(rec.columns)
    if missing:
        raise ValueError(
            f"Recommendation file is missing columns: {sorted(missing)}"
        )

    rec["config_id"] = pd.to_numeric(
        rec["config_id"], errors="raise"
    ).astype(int)
    rec["predicted_delta_rmse_pct"] = pd.to_numeric(
        rec["predicted_delta_rmse_pct"], errors="raise"
    ).astype(float)
    rec["scenario"] = scenario

    if rec["config_id"].duplicated().any():
        raise ValueError(
            f"Duplicate config IDs in recommendation file for '{scenario}'."
        )

    expected_ids = {
        int(config["id"])
        for config in config_generator(scenario)
    }
    found_ids = set(rec["config_id"].tolist())

    if found_ids != expected_ids:
        missing_ids = sorted(expected_ids - found_ids)
        extra_ids = sorted(found_ids - expected_ids)
        raise ValueError(
            f"Recommendation file for '{scenario}' does not cover the exact "
            "configuration grid.\n"
            f"Missing IDs: {missing_ids[:30]}\n"
            f"Extra IDs: {extra_ids[:30]}"
        )

    return rec[[
        "scenario",
        "config_id",
        "predicted_delta_rmse_pct",
    ]]


# ---------------------------------------------------------------------
# Build held-out matched preprocessing candidates
# ---------------------------------------------------------------------

def build_candidates() -> pd.DataFrame:
    actual = load_actual_results()
    split_df = load_meta_split()

    frames = []

    for scenario in SCENARIOS:
        config_df = build_config_table(scenario)
        rec_df = load_recommendations(scenario)

        scenario_actual = actual[
            actual["scenario"] == scenario
        ][[
            "scenario",
            "config_id",
            "actual_delta_rmse_pct",
        ]].copy()

        scenario_split = split_df[
            split_df["scenario"] == scenario
        ][[
            "scenario",
            "config_id",
            "meta_split",
        ]].copy()

        expected_n = len(config_df)

        if len(scenario_actual) != expected_n:
            raise ValueError(
                f"{scenario}: expected {expected_n} actual rows, "
                f"found {len(scenario_actual)}."
            )

        if len(scenario_split) != expected_n:
            raise ValueError(
                f"{scenario}: expected {expected_n} split rows, "
                f"found {len(scenario_split)}."
            )

        merged = (
            config_df
            .merge(
                rec_df,
                on=["scenario", "config_id"],
                how="inner",
                validate="one_to_one",
            )
            .merge(
                scenario_actual,
                on=["scenario", "config_id"],
                how="inner",
                validate="one_to_one",
            )
            .merge(
                scenario_split,
                on=["scenario", "config_id"],
                how="inner",
                validate="one_to_one",
            )
        )

        if len(merged) != expected_n:
            raise ValueError(
                f"{scenario}: merge produced {len(merged)} rows; "
                f"expected {expected_n}."
            )

        merged["preprocessing"] = merged.apply(
            preprocessing_label,
            axis=1,
        )

        frames.append(merged)

    candidates = pd.concat(frames, ignore_index=True)

    # Critical validity restriction: only official unseen meta-test configs.
    candidates = candidates[
        candidates["meta_split"] == "test"
    ].copy()

    if candidates.empty:
        raise ValueError("No official held-out meta-test configurations found.")

    return candidates.reset_index(drop=True)


# ---------------------------------------------------------------------
# Matched preprocessing analysis
# ---------------------------------------------------------------------

def validate_preprocessing_selection(candidates: pd.DataFrame):
    # Every grouping dimension below is held constant. Only preprocessing
    # (missing strategy / outlier / scaling / log / differencing) may vary.
    context_cols = [
        "scenario",
        "include_weather",
        "include_holiday",
        "include_social",
        "include_meta",
        "model_name",
        "lags_key",
        "rolling_key",
    ]

    detail_rows = []

    for context_values, group in candidates.groupby(
        context_cols,
        dropna=False,
        sort=True,
    ):
        group = group.copy()

        # Require at least two distinct held-out preprocessing alternatives.
        if group["preprocessing"].nunique() < 2:
            continue

        # Defensive check: one row per preprocessing alternative in a context.
        if group["preprocessing"].duplicated().any():
            raise ValueError(
                "A matched context contains duplicate preprocessing labels.\n"
                + group[["scenario", "config_id", "preprocessing"]]
                .to_string(index=False)
            )

        predicted_max = float(group["predicted_delta_rmse_pct"].max())
        actual_max = float(group["actual_delta_rmse_pct"].max())

        predicted_top = group[
            np.isclose(
                group["predicted_delta_rmse_pct"].to_numpy(dtype=float),
                predicted_max,
                rtol=0.0,
                atol=ZERO_REGRET_TOL,
            )
        ].copy()

        actual_top = group[
            np.isclose(
                group["actual_delta_rmse_pct"].to_numpy(dtype=float),
                actual_max,
                rtol=0.0,
                atol=ZERO_REGRET_TOL,
            )
        ].copy()

        # Deterministic tie break for reporting only.
        predicted_selected = predicted_top.sort_values("config_id").iloc[0]
        actual_selected = actual_top.sort_values("config_id").iloc[0]

        selected_actual = float(
            predicted_selected["actual_delta_rmse_pct"]
        )

        regret = max(0.0, actual_max - selected_actual)

        # Rank 1 also covers an actual-performance tie for best.
        selected_actual_rank = (
            int(
                np.sum(
                    group["actual_delta_rmse_pct"].to_numpy(dtype=float)
                    > selected_actual + ZERO_REGRET_TOL
                )
            )
            + 1
        )

        row = {
            col: value
            for col, value in zip(context_cols, context_values)
        }

        row.update({
            "n_heldout_preprocessing_alternatives": int(len(group)),
            "predicted_best_config_id": int(predicted_selected["config_id"]),
            "predicted_best_preprocessing": predicted_selected["preprocessing"],
            "predicted_best_predicted_delta_rmse_pct": float(
                predicted_selected["predicted_delta_rmse_pct"]
            ),
            "predicted_best_actual_delta_rmse_pct": selected_actual,
            "actual_best_config_id": int(actual_selected["config_id"]),
            "actual_best_preprocessing": actual_selected["preprocessing"],
            "actual_best_delta_rmse_pct": actual_max,
            "preprocessing_regret_pp": float(regret),
            "zero_regret": bool(regret <= ZERO_REGRET_TOL),
            "within_1pp": bool(regret <= WITHIN_ONE_PP + ZERO_REGRET_TOL),
            "predicted_best_actual_rank": int(selected_actual_rank),
            "predicted_top_tie_count": int(len(predicted_top)),
            "actual_best_tie_count": int(len(actual_top)),
            "heldout_preprocessing_options": " | ".join(
                group.sort_values("config_id")["preprocessing"].tolist()
            ),
            "heldout_config_ids": " | ".join(
                str(x)
                for x in group.sort_values("config_id")["config_id"].tolist()
            ),
        })

        detail_rows.append(row)

    detail = pd.DataFrame(detail_rows)

    if detail.empty:
        raise ValueError(
            "No held-out matched contexts with at least two preprocessing "
            "alternatives were found."
        )

    def summarize(df: pd.DataFrame, scenario_label: str) -> dict:
        return {
            "scenario": scenario_label,
            "matched_contexts": int(len(df)),
            "zero_regret_count": int(df["zero_regret"].sum()),
            "zero_regret_rate": float(df["zero_regret"].mean()),
            "mean_regret_pp": float(df["preprocessing_regret_pp"].mean()),
            "median_regret_pp": float(df["preprocessing_regret_pp"].median()),
            "max_regret_pp": float(df["preprocessing_regret_pp"].max()),
            "within_1pp_count": int(df["within_1pp"].sum()),
            "within_1pp_rate": float(df["within_1pp"].mean()),
            "contexts_with_predicted_ties": int(
                (df["predicted_top_tie_count"] > 1).sum()
            ),
            "contexts_with_actual_best_ties": int(
                (df["actual_best_tie_count"] > 1).sum()
            ),
        }

    summary_rows = []

    for scenario in SCENARIOS:
        scenario_detail = detail[detail["scenario"] == scenario]
        if not scenario_detail.empty:
            summary_rows.append(summarize(scenario_detail, scenario))

    summary_rows.append(summarize(detail, "overall"))
    summary = pd.DataFrame(summary_rows)

    return detail, summary


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    candidates = build_candidates()
    detail, summary = validate_preprocessing_selection(candidates)

    candidates.to_csv(CANDIDATE_FILE, index=False)
    detail.to_csv(DETAIL_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)

    print("=" * 100)
    print("HELD-OUT PREPROCESSING-SELECTION VALIDATION")
    print("=" * 100)
    print(f"Final experiment: {FINAL_EXPERIMENT_ID}")
    print(f"Official held-out rows: {len(candidates)}")
    print()

    heldout_counts = (
        candidates.groupby("scenario")
        .size()
        .rename("heldout_rows")
        .reset_index()
    )
    print("Official held-out rows by scenario:")
    print(heldout_counts.to_string(index=False))
    print()

    display = summary.copy()
    display["zero_regret_rate"] = (
        100.0 * display["zero_regret_rate"]
    )
    display["within_1pp_rate"] = (
        100.0 * display["within_1pp_rate"]
    )

    print("Matched preprocessing summary:")
    print(
        display[[
            "scenario",
            "matched_contexts",
            "zero_regret_count",
            "zero_regret_rate",
            "mean_regret_pp",
            "median_regret_pp",
            "max_regret_pp",
            "within_1pp_count",
            "within_1pp_rate",
            "contexts_with_predicted_ties",
            "contexts_with_actual_best_ties",
        ]].to_string(
            index=False,
            formatters={
                "zero_regret_rate": lambda x: f"{x:.1f}%",
                "within_1pp_rate": lambda x: f"{x:.1f}%",
                "mean_regret_pp": lambda x: f"{x:.6f}",
                "median_regret_pp": lambda x: f"{x:.6f}",
                "max_regret_pp": lambda x: f"{x:.6f}",
            },
        )
    )

    print()
    print("Saved:")
    print(f"  {CANDIDATE_FILE}")
    print(f"  {DETAIL_FILE}")
    print(f"  {SUMMARY_FILE}")
    print()
    print(
        "Important: this is a matched held-out diagnostic. The original "
        "meta-test split was configuration-level, so a context is included "
        "only when at least two of its preprocessing alternatives happened "
        "to be held out. It is not a causal effect estimate."
    )


if __name__ == "__main__":
    main()
