# forecast_meta/meta_model.py

import os

import joblib
import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sqlalchemy import text
from xgboost import XGBRegressor

from forecast_meta.config import (
    META_FEATURE_COLUMNS_FILE,
    META_FEATURE_IMPORTANCE_FILE,
    META_HOLDOUT_PREDICTIONS_FILE,
    META_MIN_TRAINING_ROWS_WARNING,
    META_MODEL_FILE,
    META_SPLIT_FILE,
    META_TARGET_COL,
    META_TEST_SIZE,
    META_XGBOOST_PARAMS,
    OUTPUT_DIR,
    PERFORMANCE_TABLE,
    RANDOM_STATE,
    FINAL_EXPERIMENT_ID
)
from forecast_meta.storage import engine


def calculate_rmse(y_true, y_pred) -> float:
    """Version-compatible RMSE calculation."""
    return mean_squared_error(y_true, y_pred) ** 0.5


def load_performance_data(experiment_id=None) -> pd.DataFrame:
    """Load experiment rows in deterministic order."""

    if experiment_id:
        query = text(
            f"""
            SELECT *
            FROM {PERFORMANCE_TABLE}
            WHERE experiment_id = :experiment_id
            ORDER BY scenario, config_id
            """
        )

        return pd.read_sql(
            query,
            engine,
            params={
                "experiment_id": experiment_id
            },
        )

    query = text(
        f"""
        SELECT *
        FROM {PERFORMANCE_TABLE}
        ORDER BY experiment_id, scenario, config_id
        """
    )

    return pd.read_sql(
        query,
        engine,
    )


def get_meta_feature_columns(df: pd.DataFrame):
    """Select valid meta-model feature columns."""

    excluded_columns = {
        "meta_row_index",
        "meta_split",
    }

    return [
        col
        for col in df.columns
        if (
            (
                col.startswith("meta_")
                or col.startswith("ts_")
                or col.startswith("cfg_")
            )
            and col not in excluded_columns
        )
    ]


def _safe_spearman(y_true, y_pred) -> float:
    """Calculate Spearman correlation safely."""
    if len(y_true) <= 1:
        return np.nan

    result = spearmanr(y_pred, y_true)
    statistic = getattr(result, "statistic", result[0])

    return float(statistic)


def make_meta_train_test_indices(
    df: pd.DataFrame,
    test_size=META_TEST_SIZE,
    random_state=RANDOM_STATE,
):
    """
    Create the canonical meta-model split.

    The hold-out set is stratified by scenario so that both scenarios
    are represented proportionally.
    """
    row_indices = np.arange(len(df))

    stratify = None

    if (
        "scenario" in df.columns
        and df["scenario"].nunique() > 1
    ):
        stratify = df["scenario"]

    train_indices, test_indices = train_test_split(
        row_indices,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    return train_indices, test_indices


def train_meta_model(
    target_col=META_TARGET_COL,
    experiment_id=None,
    output_dir=OUTPUT_DIR
):
    """
    Train and evaluate the XGBoost meta-model.

    Meta-training and meta-test row identities are saved so that final
    recommendation validation can be restricted to held-out configs.
    """
    os.makedirs(output_dir, exist_ok=True)

    for path in [
        META_MODEL_FILE,
        META_FEATURE_COLUMNS_FILE,
        META_FEATURE_IMPORTANCE_FILE,
        META_SPLIT_FILE,
        META_HOLDOUT_PREDICTIONS_FILE,
    ]:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    df = load_performance_data(
        experiment_id=experiment_id
    ).reset_index(drop=True)

    required_identifier_cols = {
        "scenario",
        "config_id",
    }

    if required_identifier_cols.issubset(df.columns):

        duplicate_mask = df.duplicated(
            subset=[
                "scenario",
                "config_id",
            ],
            keep=False,
        )

        if duplicate_mask.any():

            duplicate_rows = (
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
                "in the meta-model training dataset.\n"
                f"{duplicate_rows.head(30).to_string(index=False)}"
            )

    print("=" * 80)
    print("Training meta-model")
    print(f"Loaded rows: {len(df)}")
    print(f"Target column: {target_col}")
    print("=" * 80)

    if len(df) < META_MIN_TRAINING_ROWS_WARNING:
        print(
            "WARNING: Very few rows. This may be adequate for "
            "workflow testing but not for final thesis conclusions."
        )

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' was not found "
            "in the performance table."
        )

    feature_cols = get_meta_feature_columns(df)

    if not feature_cols:
        raise ValueError(
            "No meta-feature columns were found. Expected "
            "columns beginning with meta_, ts_, or cfg_."
        )

    print(f"Number of meta-model features: {len(feature_cols)}")

    model_df = df[
        feature_cols + [target_col]
    ].copy()

    model_df = model_df.replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0.0)

    X = model_df[feature_cols]
    y = model_df[target_col].to_numpy(dtype=float)

    train_indices, test_indices = make_meta_train_test_indices(
        df=df,
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    meta_model = XGBRegressor(**META_XGBOOST_PARAMS)
    meta_model.fit(X_train, y_train)

    y_pred = meta_model.predict(X_test)

    rmse_meta = calculate_rmse(y_test, y_pred)
    mae_meta = mean_absolute_error(y_test, y_pred)

    if len(y_test) > 1:
        pearson_corr = np.corrcoef(y_pred, y_test)[0, 1]
        spearman_corr = _safe_spearman(y_test, y_pred)
    else:
        pearson_corr = np.nan
        spearman_corr = np.nan

    print("-" * 80)
    print("Meta-model evaluation")
    print(f"RMSE on {target_col}: {rmse_meta:.4f}")
    print(f"MAE on {target_col}: {mae_meta:.4f}")
    print(f"Pearson correlation: {pearson_corr:.4f}")
    print(f"Spearman correlation: {spearman_corr:.4f}")
    print("-" * 80)

    # Save split identities.
    identifier_cols = [
        col
        for col in [
            "experiment_id",
            "scenario",
            "config_id",
        ]
        if col in df.columns
    ]

    split_df = df[identifier_cols].copy()
    split_df.insert(
        0,
        "meta_row_index",
        np.arange(len(df)),
    )
    split_df["meta_split"] = "train"
    split_df.loc[test_indices, "meta_split"] = "test"
    split_df.to_csv(META_SPLIT_FILE, index=False)

    holdout_df = (
        df.iloc[test_indices][identifier_cols]
        .copy()
        .reset_index(drop=True)
    )
    holdout_df.insert(
        0,
        "meta_row_index",
        test_indices,
    )
    holdout_df["actual_delta_rmse_pct"] = y_test
    holdout_df["predicted_delta_rmse_pct"] = y_pred
    holdout_df.to_csv(
        META_HOLDOUT_PREDICTIONS_FILE,
        index=False,
    )

    # Save model and feature schema.
    joblib.dump(meta_model, META_MODEL_FILE)
    joblib.dump(
        feature_cols,
        META_FEATURE_COLUMNS_FILE,
    )

    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": meta_model.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False,
    )
    importance_df.to_csv(
        META_FEATURE_IMPORTANCE_FILE,
        index=False,
    )

    print("Saved:")
    print(f"  {META_MODEL_FILE}")
    print(f"  {META_FEATURE_COLUMNS_FILE}")
    print(f"  {META_FEATURE_IMPORTANCE_FILE}")
    print(f"  {META_SPLIT_FILE}")
    print(f"  {META_HOLDOUT_PREDICTIONS_FILE}")

    print("-" * 80)
    print("Top 15 important meta-features:")
    print(
        importance_df.head(15).to_string(index=False)
    )

    return meta_model, feature_cols, importance_df


if __name__ == "__main__":
    train_meta_model(
        target_col=META_TARGET_COL,
        experiment_id=FINAL_EXPERIMENT_ID,
    )