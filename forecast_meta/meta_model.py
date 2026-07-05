# forecast_meta/meta_model.py

import os

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

from forecast_meta.storage import engine
from sqlalchemy import text

from forecast_meta.config import (
    OUTPUT_DIR,
    META_TARGET_COL,
    META_TEST_SIZE,
    META_XGBOOST_PARAMS,
    META_MODEL_FILE,
    META_FEATURE_COLUMNS_FILE,
    META_FEATURE_IMPORTANCE_FILE,
    PERFORMANCE_TABLE,
    META_MIN_TRAINING_ROWS_WARNING,
    RANDOM_STATE
)


def calculate_rmse(y_true, y_pred):
    """
    Version-compatible RMSE calculation.
    """
    return mean_squared_error(y_true, y_pred) ** 0.5


def load_performance_data(experiment_id=None):
    """
    Load stored experiment results from the configured performance table.
    Optionally filter by experiment_id.
    """

    if experiment_id:
        query = text(f"""
            SELECT *
            FROM {PERFORMANCE_TABLE}
            WHERE experiment_id = :experiment_id
        """)

        df = pd.read_sql(
            query,
            engine,
            params={"experiment_id": experiment_id}
        )

    else:
        query = text(f"""
            SELECT *
            FROM {PERFORMANCE_TABLE}
        """)

        df = pd.read_sql(query, engine)

    return df


def get_meta_feature_columns(df):
    """
    Select only numeric meta-model input columns.

    We intentionally use only:
        - meta_* : dataset meta-features
        - ts_*   : time-series features
        - cfg_*  : encoded configuration features

    We do NOT use text columns such as scenario, model_name, missing_strategy.
    """

    feature_cols = [
        c for c in df.columns
        if c.startswith("meta_")
        or c.startswith("ts_")
        or c.startswith("cfg_")
    ]

    return feature_cols


def train_meta_model(
    target_col=META_TARGET_COL,
    experiment_id=None,
    output_dir=OUTPUT_DIR
):
    """
    Train the meta-model.

    Target:
        delta_rmse_pct

    Interpretation:
        positive value = expected improvement over baseline
        negative value = expected worse than baseline
    """

    os.makedirs(output_dir, exist_ok=True)

    df = load_performance_data(experiment_id=experiment_id)

    print("=" * 80)
    print("Training meta-model")
    print(f"Loaded rows: {len(df)}")
    print(f"Target column: {target_col}")
    print("=" * 80)

    if len(df) < META_MIN_TRAINING_ROWS_WARNING:
        print(
            "WARNING: Very few rows. This is okay for testing, "
            "but not reliable for final thesis results."
        )

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found in performance table."
        )

    feature_cols = get_meta_feature_columns(df)

    if not feature_cols:
        raise ValueError(
            "No meta-feature columns found. Expected columns starting "
            "with meta_, ts_, or cfg_."
        )

    print(f"Number of meta-model features: {len(feature_cols)}")

    model_df = df[feature_cols + [target_col]].copy()

    # Clean invalid values
    model_df = model_df.replace([np.inf, -np.inf], np.nan)
    model_df = model_df.fillna(0.0)

    X = model_df[feature_cols]
    y = model_df[target_col].values.astype(float)

    # Current stage: random split is okay for workflow test.
    # Final thesis: use scenario/window-based split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=META_TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    meta_model = XGBRegressor(**META_XGBOOST_PARAMS)

    meta_model.fit(X_train, y_train)

    y_pred = meta_model.predict(X_test)

    rmse_meta = calculate_rmse(y_test, y_pred)
    mae_meta = mean_absolute_error(y_test, y_pred)

    if len(y_test) > 1:
        corr = np.corrcoef(y_pred, y_test)[0, 1]
    else:
        corr = np.nan

    print("-" * 80)
    print("Meta-model evaluation")
    print(f"RMSE on {target_col}: {rmse_meta:.4f}")
    print(f"MAE on {target_col}: {mae_meta:.4f}")
    print(f"Pearson correlation: {corr:.4f}")
    print("-" * 80)

    # Save model and feature columns
    model_path = META_MODEL_FILE
    columns_path = META_FEATURE_COLUMNS_FILE

    joblib.dump(meta_model, model_path)
    joblib.dump(feature_cols, columns_path)

    print("Saved:")
    print(f"  {model_path}")
    print(f"  {columns_path}")

    # Save feature importance
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": meta_model.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance_path = META_FEATURE_IMPORTANCE_FILE
    importance_df.to_csv(importance_path, index=False)

    print(f"  {importance_path}")

    print("-" * 80)
    print("Top 15 important meta-features:")
    print(importance_df.head(15).to_string(index=False))

    return meta_model, feature_cols, importance_df


if __name__ == "__main__":
    train_meta_model(target_col=META_TARGET_COL)