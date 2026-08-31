# experiments/generate_shap_violin.py

import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from forecast_meta.config import (
    FINAL_EXPERIMENT_ID,
    META_MODEL_FILE,
    META_FEATURE_COLUMNS_FILE,
    META_SPLIT_FILE,
    OUTPUT_DIR,
)

from forecast_meta.meta_model import load_performance_data


# ---------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------

SHAP_VIOLIN_PNG = os.path.join(
    OUTPUT_DIR,
    "meta_model_shap_violin.png",
)

SHAP_VIOLIN_PDF = os.path.join(
    OUTPUT_DIR,
    "meta_model_shap_violin.pdf",
)

SHAP_MEAN_ABS_FILE = os.path.join(
    OUTPUT_DIR,
    "meta_model_shap_mean_abs.csv",
)

SHAP_VALUES_FILE = os.path.join(
    OUTPUT_DIR,
    "meta_model_shap_values_holdout.csv",
)


def main():

    print("=" * 80)
    print("SHAP analysis of final meta-model")
    print("=" * 80)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    # -----------------------------------------------------------------
    # 1. Load exactly the same final experiment rows used by meta_model.py
    # -----------------------------------------------------------------

    df = load_performance_data(
        experiment_id=FINAL_EXPERIMENT_ID
    ).reset_index(drop=True)

    print(f"Experiment ID: {FINAL_EXPERIMENT_ID}")
    print(f"Loaded experiment rows: {len(df)}")

    if len(df) == 0:
        raise ValueError(
            "No rows were loaded for the final experiment."
        )

    # -----------------------------------------------------------------
    # 2. Load the trained final meta-model
    # -----------------------------------------------------------------

    if not os.path.exists(META_MODEL_FILE):
        raise FileNotFoundError(
            f"Meta-model not found: {META_MODEL_FILE}"
        )

    meta_model = joblib.load(
        META_MODEL_FILE
    )

    print(
        f"Loaded meta-model: {META_MODEL_FILE}"
    )

    # -----------------------------------------------------------------
    # 3. Load the exact feature schema used during training
    # -----------------------------------------------------------------

    if not os.path.exists(META_FEATURE_COLUMNS_FILE):
        raise FileNotFoundError(
            "Meta-feature column file not found: "
            f"{META_FEATURE_COLUMNS_FILE}"
        )

    feature_cols = joblib.load(
        META_FEATURE_COLUMNS_FILE
    )

    print(
        f"Number of meta-features: {len(feature_cols)}"
    )

    missing_features = [
        col
        for col in feature_cols
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            "The final experiment dataset is missing "
            "meta-model features:\n"
            + "\n".join(missing_features)
        )

    # -----------------------------------------------------------------
    # 4. Reconstruct the same numeric feature matrix
    #    used by meta_model.py
    # -----------------------------------------------------------------

    X_all = df[
        feature_cols
    ].copy()

    X_all = X_all.replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0.0)

    # -----------------------------------------------------------------
    # 5. Load the SAVED split.
    #
    #    Important:
    #    Do NOT call train_test_split again.
    #    We want exactly the same 108 held-out configurations
    #    used for final thesis evaluation.
    # -----------------------------------------------------------------

    if not os.path.exists(META_SPLIT_FILE):
        raise FileNotFoundError(
            f"Meta-model split file not found: {META_SPLIT_FILE}"
        )

    split_df = pd.read_csv(
        META_SPLIT_FILE
    )

    required_split_columns = {
        "meta_row_index",
        "meta_split",
    }

    missing_split_columns = (
        required_split_columns
        - set(split_df.columns)
    )

    if missing_split_columns:
        raise ValueError(
            "The saved split file is missing columns: "
            f"{sorted(missing_split_columns)}"
        )

    test_split = (
        split_df[
            split_df["meta_split"] == "test"
        ]
        .copy()
        .sort_values("meta_row_index")
        .reset_index(drop=True)
    )

    test_indices = (
        test_split["meta_row_index"]
        .astype(int)
        .to_numpy()
    )

    if len(test_indices) == 0:
        raise ValueError(
            "No meta-test rows were found in the saved split."
        )

    if (
        test_indices.min() < 0
        or test_indices.max() >= len(df)
    ):
        raise ValueError(
            "Saved meta_row_index values are incompatible "
            "with the loaded experiment dataset."
        )

    # -----------------------------------------------------------------
    # 6. Verify scenario/config identities.
    #
    #    This protects against accidentally using a database with
    #    a different row ordering.
    # -----------------------------------------------------------------

    for identifier in [
        "scenario",
        "config_id",
    ]:

        if (
            identifier in test_split.columns
            and identifier in df.columns
        ):

            saved_values = (
                test_split[identifier]
                .reset_index(drop=True)
            )

            current_values = (
                df.iloc[test_indices][identifier]
                .reset_index(drop=True)
            )

            if identifier == "config_id":

                saved_values = pd.to_numeric(
                    saved_values
                )

                current_values = pd.to_numeric(
                    current_values
                )

            else:

                saved_values = (
                    saved_values
                    .astype(str)
                )

                current_values = (
                    current_values
                    .astype(str)
                )

            if not saved_values.equals(
                current_values
            ):
                raise ValueError(
                    "Saved meta-test identities do not match "
                    "the loaded experiment rows for column "
                    f"'{identifier}'."
                )

    # -----------------------------------------------------------------
    # 7. Select exactly the held-out meta-test configurations
    # -----------------------------------------------------------------

    X_test = (
        X_all
        .iloc[test_indices]
        .copy()
        .reset_index(drop=True)
    )

    heldout_identifiers = (
        df.iloc[test_indices][
            [
                col
                for col in [
                    "experiment_id",
                    "scenario",
                    "config_id",
                ]
                if col in df.columns
            ]
        ]
        .copy()
        .reset_index(drop=True)
    )

    print(
        f"Meta-test configurations: {len(X_test)}"
    )

    scenario_counts = (
        heldout_identifiers["scenario"]
        .value_counts()
        if "scenario" in heldout_identifiers.columns
        else None
    )

    if scenario_counts is not None:
        print("\nMeta-test rows by scenario:")
        print(
            scenario_counts.to_string()
        )

    # The final experiment contains 540 rows and uses a 20% holdout.
    if len(df) == 540 and len(X_test) != 108:
        raise ValueError(
            "Expected 108 held-out configurations for the "
            "540-row final experiment, but found "
            f"{len(X_test)}."
        )

    # -----------------------------------------------------------------
    # 8. Calculate SHAP values
    #
    #    TreeExplainer is appropriate for the XGBoost meta-model.
    # -----------------------------------------------------------------

    print("\nCalculating SHAP values...")

    explainer = shap.TreeExplainer(
        meta_model
    )

    shap_values = explainer.shap_values(
        X_test
    )

    # Compatibility with SHAP versions that may return a list.
    if isinstance(shap_values, list):

        if len(shap_values) != 1:
            raise ValueError(
                "Unexpected multi-output SHAP result."
            )

        shap_values = shap_values[0]

    shap_values = np.asarray(
        shap_values,
        dtype=float,
    )

    expected_shape = (
        len(X_test),
        len(feature_cols),
    )

    if shap_values.shape != expected_shape:
        raise ValueError(
            "Unexpected SHAP-value matrix shape. "
            f"Expected {expected_shape}, "
            f"got {shap_values.shape}."
        )

    print(
        f"SHAP matrix shape: {shap_values.shape}"
    )

    # -----------------------------------------------------------------
    # 9. Calculate mean absolute SHAP values.
    #
    #    These should reproduce the ranking used in the thesis table.
    # -----------------------------------------------------------------

    mean_abs_shap = np.mean(
        np.abs(shap_values),
        axis=0,
    )

    mean_signed_shap = np.mean(
        shap_values,
        axis=0,
    )

    shap_importance_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap,
        "mean_signed_shap": mean_signed_shap,
    })

    shap_importance_df = (
        shap_importance_df
        .sort_values(
            "mean_abs_shap",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    shap_importance_df.to_csv(
        SHAP_MEAN_ABS_FILE,
        index=False,
    )

    print("\nTop 10 mean absolute SHAP values:")
    print(
        shap_importance_df
        .head(10)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # -----------------------------------------------------------------
    # 10. Save individual held-out SHAP values.
    #
    #     This makes the figure fully reproducible.
    # -----------------------------------------------------------------

    shap_value_df = pd.DataFrame(
        shap_values,
        columns=feature_cols,
    )

    shap_value_df.columns = [
        f"shap__{col}"
        for col in shap_value_df.columns
    ]

    output_shap_df = pd.concat(
        [
            heldout_identifiers,
            shap_value_df,
        ],
        axis=1,
    )

    output_shap_df.to_csv(
        SHAP_VALUES_FILE,
        index=False,
    )

    # -----------------------------------------------------------------
    # 11. Generate SHAP VIOLIN summary plot.
    #
    #     Each horizontal distribution corresponds to one feature.
    #     Left  = negative contribution to predicted Delta RMSE %
    #     Right = positive contribution to predicted Delta RMSE %
    #
    #     max_display=10 matches the top-10 SHAP table in the thesis.
    # -----------------------------------------------------------------

    plt.close("all")

    shap.summary_plot(
        shap_values,
        X_test,
        plot_type="violin",
        max_display=10,
        show=False,
        plot_size=(11, 7),
    )

    ax = plt.gca()

    ax.set_xlabel(
        r"SHAP value "
        r"(contribution to predicted "
        r"$\Delta\mathrm{RMSE}_{\%}$)"
    )

    plt.tight_layout()

    plt.savefig(
        SHAP_VIOLIN_PNG,
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        SHAP_VIOLIN_PDF,
        bbox_inches="tight",
    )

    plt.close()

    # -----------------------------------------------------------------
    # 12. Final report
    # -----------------------------------------------------------------

    print("\nSaved:")
    print(
        f"  {SHAP_VIOLIN_PNG}"
    )
    print(
        f"  {SHAP_VIOLIN_PDF}"
    )
    print(
        f"  {SHAP_MEAN_ABS_FILE}"
    )
    print(
        f"  {SHAP_VALUES_FILE}"
    )

    print("\nSHAP analysis completed successfully.")


if __name__ == "__main__":
    main()