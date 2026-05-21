# forecast_meta/etl.py

import pandas as pd
import numpy as np

from forecast_meta.config import (
    GENERATION_FILE,
    WEATHER_FILE,
    TARGET_COL,
    DATETIME_COL,
    WEATHER_COLS,
)


def validate_dataset(df: pd.DataFrame, scenario: str) -> dict:
    """
    Basic ETL validation report.
    This is useful for thesis reproducibility and debugging.
    """
    report = {
        "scenario": scenario,
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "columns": list(df.columns),
        "missing_ratio": float(df.isna().mean().mean()) if len(df) > 0 else 0.0,
        "target_missing_ratio": float(df[TARGET_COL].isna().mean()) if TARGET_COL in df.columns else None,
    }

    if DATETIME_COL in df.columns:
        report["date_min"] = str(df[DATETIME_COL].min())
        report["date_max"] = str(df[DATETIME_COL].max())
        report["duplicate_time_ratio"] = float(df[DATETIME_COL].duplicated().mean())
    else:
        report["date_min"] = None
        report["date_max"] = None
        report["duplicate_time_ratio"] = None

    return report


def load_data(scenario: str, return_report: bool = False):
    """
    Load and preprocess raw data for the given scenario.

    Returns:
        df
        or
        df, report if return_report=True

    Standard output schema:
        - Start date
        - target
        - optional external/context features
    """

    if scenario == "pokemon":
        prices = pd.read_csv(
            "scenario_pokemon/pokemon_prices.csv",
            parse_dates=["date"]
        )

        meta = pd.read_csv("scenario_pokemon/pokemon_metadata.csv")

        df = prices.merge(meta, on="card_id", how="left")
        df = df.sort_values(["card_id", "date"])

        # Daily frequency per card
        df = (
            df.set_index("date")
              .groupby("card_id", group_keys=False)
              .apply(lambda x: x.asfreq("D").ffill())
              .reset_index()
        )

        df.rename(columns={"date": DATETIME_COL, "price": TARGET_COL}, inplace=True)

        # Time/calendar features
        df["hour"] = 0
        df["dayofweek"] = df[DATETIME_COL].dt.dayofweek
        df["month"] = df[DATETIME_COL].dt.month
        df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)

        df = df.sort_values(DATETIME_COL).reset_index(drop=True)

    elif scenario == "electricity":
        gen = pd.read_excel(GENERATION_FILE)
        weather = pd.read_excel(WEATHER_FILE)

        # Convert timestamps
        gen[DATETIME_COL] = pd.to_datetime(
            gen[DATETIME_COL],
            format="%b %d, %Y %I:%M %p",
            errors="coerce"
        )

        weather["datetime"] = pd.to_datetime(
            weather["datetime"],
            errors="coerce"
        )

        weather.rename(columns={"datetime": DATETIME_COL}, inplace=True)

        generation_cols = [
            "Biomass [MWh]",
            "Hydropower [MWh]",
            "Wind offshore [MWh]",
            "Wind onshore [MWh]",
            "Photovoltaics [MWh]",
            "Other renewable [MWh]",
            "Nuclear [MWh]",
            "Lignite [MWh]",
            "Hard coal [MWh]",
            "Fossil gas [MWh]",
            "Hydro pumped storage [MWh]",
            "Other conventional [MWh]",
        ]

        # Clean generation numeric columns
        for col in generation_cols:
            if col in gen.columns:
                gen[col] = (
                    gen[col]
                    .astype(str)
                    .str.replace(",", "", regex=False)
                    .replace("-", np.nan)
                    .replace("nan", np.nan)
                    .astype(float)
                )

        # Target: total electricity generation
        gen[TARGET_COL] = gen[generation_cols].sum(axis=1)

        # Merge generation with weather
        df = gen.merge(weather, on=DATETIME_COL, how="left")

        # Calendar features
        df["hour"] = df[DATETIME_COL].dt.hour
        df["dayofweek"] = df[DATETIME_COL].dt.dayofweek
        df["month"] = df[DATETIME_COL].dt.month
        df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)

        keep_cols = [
            DATETIME_COL,
            TARGET_COL,
            *WEATHER_COLS,
            "hour",
            "dayofweek",
            "month",
            "is_weekend",
        ]

        keep_cols = [c for c in keep_cols if c in df.columns]

        df = df[keep_cols]
        df = df.sort_values(DATETIME_COL).reset_index(drop=True)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    report = validate_dataset(df, scenario)

    print("ETL validation report:")
    for k, v in report.items():
        if k != "columns":
            print(f"  {k}: {v}")

    if return_report:
        return df, report

    return df


# Example usage:
# df_pkmn = load_data("pokemon")
# df_elec = load_data("electricity")
