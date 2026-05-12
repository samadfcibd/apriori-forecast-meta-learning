# forecast_meta/etl.py

import pandas as pd
import numpy as np

def load_data(scenario):
    """
    Load and preprocess raw data for the given scenario.
    Returns a DataFrame with a 'target' column (and any features).
    """
    if scenario == "pokemon":
        prices = pd.read_csv("scenario_pokemon/pokemon_prices.csv", parse_dates=["date"])
        meta   = pd.read_csv("scenario_pokemon/pokemon_metadata.csv")
        # Merge price and metadata on card_id
        df = prices.merge(meta, on="card_id", how="left")
        df = df.sort_values("date")
        # Ensure a daily frequency for each card (forward fill missing days)
        df = df.set_index("date").groupby("card_id") \
                .apply(lambda x: x.asfreq("D").ffill()) \
                .reset_index()
        df.rename(columns={"price": "target"}, inplace=True)
        return df

    elif scenario == "electricity":
        gen = pd.read_excel(
        "data/raw/generation_01Apr26_04May26_Hour.xlsx"
        )

        weather = pd.read_excel(
            "data/raw/weather_DE_Apr_May_2026.xlsx"
        )

        # datetime conversion
        gen["Start date"] = pd.to_datetime(gen["Start date"], format="%b %d, %Y %I:%M %p")
        weather["datetime"] = pd.to_datetime(weather["datetime"])

        # rename weather datetime
        weather.rename(columns={"datetime": "Start date"}, inplace=True)

        # generation columns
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
            "Other conventional [MWh]"
        ]

        # remove commas
        for col in generation_cols:
            gen[col] = (
                gen[col]
                .astype(str)
                .str.replace(",", "")
                .replace("-", np.nan)
                .astype(float)
            )

        # target
        gen["target"] = gen[generation_cols].sum(axis=1)

        # merge
        df = gen.merge(weather, on="Start date", how="left")

        # datetime features
        df["hour"] = df["Start date"].dt.hour
        df["dayofweek"] = df["Start date"].dt.dayofweek
        df["month"] = df["Start date"].dt.month

        # keep useful columns
        keep_cols = [
            "Start date",
            "target",
            "temperature_2m",
            "windspeed_10m",
            "cloudcover",
            "shortwave_radiation",
            "hour",
            "dayofweek",
            "month"
        ]

        df = df[keep_cols]

        df = df.sort_values("Start date")

        return df

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

# Example usage:
# df_pkmn = load_data("pokemon")
# df_elec = load_data("electricity")
