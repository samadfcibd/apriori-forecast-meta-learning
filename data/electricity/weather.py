import requests
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
LATITUDE = 52.52
LONGITUDE = 13.41

START_DATE = "2025-05-01"
END_DATE = "2026-04-30"

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

OUTPUT_FILE = (
    "weather_berlin_2025-05-01_2026-04-30.xlsx"
)


# ---------------------------------------------------------------------
# API request
# ---------------------------------------------------------------------
params = {
    "latitude": LATITUDE,
    "longitude": LONGITUDE,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "hourly": (
        "temperature_2m,"
        "wind_speed_10m,"
        "cloud_cover,"
        "shortwave_radiation"
    ),
    "timezone": "Europe/Berlin",

    # Set units explicitly for reproducibility.
    "temperature_unit": "celsius",
    "wind_speed_unit": "kmh",
}

response = requests.get(
    BASE_URL,
    params=params,
    timeout=60,
)

response.raise_for_status()

data = response.json()

if "hourly" not in data:
    raise ValueError(
        "Open-Meteo response does not contain hourly data. "
        f"Response: {data}"
    )


# ---------------------------------------------------------------------
# Convert the response to a dataframe
# ---------------------------------------------------------------------
df_weather = pd.DataFrame(
    data["hourly"]
)

required_api_columns = {
    "time",
    "temperature_2m",
    "wind_speed_10m",
    "cloud_cover",
    "shortwave_radiation",
}

missing_columns = (
    required_api_columns
    - set(df_weather.columns)
)

if missing_columns:
    raise ValueError(
        "The Open-Meteo response is missing expected columns: "
        f"{sorted(missing_columns)}. "
        f"Available columns: {list(df_weather.columns)}"
    )


# ---------------------------------------------------------------------
# Rename columns to the internal project schema
# ---------------------------------------------------------------------
df_weather = df_weather.rename(
    columns={
        "time": "datetime",

        # Keep these internal names because they are currently used
        # in forecast_meta/config.py and forecast_meta/etl.py.
        "wind_speed_10m": "windspeed_10m",
        "cloud_cover": "cloudcover",
    }
)

df_weather["datetime"] = pd.to_datetime(
    df_weather["datetime"],
    errors="coerce"
)

df_weather = df_weather.dropna(
    subset=["datetime"]
).copy()

df_weather = df_weather.sort_values(
    "datetime"
).reset_index(drop=True)


# ---------------------------------------------------------------------
# Timestamp validation
# ---------------------------------------------------------------------
duplicate_count = int(
    df_weather["datetime"].duplicated().sum()
)

if duplicate_count > 0:
    raise ValueError(
        "Duplicate weather timestamps were returned: "
        f"{duplicate_count}. "
        "Do not silently average or remove them before checking "
        "timezone alignment with the SMARD data."
    )


# ---------------------------------------------------------------------
# Missing-value handling
# ---------------------------------------------------------------------
weather_columns = [
    "temperature_2m",
    "windspeed_10m",
    "cloudcover",
    "shortwave_radiation",
]

df_weather[weather_columns] = (
    df_weather[weather_columns]
    .apply(pd.to_numeric, errors="coerce")
    .ffill()
)

remaining_missing = (
    df_weather[weather_columns]
    .isna()
    .sum()
)

if remaining_missing.any():
    raise ValueError(
        "Missing weather values remain after forward filling:\n"
        f"{remaining_missing[remaining_missing > 0]}"
    )


# ---------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------
df_weather.to_excel(
    OUTPUT_FILE,
    index=False
)

print("=" * 80)
print("Weather data collection completed")
print("=" * 80)
print(f"File: {OUTPUT_FILE}")
print(f"Rows: {len(df_weather)}")
print(
    f"Date range: "
    f"{df_weather['datetime'].min()} to "
    f"{df_weather['datetime'].max()}"
)
print("Columns:")
for column in df_weather.columns:
    print(f"  - {column}")

print("=" * 80)
print(df_weather.head())