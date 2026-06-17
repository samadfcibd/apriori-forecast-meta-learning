# forecast_meta/config.py

# -----------------------------
# File paths
# -----------------------------
GENERATION_FILE = "data/raw/Actual_generation_202505010000_202605010000_Hour.xlsx"
WEATHER_FILE = "data/raw/weather_DE_Apr_May_2026.xlsx"

PROCESSED_FILE = "data/processed/electricity_weather_merged.csv"

# -----------------------------
# Common column names
# -----------------------------
TARGET_COL = "target"
DATETIME_COL = "Start date"

# -----------------------------
# Scenario-specific feature groups
# -----------------------------
WEATHER_COLS = [
    "temperature_2m",
    "windspeed_10m",
    "cloudcover",
    "shortwave_radiation",
]

CALENDAR_COLS = [
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
]

POKEMON_META_COLS = [
    "card_id",
    "card_name",
    "rarity",
    "set",
    "hp",
]

SOCIAL_COLS = [
    "social_index",
    "twitter_mentions",
    "google_trends",
]

# -----------------------------
# MySQL database
# -----------------------------
MYSQL_USER = "root"
MYSQL_PASSWORD = "root@123"
MYSQL_HOST = "127.0.0.1"
MYSQL_PORT = 3306
MYSQL_DB = "forecast_meta"