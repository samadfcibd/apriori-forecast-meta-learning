# forecast_meta/config.py

import os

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
    "card_name",
    "rarity",
    "set",
    "hp",
]

SOCIAL_COLS = [
    "social_index",
    "social_index_extended",
    "youtube_video_count",
    "youtube_video_saturated",
    "youtube_unique_channel_count",
    "youtube_api_total_results",
    "youtube_total_results_log",
    "youtube_title_card_mentions",
]

# -----------------------------
# Database backend
# -----------------------------
# Options:
#   "mysql"  -> use MySQL
#   "sqlite" -> use local SQLite file
#
# Default is MySQL because it is your primary thesis database.
# You can switch without editing code:
#   DB_BACKEND=sqlite python -m experiments.run_experiment_batch ...
#
# Or manually change the fallback value below from "mysql" to "sqlite".
DB_BACKEND = os.getenv("DB_BACKEND", "mysql").strip().lower()

# -----------------------------
# MySQL database
# -----------------------------
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "root@123")
MYSQL_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_DB = os.getenv("MYSQL_DB", "forecast_meta")

# -----------------------------
# SQLite database
# -----------------------------
# Used only when DB_BACKEND="sqlite".
# The folder will be created automatically by storage.py.
SQLITE_DB_PATH = os.getenv(
    "SQLITE_DB_PATH",
    "data/database/forecast_meta.sqlite"
)