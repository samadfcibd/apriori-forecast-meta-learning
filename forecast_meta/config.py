# forecast_meta/config.py

import os
from pathlib import Path


FINAL_EXPERIMENT_ID = os.getenv(
    "FINAL_EXPERIMENT_ID",
    "thesis_final_20260629"
)


# -----------------------------
# Scenario names
# -----------------------------
SCENARIO_POKEMON = "pokemon"
SCENARIO_ELECTRICITY = "electricity"

SUPPORTED_SCENARIOS = [
    SCENARIO_POKEMON,
    SCENARIO_ELECTRICITY,
]

# -----------------------------
# File paths
# -----------------------------
GENERATION_FILE = Path(os.getenv(
    "GENERATION_FILE",
    "data/electricity/Actual_generation_202505010000_202605010000_Hour.xlsx"
))

WEATHER_FILE = Path(os.getenv(
    "WEATHER_FILE",
    "data/electricity/weather_DE_Apr_May_2026.xlsx"
))

POKEMON_PRICE_FILE = Path(os.getenv(
    "POKEMON_PRICE_FILE",
    "data/pokemon/pokemon_prices_weekly.csv"
))

POKEMON_SOCIAL_FILE = Path(os.getenv(
    "POKEMON_SOCIAL_FILE",
    "data/pokemon/pokemon_social_clean.csv"
))

POKEMON_METADATA_FILE = Path(os.getenv(
    "POKEMON_METADATA_FILE",
    "data/pokemon/pokemon_metadata.csv"
))

# -----------------------------
# Raw Pokémon schema
# -----------------------------
POKEMON_ID_COL = "card_id"
POKEMON_RAW_DATE_COL = "date"
POKEMON_RAW_PRICE_COL = "price"
POKEMON_QUERY_COL = "youtube_query"

POKEMON_REQUIRED_PRICE_COLS = {
    POKEMON_ID_COL,
    POKEMON_RAW_DATE_COL,
    POKEMON_RAW_PRICE_COL,
}

POKEMON_REQUIRED_METADATA_COLS = {
    POKEMON_ID_COL,
    "card_name",
    "rarity",
    "set",
    "hp",
}

# -----------------------------
# Raw electricity schema
# -----------------------------
ELECTRICITY_DATETIME_FORMAT = os.getenv(
    "ELECTRICITY_DATETIME_FORMAT",
    "%b %d, %Y %I:%M %p"
)
WEATHER_RAW_DATETIME_COL = "datetime"

ELECTRICITY_GENERATION_COLS = [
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

# -----------------------------
# Pokémon experiment search space
# -----------------------------
POKEMON_DATA_OPTIONS = [
    {
        "include_social": False,
        "include_meta": False,
        "include_weather": False,
        "include_holiday": False,
    },
    {
        "include_social": True,
        "include_meta": False,
        "include_weather": False,
        "include_holiday": False,
    },
    {
        "include_social": False,
        "include_meta": True,
        "include_weather": False,
        "include_holiday": False,
    },
    {
        "include_social": True,
        "include_meta": True,
        "include_weather": False,
        "include_holiday": False,
    },
]

POKEMON_PREPROCESSING_OPTIONS = [
    {
        "missing_strategy": "none",
        "log": False,
        "outlier": False,
        "scale": False,
        "diff24": False,
    },
    {
        "missing_strategy": "ffill",
        "log": False,
        "outlier": False,
        "scale": False,
        "diff24": False,
    },
    {
        "missing_strategy": "ffill",
        "log": False,
        "outlier": True,
        "scale": False,
        "diff24": False,
    },
]

POKEMON_FEATURE_OPTIONS = [
    {"lags": [], "rolling_windows": []},
    {"lags": [1], "rolling_windows": []},
    {"lags": [7], "rolling_windows": []},
    {"lags": [1, 7], "rolling_windows": [7]},
    {"lags": [7, 14], "rolling_windows": [7, 14]},
]

# -----------------------------
# Electricity experiment search space
# -----------------------------
ELECTRICITY_DATA_OPTIONS = [
    {
        "include_weather": False,
        "include_holiday": False,
        "include_social": False,
        "include_meta": False,
    },
    {
        "include_weather": False,
        "include_holiday": True,
        "include_social": False,
        "include_meta": False,
    },
    {
        "include_weather": True,
        "include_holiday": False,
        "include_social": False,
        "include_meta": False,
    },
    {
        "include_weather": True,
        "include_holiday": True,
        "include_social": False,
        "include_meta": False,
    },
]

ELECTRICITY_PREPROCESSING_OPTIONS = [
    {
        "missing_strategy": "none",
        "log": False,
        "outlier": False,
        "scale": False,
        "diff24": False,
    },
    {
        "missing_strategy": "ffill",
        "log": False,
        "outlier": False,
        "scale": False,
        "diff24": False,
    },
    {
        "missing_strategy": "interpolate",
        "log": False,
        "outlier": False,
        "scale": False,
        "diff24": False,
    },
    {
        "missing_strategy": "ffill",
        "log": False,
        "outlier": True,
        "scale": False,
        "diff24": False,
    },
    {
        "missing_strategy": "ffill",
        "log": False,
        "outlier": False,
        "scale": True,
        "diff24": False,
    },
]

ELECTRICITY_FEATURE_OPTIONS = [
    {"lags": [], "rolling_windows": []},
    {"lags": [1], "rolling_windows": []},
    {"lags": [24], "rolling_windows": []},
    {"lags": [1, 24], "rolling_windows": [24]},
    {"lags": [24, 48], "rolling_windows": [24, 48]},
    {"lags": [24, 168], "rolling_windows": [24, 168]},
]


# -----------------------------
# Forecasting model hyperparameters
# -----------------------------
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))

RIDGE_PARAMS = {
    "alpha": 1.0,
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": 100,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

XGBOOST_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "reg:squarederror",
    "random_state": RANDOM_STATE,
}

MODEL_NAMES = [
    "ridge",
    "random_forest",
    "xgboost",
]


OUTLIER_LOWER_QUANTILE = float(os.getenv(
    "OUTLIER_LOWER_QUANTILE",
    "0.01"
))

OUTLIER_UPPER_QUANTILE = float(os.getenv(
    "OUTLIER_UPPER_QUANTILE",
    "0.99"
))
# -----------------------------
# Evaluation settings
# -----------------------------
TRAIN_RATIO = float(os.getenv("TRAIN_RATIO", "0.8"))
TEST_RATIO = 1.0 - TRAIN_RATIO

# -----------------------------
# Output paths
# -----------------------------
META_TARGET_COL = os.getenv("META_TARGET_COL", "delta_rmse_pct")
META_TEST_SIZE = float(os.getenv("META_TEST_SIZE", "0.2"))

META_XGBOOST_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "reg:squarederror",
    "random_state": RANDOM_STATE,
}

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")

META_MODEL_FILE = os.path.join(
    OUTPUT_DIR,
    "meta_model.pkl"
)

META_FEATURE_COLUMNS_FILE = os.path.join(
    OUTPUT_DIR,
    "meta_feature_columns.pkl"
)

META_FEATURE_IMPORTANCE_FILE = os.path.join(
    OUTPUT_DIR,
    "meta_feature_importance.csv"
)

FINAL_RECOMMENDATION_DIR = Path(os.getenv(
    "FINAL_RECOMMENDATION_DIR",
    "outputs/final_recommendations"
))

FINAL_EXPERIMENT_ID = os.getenv(
    "FINAL_EXPERIMENT_ID",
    "thesis_final_20260629"
)

# -----------------------------
# Database table names
# -----------------------------
PERFORMANCE_TABLE = os.getenv(
    "PERFORMANCE_TABLE",
    "performance"
)

# -----------------------------
# Minimum data thresholds
# -----------------------------
MIN_ROWS_AFTER_PREPROCESS = int(os.getenv(
    "MIN_ROWS_AFTER_PREPROCESS",
    "30"
))

META_MIN_TRAINING_ROWS_WARNING = int(os.getenv(
    "META_MIN_TRAINING_ROWS_WARNING",
    "50"
))

# -----------------------------
# Panel time-series settings
# -----------------------------
PANEL_GROUP_COL = POKEMON_ID_COL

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

WEEKEND_COL = "is_weekend"
HOUR_COL = "hour"
DAYOFWEEK_COL = "dayofweek"
MONTH_COL = "month"

CALENDAR_COLS = [
    HOUR_COL,
    DAYOFWEEK_COL,
    MONTH_COL,
    WEEKEND_COL,
]

WEEKOFYEAR_COL = "weekofyear"
QUARTER_COL = "quarter"
YEAR_COL = "year"

POKEMON_CALENDAR_COLS = [
    WEEKOFYEAR_COL,
    QUARTER_COL,
    YEAR_COL,
]

ALL_CALENDAR_COLS = CALENDAR_COLS + POKEMON_CALENDAR_COLS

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
# For supervisor/local reproducibility, SQLite is the safest default.
# To use MySQL instead, run with:
#   DB_BACKEND=mysql python3 -m experiments.run_experiment ...
DB_BACKEND = os.getenv("DB_BACKEND", "sqlite").strip().lower()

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
# A simple file name avoids manual directory setup.
SQLITE_DB_PATH = os.getenv(
    "SQLITE_DB_PATH",
    "data/database/final_experiment.sqlite"
)