# forecast_meta/config.py

GENERATION_FILE = "data/raw/generation_01Apr26_04May26_Hour.xlsx"
WEATHER_FILE = "data/raw/weather_DE_Apr_May_2026.xlsx"

PROCESSED_FILE = "data/processed/electricity_weather_merged.csv"
RESULTS_DB = "outputs/performance.db"

TARGET_COL = "total_generation"
DATETIME_COL = "Start date"

MYSQL_USER = "root"
MYSQL_PASSWORD = "root@123"
MYSQL_HOST = "127.0.0.1"
MYSQL_PORT = 3306
MYSQL_DB = "forecast_meta"