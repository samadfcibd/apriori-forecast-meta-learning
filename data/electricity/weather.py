import requests
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
lat = 52.52   # Berlin (Germany center approx)
lon = 13.41

start_date = "2025-05-01"
end_date = "2026-04-30"

# -----------------------------
# API CALL (Open-Meteo)
# -----------------------------
url = (
    f"https://archive-api.open-meteo.com/v1/archive?"
    f"latitude={lat}&longitude={lon}"
    f"&start_date={start_date}"
    f"&end_date={end_date}"
    f"&hourly=temperature_2m,windspeed_10m,cloudcover,shortwave_radiation"
)

response = requests.get(url)
data = response.json()

# -----------------------------
# CONVERT TO DATAFRAME
# -----------------------------
df_weather = pd.DataFrame(data['hourly'])

# Rename + datetime
df_weather.rename(columns={"time": "datetime"}, inplace=True)
df_weather['datetime'] = pd.to_datetime(df_weather['datetime'])

# Set index
df_weather.set_index('datetime', inplace=True)

# -----------------------------
# CLEANING (important)
# -----------------------------
df_weather = df_weather.resample('1h').mean()
df_weather = df_weather.fillna(method='ffill')

# -----------------------------
# SAVE TO EXCEL
# -----------------------------
file_name = "weather_DE_Apr_May_2026.xlsx"
df_weather.to_excel(file_name)

print("✅ Weather data saved as:", file_name)
print(df_weather.head())