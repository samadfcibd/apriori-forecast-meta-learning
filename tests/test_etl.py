# tests/test_etl.py

from forecast_meta.etl import load_data

df = load_data("electricity")

print(df.head())
print(df.columns)
print(df.shape)
