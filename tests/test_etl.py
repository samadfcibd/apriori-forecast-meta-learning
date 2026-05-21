# tests/test_etl.py

from forecast_meta.etl import load_data

df, report = load_data("electricity", return_report=True)

print(df.head())
print(df.columns)
print(df.shape)
print(report)

assert "Start date" in df.columns
assert "target" in df.columns
assert len(df) > 0