import pandas as pd


prices = pd.read_csv(
    "pokemon_prices.csv",
    dtype={"card_id": str},
    parse_dates=["date"],
)

weekly_prices = (
    prices
    .set_index("date")
    .groupby("card_id")["price"]
    .resample("W-SUN")
    .median()
    .dropna()
    .reset_index()
)

weekly_prices.to_csv(
    "scenario_pokemon/pokemon_prices_weekly.csv",
    index=False,
)

print("Rows:", len(weekly_prices))
print("Cards:", weekly_prices["card_id"].nunique())
print(
    "Date range:",
    weekly_prices["date"].min(),
    "to",
    weekly_prices["date"].max(),
)