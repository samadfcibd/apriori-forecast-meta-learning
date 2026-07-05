# forecast_meta/etl.py

from pathlib import Path

import numpy as np
import pandas as pd

from forecast_meta.config import (
    ELECTRICITY_GENERATION_COLS,
    SCENARIO_POKEMON,
    SCENARIO_ELECTRICITY,
    GENERATION_FILE,
    WEATHER_FILE,
    POKEMON_PRICE_FILE,
    POKEMON_SOCIAL_FILE,
    POKEMON_METADATA_FILE,
    TARGET_COL,
    DATETIME_COL,
    WEATHER_COLS,
    SOCIAL_COLS,
    POKEMON_META_COLS,
    POKEMON_ID_COL,
    POKEMON_RAW_DATE_COL,
    POKEMON_RAW_PRICE_COL,
    POKEMON_REQUIRED_PRICE_COLS,
    POKEMON_REQUIRED_METADATA_COLS,
    POKEMON_QUERY_COL,
    WEATHER_RAW_DATETIME_COL,
    ELECTRICITY_DATETIME_FORMAT,
)


# ---------------------------------------------------------------------
# General validation
# ---------------------------------------------------------------------
def validate_dataset(
    df: pd.DataFrame,
    scenario: str
) -> dict:
    """
    Create a basic ETL validation report.

    The report is useful for:
        - debugging;
        - experiment reproducibility;
        - documenting dataset quality in the thesis.
    """

    report = {
        "scenario": scenario,
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "columns": list(df.columns),
        "missing_ratio": (
            float(df.isna().mean().mean())
            if len(df) > 0
            else 0.0
        ),
        "target_missing_ratio": (
            float(df[TARGET_COL].isna().mean())
            if TARGET_COL in df.columns
            else None
        ),
    }

    if DATETIME_COL in df.columns:
        report["date_min"] = str(
            df[DATETIME_COL].min()
        )

        report["date_max"] = str(
            df[DATETIME_COL].max()
        )

        report["duplicate_time_ratio"] = float(
            df[DATETIME_COL].duplicated().mean()
        )
    else:
        report["date_min"] = None
        report["date_max"] = None
        report["duplicate_time_ratio"] = None

    if (
        scenario == SCENARIO_POKEMON
        and POKEMON_ID_COL in df.columns
        and DATETIME_COL in df.columns
    ):
        report["n_unique_cards"] = int(
            df[POKEMON_ID_COL].nunique()
        )

        report["duplicate_card_date_ratio"] = float(
            df.duplicated(
                subset=[POKEMON_ID_COL, DATETIME_COL]
            ).mean()
        )

        report["duplicate_card_date_count"] = int(
            df.duplicated(
                subset=[POKEMON_ID_COL, DATETIME_COL]
            ).sum()
        )

    return report


# ---------------------------------------------------------------------
# Shared file validation
# ---------------------------------------------------------------------
def ensure_file_exists(
    file_path: Path,
    description: str
) -> None:
    """
    Raise a clear error when a required file is missing.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"{description} was not found:\n"
            f"  {file_path}\n"
            f"Current working directory:\n"
            f"  {Path.cwd()}"
        )


def ensure_required_columns(
    df: pd.DataFrame,
    required_columns: set,
    dataset_name: str
) -> None:
    """
    Validate that a dataframe contains all required columns.
    """

    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing required columns: "
            f"{sorted(missing_columns)}.\n"
            f"Available columns: {list(df.columns)}"
        )


# ---------------------------------------------------------------------
# Pokémon ETL
# ---------------------------------------------------------------------
def load_pokemon_data() -> pd.DataFrame:
    """
    Load and integrate Pokémon datasets.

    Sources:
        1. Weekly card prices
        2. Weekly social/YouTube indicators
        3. Static card metadata

    Expected price schema:
        - card_id
        - date
        - price

    Expected metadata schema:
        - card_id
        - card_name
        - rarity
        - set
        - hp

    Standard output:
        - Start date
        - target
        - card identifier
        - optional social columns
        - optional metadata columns
        - calendar features
    """

    # -------------------------------------------------------------
    # 1. Verify that all required files exist
    # -------------------------------------------------------------
    ensure_file_exists(
        POKEMON_PRICE_FILE,
        "Pokémon price file"
    )

    ensure_file_exists(
        POKEMON_SOCIAL_FILE,
        "Pokémon social file"
    )

    ensure_file_exists(
        POKEMON_METADATA_FILE,
        "Pokémon metadata file"
    )

    # -------------------------------------------------------------
    # 2. Load weekly card-price history
    # -------------------------------------------------------------
    prices = pd.read_csv(
        POKEMON_PRICE_FILE,
        dtype={POKEMON_ID_COL: str},
        parse_dates=[POKEMON_RAW_DATE_COL]
    )

    ensure_required_columns(
        prices,
        POKEMON_REQUIRED_PRICE_COLS,
        "Pokémon price dataset"
    )

    # Remove spaces that may accidentally occur in IDs
    prices[POKEMON_ID_COL] = (
        prices[POKEMON_ID_COL]
        .astype(str)
        .str.strip()
    )

    prices[POKEMON_RAW_DATE_COL] = pd.to_datetime(
        prices[POKEMON_RAW_DATE_COL],
        errors="coerce"
    )

    prices[POKEMON_RAW_PRICE_COL] = pd.to_numeric(
        prices[POKEMON_RAW_PRICE_COL],
        errors="coerce"
    )

    # Remove unusable observations
    prices = prices.dropna(
        subset=[
            POKEMON_ID_COL,
            POKEMON_RAW_DATE_COL,
            POKEMON_RAW_PRICE_COL,
        ]
    ).copy()

    # An empty ID string should not be treated as a valid card
    prices = prices[
        prices[POKEMON_ID_COL].ne("")
    ].copy()

    # Each card should have at most one price per week
    duplicate_price_rows = prices.duplicated(
        subset=[POKEMON_ID_COL, POKEMON_RAW_DATE_COL],
        keep=False
    )

    if duplicate_price_rows.any():
        duplicate_count = int(
            duplicate_price_rows.sum()
        )

        raise ValueError(
            "The Pokémon price dataset contains duplicate "
            f"card/date observations: {duplicate_count} rows.\n"
            "Each card_id and date combination must be unique."
        )

    # -------------------------------------------------------------
    # 3. Load weekly social/YouTube data
    # -------------------------------------------------------------
    social = pd.read_csv(
        POKEMON_SOCIAL_FILE,
        parse_dates=[POKEMON_RAW_DATE_COL]
    )

    ensure_required_columns(
        social,
        {POKEMON_RAW_DATE_COL},
        "Pokémon social dataset"
    )

    social[POKEMON_RAW_DATE_COL] = pd.to_datetime(
        social[POKEMON_RAW_DATE_COL],
        errors="coerce"
    )

    social = social.dropna(
        subset=[POKEMON_RAW_DATE_COL]
    ).copy()

    # youtube_query is text used to collect the data.
    # It should not be included as a forecasting feature.
    social = social.drop(
        columns=[POKEMON_QUERY_COL],
        errors="ignore"
    )

    # Convert configured social columns to numeric where available
    for col in SOCIAL_COLS:
        if col in social.columns:
            social[col] = pd.to_numeric(
                social[col],
                errors="coerce"
            )

    # One common social observation per week
    duplicate_social_dates = social.duplicated(
        subset=[POKEMON_RAW_DATE_COL],
        keep=False
    )

    if duplicate_social_dates.any():
        print(
            "WARNING: Duplicate dates were found in the "
            "Pokémon social dataset. Keeping the last row "
            "for every date."
        )

        social = social.drop_duplicates(
            subset=[POKEMON_RAW_DATE_COL],
            keep="last"
        )

    # -------------------------------------------------------------
    # 4. Load and validate card metadata
    # -------------------------------------------------------------
    metadata = pd.read_csv(
        POKEMON_METADATA_FILE,
        dtype={POKEMON_ID_COL: str}
    )

    required_metadata_columns = POKEMON_REQUIRED_METADATA_COLS

    ensure_required_columns(
        metadata,
        required_metadata_columns,
        "Pokémon metadata dataset"
    )

    if metadata.empty:
        raise ValueError(
            "The Pokémon metadata dataset contains zero rows. "
            "It must contain one row per card."
        )

    metadata[POKEMON_ID_COL] = (
        metadata[POKEMON_ID_COL]
        .astype(str)
        .str.strip()
    )

    metadata = metadata[
        metadata[POKEMON_ID_COL].ne("")
    ].copy()

    # HP should be numeric
    metadata["hp"] = pd.to_numeric(
        metadata["hp"],
        errors="coerce"
    )

    # A card must have only one metadata record
    duplicate_metadata_ids = metadata.duplicated(
        subset=[POKEMON_ID_COL],
        keep=False
    )

    if duplicate_metadata_ids.any():
        duplicate_ids = (
            metadata.loc[
                duplicate_metadata_ids,
                POKEMON_ID_COL
            ]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            "The Pokémon metadata dataset contains "
            "duplicate card_id values.\n"
            f"Duplicate IDs: {duplicate_ids[:20]}"
        )

    # Keep only explicitly supported metadata columns.
    # This prevents accidental columns from entering the experiment.
    metadata_keep_cols = [
        POKEMON_ID_COL,
        *[
            col
            for col in POKEMON_META_COLS
            if col != POKEMON_ID_COL
            and col in metadata.columns
        ],
    ]

    metadata = metadata[
        metadata_keep_cols
    ].copy()

    # -------------------------------------------------------------
    # 5. Check metadata coverage before merging
    # -------------------------------------------------------------
    price_card_ids = set(
        prices[POKEMON_ID_COL].unique()
    )

    metadata_card_ids = set(
        metadata[POKEMON_ID_COL].unique()
    )

    missing_metadata_ids = sorted(
        price_card_ids - metadata_card_ids
    )

    unused_metadata_ids = sorted(
        metadata_card_ids - price_card_ids
    )

    if missing_metadata_ids:
        raise ValueError(
            "Metadata is missing for some cards contained in "
            "the price dataset.\n"
            f"Number of missing cards: "
            f"{len(missing_metadata_ids)}\n"
            f"Example IDs: {missing_metadata_ids[:20]}"
        )

    if unused_metadata_ids:
        print(
            "WARNING: Metadata contains cards that are not "
            "present in the price dataset.\n"
            f"Unused metadata cards: "
            f"{len(unused_metadata_ids)}"
        )

    # -------------------------------------------------------------
    # 6. Merge prices with social data
    # -------------------------------------------------------------
    original_price_rows = len(prices)

    df = prices.merge(
        social,
        on=POKEMON_RAW_DATE_COL,
        how="left",
        validate="many_to_one"
    )

    if len(df) != original_price_rows:
        raise RuntimeError(
            "Merging social data unexpectedly changed the "
            "number of price observations."
        )

    # -------------------------------------------------------------
    # 7. Merge card metadata
    # -------------------------------------------------------------
    df = df.merge(
        metadata,
        on=POKEMON_ID_COL,
        how="left",
        validate="many_to_one"
    )

    if len(df) != original_price_rows:
        raise RuntimeError(
            "Merging metadata unexpectedly changed the "
            "number of price observations."
        )

    # -------------------------------------------------------------
    # 8. Confirm metadata merge quality
    # -------------------------------------------------------------
    metadata_feature_cols = [
        col
        for col in POKEMON_META_COLS
        if col in df.columns
        and col != POKEMON_ID_COL
    ]

    missing_metadata_after_merge = {
        col: int(df[col].isna().sum())
        for col in metadata_feature_cols
        if df[col].isna().any()
    }

    if missing_metadata_after_merge:
        print(
            "WARNING: Missing values remain in metadata "
            "after merging:"
        )

        for col, count in (
            missing_metadata_after_merge.items()
        ):
            print(f"  {col}: {count}")

    # -------------------------------------------------------------
    # 9. Rename to the common internal schema
    # -------------------------------------------------------------
    df = df.rename(
        columns={
            POKEMON_RAW_DATE_COL: DATETIME_COL,
            POKEMON_RAW_PRICE_COL: TARGET_COL,
        }
    )

    df[DATETIME_COL] = pd.to_datetime(
        df[DATETIME_COL],
        errors="coerce"
    )

    df[TARGET_COL] = pd.to_numeric(
        df[TARGET_COL],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            POKEMON_ID_COL,
            DATETIME_COL,
            TARGET_COL,
        ]
    ).copy()

    # -------------------------------------------------------------
    # 10. Create weekly calendar features
    # -------------------------------------------------------------
    iso_calendar = (
        df[DATETIME_COL]
        .dt.isocalendar()
    )

    df["weekofyear"] = (
        iso_calendar.week.astype(int)
    )

    df["month"] = (
        df[DATETIME_COL].dt.month
    )

    df["quarter"] = (
        df[DATETIME_COL].dt.quarter
    )

    df["year"] = (
        df[DATETIME_COL].dt.year
    )

    # Compatibility with the common forecasting pipeline
    df["hour"] = 0

    df["dayofweek"] = (
        df[DATETIME_COL].dt.dayofweek
    )

    df["is_weekend"] = (
        df["dayofweek"]
        .isin([5, 6])
        .astype(int)
    )

    # -------------------------------------------------------------
    # 11. Final sorting
    # -------------------------------------------------------------
    df = df.sort_values(
        [POKEMON_ID_COL, DATETIME_COL]
    ).reset_index(drop=True)

    # -------------------------------------------------------------
    # 12. Final duplicate check
    # -------------------------------------------------------------
    duplicate_card_dates = df.duplicated(
        subset=[POKEMON_ID_COL, DATETIME_COL]
    )

    if duplicate_card_dates.any():
        raise ValueError(
            "Duplicate card/date observations remain after "
            "the Pokémon ETL process."
        )

    return df


# ---------------------------------------------------------------------
# Electricity ETL
# ---------------------------------------------------------------------
def load_electricity_data() -> pd.DataFrame:
    """
    Load and integrate electricity generation and weather data.
    """

    gen = pd.read_excel(
        GENERATION_FILE
    )

    weather = pd.read_excel(
        WEATHER_FILE
    )

    # -------------------------------------------------------------
    # 1. Convert timestamps
    # -------------------------------------------------------------
    gen[DATETIME_COL] = pd.to_datetime(
        gen[DATETIME_COL],
        format=ELECTRICITY_DATETIME_FORMAT,
        errors="coerce"
    )

    weather[WEATHER_RAW_DATETIME_COL] = pd.to_datetime(
        weather[WEATHER_RAW_DATETIME_COL],
        errors="coerce"
    )

    weather = weather.rename(
        columns={
            WEATHER_RAW_DATETIME_COL: DATETIME_COL
        }
    )

    # -------------------------------------------------------------
    # 2. Electricity generation columns
    # -------------------------------------------------------------
    available_generation_cols = [
        col
        for col in ELECTRICITY_GENERATION_COLS
        if col in gen.columns
    ]

    if not available_generation_cols:
        raise ValueError(
            "No expected electricity generation columns "
            "were found in the generation dataset."
        )

    # -------------------------------------------------------------
    # 3. Clean generation values
    # -------------------------------------------------------------
    for col in available_generation_cols:
        gen[col] = (
            gen[col]
            .astype(str)
            .str.replace(
                ",",
                "",
                regex=False
            )
            .replace("-", np.nan)
            .replace("nan", np.nan)
        )

        gen[col] = pd.to_numeric(
            gen[col],
            errors="coerce"
        )

    # -------------------------------------------------------------
    # 4. Build total generation target
    # -------------------------------------------------------------
    gen[TARGET_COL] = gen[
        available_generation_cols
    ].sum(
        axis=1,
        min_count=1
    )

    gen = gen.dropna(
        subset=[DATETIME_COL, TARGET_COL]
    ).copy()

    weather = weather.dropna(
        subset=[DATETIME_COL]
    ).copy()

    weather = weather.drop_duplicates(
        subset=[DATETIME_COL],
        keep="last"
    )

    # -------------------------------------------------------------
    # 5. Merge generation with weather
    # -------------------------------------------------------------
    df = gen.merge(
        weather,
        on=DATETIME_COL,
        how="left",
        validate="many_to_one"
    )

    # -------------------------------------------------------------
    # 6. Calendar features
    # -------------------------------------------------------------
    df["hour"] = (
        df[DATETIME_COL].dt.hour
    )

    df["dayofweek"] = (
        df[DATETIME_COL].dt.dayofweek
    )

    df["month"] = (
        df[DATETIME_COL].dt.month
    )

    df["is_weekend"] = (
        df["dayofweek"]
        .isin([5, 6])
        .astype(int)
    )

    # -------------------------------------------------------------
    # 7. Select experiment columns
    # -------------------------------------------------------------
    keep_cols = [
        DATETIME_COL,
        TARGET_COL,
        *WEATHER_COLS,
        "hour",
        "dayofweek",
        "month",
        "is_weekend",
    ]

    keep_cols = [
        col
        for col in keep_cols
        if col in df.columns
    ]

    df = df[
        keep_cols
    ].copy()

    df = df.sort_values(
        DATETIME_COL
    ).reset_index(drop=True)

    return df


# ---------------------------------------------------------------------
# Main ETL interface
# ---------------------------------------------------------------------
def load_data(
    scenario: str,
    return_report: bool = False
):
    """
    Load and preprocess data for a supported scenario.

    Supported scenarios:
        - pokemon
        - electricity

    Returns:
        dataframe

    When return_report=True:
        dataframe, validation_report
    """

    scenario = scenario.strip().lower()

    if scenario == SCENARIO_POKEMON:
        df = load_pokemon_data()

    elif scenario == SCENARIO_ELECTRICITY:
        df = load_electricity_data()

    else:
        raise ValueError(
            f"Unknown scenario: {scenario}. "
            "Expected 'pokemon' or 'electricity'."
        )

    report = validate_dataset(
        df=df,
        scenario=scenario
    )

    print("=" * 80)
    print("ETL validation report")
    print("=" * 80)

    for key, value in report.items():
        if key != "columns":
            print(f"  {key}: {value}")

    print("  columns:")

    for column in report["columns"]:
        print(f"    - {column}")

    print("=" * 80)

    if return_report:
        return df, report

    return df


# ---------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------
# df_pokemon = load_data("pokemon")
# df_electricity = load_data("electricity")