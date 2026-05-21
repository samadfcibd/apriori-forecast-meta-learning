# forecast_meta/storage.py

import numpy as np
import pandas as pd

from sqlalchemy import create_engine
from urllib.parse import quote_plus

from forecast_meta.config import (
    MYSQL_USER,
    MYSQL_PASSWORD,
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_DB,
)


DATABASE_URL = (
    f"mysql+pymysql://{MYSQL_USER}:{quote_plus(MYSQL_PASSWORD)}"
    f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
)

engine = create_engine(DATABASE_URL)


def store_results(results_list, table_name: str = "performance"):
    """
    Store experiment results in MySQL.

    Each row = one evaluated forecasting configuration.
    """

    if not results_list:
        print("No results to store.")
        return

    df = pd.DataFrame(results_list)

    # Clean infinity values
    df = df.replace([np.inf, -np.inf], np.nan)

    df.to_sql(
        table_name,
        engine,
        if_exists="append",
        index=False
    )

    print(f"Stored {len(df)} rows and {len(df.columns)} columns into MySQL table '{table_name}'.")