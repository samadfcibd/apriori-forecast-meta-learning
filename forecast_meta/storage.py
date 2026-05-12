# forecast_meta/storage.py

import pandas as pd
from sqlalchemy import create_engine
from urllib.parse import quote_plus

from forecast_meta.config import (
    MYSQL_USER,
    MYSQL_PASSWORD,
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_DB
)

DATABASE_URL = (
    f"mysql+pymysql://{MYSQL_USER}:{quote_plus(MYSQL_PASSWORD)}"
    f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
)

engine = create_engine(DATABASE_URL)

def store_results(results_list):

    if not results_list:
        print("No results to store.")
        return

    df = pd.DataFrame(results_list)

    df.to_sql(
        "performance",
        engine,
        if_exists="append",
        index=False
    )

    print(f"Stored {len(df)} rows into MySQL.")