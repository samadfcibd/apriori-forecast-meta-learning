# forecast_meta/storage.py

from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from forecast_meta.config import (
    PERFORMANCE_TABLE,
    DB_BACKEND,
    SQLITE_DB_PATH,
    MYSQL_USER,
    MYSQL_PASSWORD,
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_DB,
)


def build_database_url() -> str:
    """
    Build the SQLAlchemy database URL for the configured backend.

    Supported backends:
        - mysql
        - sqlite
    """

    backend = DB_BACKEND.lower()

    if backend == "mysql":
        return (
            f"mysql+pymysql://{MYSQL_USER}:{quote_plus(MYSQL_PASSWORD)}"
            f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
        )

    if backend == "sqlite":
        sqlite_path = Path(SQLITE_DB_PATH)
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        sqlite_path = sqlite_path.resolve()

        return f"sqlite:///{sqlite_path}"

    raise ValueError(
        f"Unsupported DB_BACKEND='{DB_BACKEND}'. "
        "Use 'mysql' or 'sqlite'."
    )


DATABASE_URL = build_database_url()
engine = create_engine(DATABASE_URL)


def get_database_backend() -> str:
    """
    Return the active database backend.
    """

    return DB_BACKEND.lower()


def get_database_url(mask_password: bool = True) -> str:
    """
    Return the active SQLAlchemy database URL.

    For MySQL, the password is masked by default to avoid printing secrets.
    """

    if not mask_password:
        return DATABASE_URL

    if DB_BACKEND.lower() == "mysql":
        safe_password = "***"
        return (
            f"mysql+pymysql://{MYSQL_USER}:{safe_password}"
            f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
        )

    return DATABASE_URL


def store_results(results_list, table_name: str = PERFORMANCE_TABLE):
    """
    Store experiment results in the configured database.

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
        index=False,
    )

    print(
        f"Stored {len(df)} rows and {len(df.columns)} columns "
        f"into {DB_BACKEND.upper()} table '{table_name}'."
    )