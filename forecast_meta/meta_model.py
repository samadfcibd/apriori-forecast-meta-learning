# forecast_meta/meta_model.py
import joblib
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

# # Load performance results (with meta-features) from SQLite
# import sqlite3
# conn = sqlite3.connect('outputs/performance.db')
# df = pd.read_sql('SELECT * FROM performance', conn)
# conn.close()

# # Drop any rows with NaN
# df = df.dropna()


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

df = pd.read_sql(
    "SELECT * FROM performance",
    engine
)

# Define the columns to use for training
target_col = 'delta_rmse'
ignore_cols = ['config_id', 'rmse', 'mae', 'baseline_rmse', 'delta_rmse']
X = df.drop(columns=ignore_cols)
y = df[target_col].values

# Train-test split for meta-model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train XGBoost regressor on ΔRMSE
meta_model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
meta_model.fit(X_train, y_train)

# Evaluate meta-model
y_pred = meta_model.predict(X_test)
rmse_meta = np.sqrt(np.mean((y_pred - y_test) ** 2))
corr = np.corrcoef(y_pred, y_test)[0,1]
print(f"Meta-model RMSE (on ΔRMSE): {rmse_meta:.4f}")
print(f"Meta-model Pearson r: {corr:.3f}")

joblib.dump(
    list(X.columns),
    "outputs/meta_feature_columns.pkl"
)

print("Meta-model saved.")