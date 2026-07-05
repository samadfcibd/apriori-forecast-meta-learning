# A-priori Forecast Meta-Learning Experiment

This repository contains the prototype implementation for the thesis project **“A-priori Based Selection of Data and Preprocessing Steps for the Improvement of Forecasting Models.”**

The project evaluates many forecasting-pipeline configurations, stores their actual forecasting performance, trains a meta-model on those results, and then uses the meta-model to recommend promising configurations before running them.

The final experiment uses two scenarios:

1. **Electricity generation forecasting**
   - historical electricity generation data
   - weather data
   - calendar/time features

2. **Pokémon card price forecasting**
   - historical Pokémon card prices
   - YouTube/social-interest indicators
   - static card metadata

SQLite is used for the reproducible final run because it does not require a running MySQL server.

---

## Table of contents

- [1. Repository setup](#1-repository-setup)
- [2. Data files](#2-data-files)
- [3. Configure SQLite](#3-configure-sqlite)
- [4. Optional clean start](#4-optional-clean-start)
- [5. Smoke-test data loading](#5-smoke-test-data-loading)
- [6. Configuration space](#6-configuration-space)
- [7. Run forecasting experiments](#7-run-forecasting-experiments)
- [8. Verify stored results](#8-verify-stored-results)
- [9. Train the meta-model](#9-train-the-meta-model)
- [10. Generate final recommendations](#10-generate-final-recommendations)
- [11. Run final validation](#11-run-final-validation)
- [12. Expected final validation result](#12-expected-final-validation-result)
- [13. Important outputs](#13-important-outputs)
- [14. Troubleshooting](#14-troubleshooting)
- [15. Complete command overview](#15-complete-command-overview)
- [16. Thesis-report wording](#16-thesis-report-wording)

---

## 1. Repository setup

Clone or pull the repository.

For an existing local repository:

```bash
git pull
```

For a fresh clone:

```bash
git clone <repository-url>
cd apriori-forecast-meta-learning
```

Install dependencies:

```bash
pip install -r requirements.txt
```

A virtual environment is recommended:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Data files

The default data paths are configured in `forecast_meta/config.py`.

### 2.1 Electricity data

Expected electricity files:

```text
data/electricity/Actual_generation_202505010000_202605010000_Hour.xlsx
data/electricity/weather_DE_Apr_May_2026.xlsx
```

The electricity generation file should contain the timestamp column used by the project, normally:

```text
Start date
```

It should also contain generation columns such as:

```text
Biomass [MWh]
Hydropower [MWh]
Wind offshore [MWh]
Wind onshore [MWh]
Photovoltaics [MWh]
Other renewable [MWh]
Nuclear [MWh]
Lignite [MWh]
Hard coal [MWh]
Fossil gas [MWh]
Hydro pumped storage [MWh]
Other conventional [MWh]
```

The ETL process calculates the forecasting target as total electricity generation across the available generation columns.

The electricity weather file should contain a timestamp column, normally:

```text
datetime
```

and weather features such as:

```text
temperature_2m
windspeed_10m
cloudcover
shortwave_radiation
```

The ETL process merges electricity generation and weather data by timestamp, creates calendar/time features, and converts the scenario into the common internal schema:

```text
Start date
target
```

### 2.2 Pokémon data

Expected Pokémon files:

```text
data/pokemon/pokemon_prices_weekly.csv
data/pokemon/pokemon_social_clean.csv
data/pokemon/pokemon_metadata.csv
```

The Pokémon price file must contain at least:

```text
card_id
date
price
```

The Pokémon social file must contain:

```text
date
```

and may contain YouTube/social features such as:

```text
social_index
social_index_extended
youtube_video_count
youtube_video_saturated
youtube_unique_channel_count
youtube_api_total_results
youtube_total_results_log
youtube_title_card_mentions
```

The Pokémon metadata file must contain at least:

```text
card_id
card_name
rarity
set
hp
```

The Pokémon ETL process merges price, social, and metadata data, creates weekly calendar features, and converts the scenario into the same internal schema:

```text
Start date
target
```

---

## 3. Configure SQLite

SQLite should be configured directly in `forecast_meta/config.py`. This is the most stable setup because it does not depend on shell-specific environment-variable syntax.

Open:

```bash
nano forecast_meta/config.py
```

Set the database section to SQLite:

```python
# -----------------------------
# Database backend
# -----------------------------
DB_BACKEND = "sqlite"

# -----------------------------
# SQLite database
# -----------------------------
SQLITE_DB_PATH = "data/database/final_experiment.sqlite"
```

This stores the experiment database at:

```text
data/database/final_experiment.sqlite
```

The SQLite folder is created automatically by the storage layer.

For MySQL-based development, change `DB_BACKEND` back to `"mysql"` and configure the MySQL connection values in `forecast_meta/config.py`.

### Verify active database backend

Run:

```bash
python3 - <<'PY'
from forecast_meta.storage import get_database_backend, get_database_url

print("Backend:", get_database_backend())
print("Database URL:", get_database_url())
PY
```

Expected output:

```text
Backend: sqlite
Database URL: sqlite:////.../data/database/final_experiment.sqlite
```

If it prints `mysql`, stop and fix the database configuration before running the experiment.

---

## 4. Optional clean start

Only run this if you want to delete previous experiment results and start again from zero:

```bash
rm -f data/database/final_experiment.sqlite
```

Do **not** delete the database if you already have useful completed batches inside it.

---

## 5. Smoke-test data loading

Before running the full experiment, confirm that both datasets load correctly:

```bash
python3 - <<'PY'
from forecast_meta.etl import load_data

for scenario in ["electricity", "pokemon"]:
    print("=" * 80)
    print("Scenario:", scenario)
    df = load_data(scenario)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
PY
```

This should print an ETL validation report for both scenarios.

For electricity, confirm that the loaded data contains:

```text
Start date
target
weather columns if available
calendar/time columns
```

For Pokémon, confirm that the loaded data contains:

```text
Start date
target
card_id
social columns if available
metadata columns if available
weekly calendar columns
```

---

## 6. Configuration space

Forecasting configurations are generated automatically by `forecast_meta.pipeline_gen.config_generator()` when the experiment script runs. There is no separate manual configuration-generation step.

### Electricity

The electricity scenario contains:

```text
4 data-source options
5 preprocessing options
6 feature-engineering options
3 forecasting models
```

Total:

```text
4 × 5 × 6 × 3 = 360 configurations
```

### Pokémon

The Pokémon scenario contains:

```text
4 data-source options
3 preprocessing options
5 feature-engineering options
3 forecasting models
```

Total:

```text
4 × 3 × 5 × 3 = 180 configurations
```

The forecasting models are:

```text
ridge
random_forest
xgboost
```

---

## 7. Run forecasting experiments

The experiment evaluates generated forecasting configurations and stores actual RMSE, MAE, baseline RMSE, and RMSE improvement in the SQLite `performance` table.

Always provide the scenario explicitly.

### 7.1 Run all configurations at once

Run all Pokémon configurations:

```bash
python3 -m experiments.run_experiment --scenario pokemon
```

Run all electricity configurations:

```bash
python3 -m experiments.run_experiment --scenario electricity
```

This automatically runs all generated configurations for the selected scenario.

For a quick test with only a few configurations:

```bash
python3 -m experiments.run_experiment --scenario pokemon --max-configs 5
```

### 7.2 Run configurations by range

For long final runs, range execution is safer because it is easier to restart only a missing range if something stops.

Use `--start` and `--end`:

```bash
python3 -m experiments.run_experiment --scenario pokemon --start 0 --end 60
```

The `--start` index is inclusive and the `--end` index is exclusive. For example, `--start 0 --end 60` runs configuration IDs 0 through 59.

#### Pokémon ranges

Pokémon has 180 configurations. Run them in three ranges:

```bash
python3 -m experiments.run_experiment --scenario pokemon --start 0 --end 60
python3 -m experiments.run_experiment --scenario pokemon --start 60 --end 120
python3 -m experiments.run_experiment --scenario pokemon --start 120 --end 180
```

#### Electricity ranges

Electricity has 360 configurations. Run them in six ranges:

```bash
python3 -m experiments.run_experiment --scenario electricity --start 0 --end 60
python3 -m experiments.run_experiment --scenario electricity --start 60 --end 120
python3 -m experiments.run_experiment --scenario electricity --start 120 --end 180
python3 -m experiments.run_experiment --scenario electricity --start 180 --end 240
python3 -m experiments.run_experiment --scenario electricity --start 240 --end 300
python3 -m experiments.run_experiment --scenario electricity --start 300 --end 360
```

### 7.3 Available parameters

```text
--scenario      electricity or pokemon
--max-configs   optional maximum number of configurations to run
--start         optional start config index, inclusive
--end           optional end config index, exclusive
--models        optional comma-separated model list, for example ridge,random_forest,xgboost
```

Examples:

```bash
# Run only Ridge models for Pokémon
python3 -m experiments.run_experiment --scenario pokemon --models ridge

# Run Random Forest and XGBoost for one electricity range
python3 -m experiments.run_experiment --scenario electricity --start 0 --end 60 --models random_forest,xgboost
```

---

## 8. Verify stored results

Check distinct configurations per scenario:

```bash
sqlite3 data/database/final_experiment.sqlite "
SELECT scenario,
       COUNT(*) AS rows,
       COUNT(DISTINCT config_id) AS distinct_configs
FROM performance
GROUP BY scenario;
"
```

Expected complete result:

```text
electricity | at least 360 rows | 360 distinct configs
pokemon     | at least 180 rows | 180 distinct configs
```

It is acceptable if the number of rows is larger than 360 or 180 because repeated runs may create duplicate rows. Final validation keeps one row per scenario and configuration ID.

Check duplicate configurations:

```bash
sqlite3 data/database/final_experiment.sqlite "
SELECT scenario, config_id, COUNT(*) AS n
FROM performance
GROUP BY scenario, config_id
HAVING n > 1;
"
```

Duplicate rows are not necessarily wrong, but they should be understood. The final validation script deduplicates by configuration ID within each scenario.

---

## 9. Train the meta-model

Train the meta-model using **all available rows** in the performance table:

```bash
python3 -m forecast_meta.meta_model
```

The training process saves:

```text
outputs/meta_model.pkl
outputs/meta_feature_columns.pkl
outputs/meta_feature_importance.csv
```

Check that these files exist:

```bash
ls -lh outputs/meta_model.pkl
ls -lh outputs/meta_feature_columns.pkl
ls -lh outputs/meta_feature_importance.csv
```

---

## 10. Generate final recommendations

After the meta-model is trained, generate recommendations.

Generate recommendations for both scenarios:

```bash
python3 -m experiments.generate_final_recommendations_fast --scenario both
```

Generate recommendations for one scenario only:

```bash
python3 -m experiments.generate_final_recommendations_fast --scenario electricity
python3 -m experiments.generate_final_recommendations_fast --scenario pokemon
```

The command supports:

```text
--scenario {electricity,pokemon,both}
```

Meaning:

```text
electricity  Generate only electricity recommendations.
pokemon      Generate only Pokémon recommendations.
both         Generate both electricity and Pokémon recommendations.
```

If the script is run without `--scenario`, the default is normally `both`.

The command creates:

```text
outputs/final_recommendations/electricity_all_recommendations.csv
outputs/final_recommendations/electricity_top_10_recommendations.csv
outputs/final_recommendations/pokemon_all_recommendations.csv
outputs/final_recommendations/pokemon_top_10_recommendations.csv
```

The `_all_recommendations.csv` files are required for final validation because validation compares all predicted configurations against all actual configurations.

---

## 11. Run final validation

Run the final validation:

```bash
python3 -m experiments.validate_final_thesis_results
```

To save the full terminal output for thesis documentation, run:

```bash
python3 -m experiments.validate_final_thesis_results 2>&1 | tee outputs/final_recommendations/final_validation_terminal_output.txt
```

The final validation performs the following checks:

1. Loads all actual results from SQLite.
2. Keeps one actual row per scenario and configuration ID.
3. Loads the predicted recommendation CSV files.
4. Checks whether all expected configurations are available.
5. Merges predicted and actual results by configuration ID.
6. Calculates prediction MAE and RMSE.
7. Calculates Pearson and Spearman correlation.
8. Calculates top-10 overlap.
9. Checks whether the predicted best configuration is also actually good.
10. Calculates recommendation regret.
11. Checks external-data usefulness:
    - weather for electricity
    - social data and metadata for Pokémon

The validation writes:

```text
outputs/final_recommendations/final_validation_summary.csv
```

---

## 12. Expected final validation result

A successful final validation should include:

```text
Overall completeness passed: True
```

The final successful run produced this summary:

| Scenario | Completeness | Prediction MAE | Prediction RMSE | Pearson | Spearman | Top-10 overlap | Actual best config | Predicted best config | Predicted best actual rank | Recommendation regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| electricity | True | 3.405435 | 4.315151 | 0.999044 | 0.993970 | 2 | 334 | 334 | 1 | 0.0 |
| pokemon | True | 6.194975 | 12.477004 | 0.994008 | 0.977074 | 8 | 88 | 88 | 1 | 0.0 |

External-data usefulness result:

| Scenario | External source | Predicted gain | Actual gain | Predicted useful? | Actually useful? |
|---|---|---:|---:|---|---|
| electricity | weather | 4.5244 | 4.5964 | True | True |
| pokemon | social/YouTube | 2.5271 | 2.0069 | True | True |
| pokemon | metadata | -2.0759 | -5.0038 | False | False |

Interpretation:

- The meta-model correctly selected the actual best configuration for both scenarios.
- Recommendation regret was zero for both scenarios.
- Weather was correctly predicted to be useful for electricity forecasting.
- Social/YouTube data was correctly predicted to be useful for Pokémon price forecasting.
- Metadata was correctly predicted not to improve the best Pokémon configuration in this experiment.

---

## 13. Important outputs

Save these files for thesis reporting and reproducibility:

```text
data/database/final_experiment.sqlite
outputs/meta_model.pkl
outputs/meta_feature_columns.pkl
outputs/meta_feature_importance.csv
outputs/final_recommendations/electricity_all_recommendations.csv
outputs/final_recommendations/electricity_top_10_recommendations.csv
outputs/final_recommendations/pokemon_all_recommendations.csv
outputs/final_recommendations/pokemon_top_10_recommendations.csv
outputs/final_recommendations/final_validation_summary.csv
```

Optional but recommended:

```text
outputs/final_recommendations/final_validation_terminal_output.txt
```

This file is created when final validation is run with `tee`:

```bash
python3 -m experiments.validate_final_thesis_results 2>&1 | tee outputs/final_recommendations/final_validation_terminal_output.txt
```

---

## 14. Troubleshooting

### Command stores into MySQL instead of SQLite

Cause: the database backend in `forecast_meta/config.py` is still configured as `mysql`.

Fix directly in `forecast_meta/config.py`:

```python
DB_BACKEND = "sqlite"
SQLITE_DB_PATH = "data/database/final_experiment.sqlite"
```

Verify:

```bash
python3 - <<'PY'
from forecast_meta.storage import get_database_backend, get_database_url
print(get_database_backend())
print(get_database_url())
PY
```

### Validation says actual DB rows are zero

This usually means one of the following:

1. Experiments were stored in MySQL, not SQLite.
2. Experiments were stored in a different SQLite file.
3. The relevant scenario was not run yet.
4. The validation script is reading the wrong database file.

Check:

```bash
sqlite3 data/database/final_experiment.sqlite "
SELECT scenario, COUNT(*), COUNT(DISTINCT config_id)
FROM performance
GROUP BY scenario;
"
```

### XGBoost prints an old glibc warning

This warning does not stop the experiment. It is an environment warning from the installed XGBoost package. The experiment can still finish successfully.

### Recommendation file not found

Run recommendation generation again:

```bash
python3 -m experiments.generate_final_recommendations_fast --scenario both
```

### Completeness fails because some config IDs are missing

Check how many distinct config IDs exist:

```bash
sqlite3 data/database/final_experiment.sqlite "
SELECT scenario, COUNT(DISTINCT config_id)
FROM performance
GROUP BY scenario;
"
```

Expected:

```text
electricity | 360
pokemon     | 180
```

If a scenario has fewer distinct configs, rerun the missing range.

---

## 15. Complete command overview

Use this section as the compact final workflow after the repository and data files are ready.

```bash
cd apriori-forecast-meta-learning

# Optional clean start
# rm -f data/database/final_experiment.sqlite

# Verify SQLite backend
python3 - <<'PY'
from forecast_meta.storage import get_database_backend, get_database_url
print("Backend:", get_database_backend())
print("Database URL:", get_database_url())
PY
```

### 15.1 All-at-once experiment commands

```bash
python3 -m experiments.run_experiment --scenario pokemon
python3 -m experiments.run_experiment --scenario electricity
```

### 15.2 Range-based experiment commands

Use `--start` and `--end` if the full run should be split into smaller ranges.

```bash
# Pokémon: 180 configs
python3 -m experiments.run_experiment --scenario pokemon --start 0 --end 60
python3 -m experiments.run_experiment --scenario pokemon --start 60 --end 120
python3 -m experiments.run_experiment --scenario pokemon --start 120 --end 180

# Electricity: 360 configs
python3 -m experiments.run_experiment --scenario electricity --start 0 --end 60
python3 -m experiments.run_experiment --scenario electricity --start 60 --end 120
python3 -m experiments.run_experiment --scenario electricity --start 120 --end 180
python3 -m experiments.run_experiment --scenario electricity --start 180 --end 240
python3 -m experiments.run_experiment --scenario electricity --start 240 --end 300
python3 -m experiments.run_experiment --scenario electricity --start 300 --end 360
```

### 15.3 Verification, meta-model, recommendations, and validation

```bash
# Check counts
sqlite3 data/database/final_experiment.sqlite "
SELECT scenario, COUNT(*), COUNT(DISTINCT config_id)
FROM performance
GROUP BY scenario;
"

# Train meta-model on all available data
python3 -m forecast_meta.meta_model

# Generate recommendations
python3 -m experiments.generate_final_recommendations_fast --scenario both

# Validate final thesis results and save terminal output
python3 -m experiments.validate_final_thesis_results 2>&1 | tee outputs/final_recommendations/final_validation_terminal_output.txt
```

---
