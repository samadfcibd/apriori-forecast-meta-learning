from forecast_meta.etl import load_data
from forecast_meta.pipeline_gen import config_generator
from forecast_meta.forecaster import evaluate_pipeline
from forecast_meta.storage import store_results

results = []

df = load_data("electricity")

configs = config_generator("electricity")

for config in configs:

    print(f"Running config {config['id']}")

    try:
        result = evaluate_pipeline(config, df)

        results.append(result)

        print(result)

    except Exception as e:
        print("FAILED:", e)

# store_results(results, db_path="outputs/performance.db")
store_results(results)

print("DONE")