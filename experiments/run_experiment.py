import uuid
import traceback
import time
import json
import os

from forecast_meta.etl import load_data
from forecast_meta.pipeline_gen import config_generator
from forecast_meta.forecaster import evaluate_pipeline
from forecast_meta.storage import store_results


def make_config_json_safe(config):
    safe = {}

    for key, value in config.items():
        if key == "model":
            safe[key] = str(value)
        else:
            try:
                json.dumps(value)
                safe[key] = value
            except TypeError:
                safe[key] = str(value)

    return safe


def run_experiment(
    scenario: str,
    max_configs: int = None,
    allowed_models: list = None,
    start_config: int = None,
    end_config: int = None,
    experiment_id: str = None
):
    if experiment_id is None:
        experiment_id = str(uuid.uuid4())

    print("=" * 80)
    print("Starting experiment")
    print(f"Scenario: {scenario}")
    print(f"Experiment ID: {experiment_id}")
    print(f"Batch start_config: {start_config}")
    print(f"Batch end_config: {end_config}")
    print("=" * 80)

    df, report = load_data(scenario, return_report=True)

    configs = config_generator(scenario)

    if allowed_models is not None:
        configs = [
            c for c in configs
            if c["model_name"] in allowed_models
        ]

    total_configs_before_batching = len(configs)

    if start_config is not None or end_config is not None:
        start = start_config if start_config is not None else 0
        end = end_config if end_config is not None else len(configs)

        configs = configs[start:end]

    elif max_configs is not None:
        configs = configs[:max_configs]

    print(f"Total available configurations: {total_configs_before_batching}")
    print(f"Configurations selected for this run: {len(configs)}")

    print(f"Generated {len(configs)} configurations.")
    # exit()

    # os.makedirs("outputs/configs", exist_ok=True)

    # safe_configs = [
    #     make_config_json_safe(c)
    #     for c in configs
    # ]

    # config_path = f"outputs/configs/{experiment_id}_configs.json"

    # with open(config_path, "w") as f:
    #     json.dump(safe_configs, f, indent=2)

    # print(f"Saved config list to: {config_path}")

    results = []
    failed = []

    for i, config in enumerate(configs, start=1):
        print("-" * 80)
        print(
            f"Running config {i}/{len(configs)} | "
            f"config_id={config['id']} | "
            f"model={config['model_name']}"
        )

        start_time = time.time()

        try:
            result = evaluate_pipeline(
                config=config,
                data_df=df,
                experiment_id=experiment_id
            )

            runtime_seconds = time.time() - start_time
            result["runtime_seconds"] = runtime_seconds

            results.append(result)

            print(
                f"SUCCESS | RMSE={result['rmse']:.4f} | "
                f"Baseline={result['baseline_rmse']:.4f} | "
                f"Delta={result['delta_rmse']:.4f} | "
                f"Delta%={result['delta_rmse_pct']:.2f}% | "
                f"Runtime={runtime_seconds:.2f}s"
            )

        except Exception as e:
            runtime_seconds = time.time() - start_time

            failed.append({
                "config_id": config["id"],
                "model_name": config["model_name"],
                "runtime_seconds": runtime_seconds,
                "error": str(e),
            })

            print(f"FAILED config_id={config['id']}: {e}")
            traceback.print_exc()

    print("=" * 80)
    print("Experiment finished.")
    print(f"Successful configs: {len(results)}")
    print(f"Failed configs: {len(failed)}")
    print("=" * 80)

    store_results(results)

    if failed:
        os.makedirs("outputs/failed_configs", exist_ok=True)
        failed_path = f"outputs/failed_configs/{experiment_id}_failed.json"

        with open(failed_path, "w") as f:
            json.dump(failed, f, indent=2)

        print(f"Saved failed configs to: {failed_path}")

    print("DONE")


if __name__ == "__main__":
    run_experiment(
        scenario="electricity",
        allowed_models=["ridge", "random_forest", "xgboost"]
    )