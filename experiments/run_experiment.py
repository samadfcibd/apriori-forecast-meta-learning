import argparse
import json
import os
import time
import traceback
import uuid

from forecast_meta.etl import load_data
from forecast_meta.pipeline_gen import config_generator
from forecast_meta.forecaster import evaluate_pipeline
from forecast_meta.storage import (
    store_results,
    get_database_backend,
    get_database_url,
)
from forecast_meta.config import (
    SCENARIO_ELECTRICITY,
    SCENARIO_POKEMON,
    MODEL_NAMES,
)


SUPPORTED_SCENARIOS = [
    SCENARIO_ELECTRICITY,
    SCENARIO_POKEMON,
]


def make_config_json_safe(config):
    """
    Convert a config dictionary into a JSON-safe dictionary.
    This is mainly useful if failed/debug configs need to be written to disk.
    """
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


def normalize_allowed_models(models_arg):
    """
    Convert a comma-separated model list into a Python list.

    Examples:
        None -> all models from config.py
        "ridge,random_forest" -> ["ridge", "random_forest"]
    """
    if models_arg is None:
        return MODEL_NAMES

    models = [
        model.strip()
        for model in models_arg.split(",")
        if model.strip()
    ]

    unknown = sorted(set(models) - set(MODEL_NAMES))

    if unknown:
        raise ValueError(
            f"Unknown model(s): {unknown}. "
            f"Allowed models: {MODEL_NAMES}"
        )

    return models


def validate_config_range(start_config, end_config, total_configs):
    """
    Validate optional batch boundaries.
    The interval is Python-style: [start_config, end_config).
    """
    if start_config is None and end_config is None:
        return

    start = 0 if start_config is None else start_config
    end = total_configs if end_config is None else end_config

    if start < 0:
        raise ValueError("start_config must be >= 0")

    if end < 0:
        raise ValueError("end_config must be >= 0")

    if start > end:
        raise ValueError(
            f"Invalid config range: start={start}, end={end}. "
            "Start must be <= end."
        )

    if start > total_configs:
        raise ValueError(
            f"start_config={start} is larger than total configs "
            f"({total_configs})."
        )

    if end > total_configs:
        raise ValueError(
            f"end_config={end} is larger than total configs "
            f"({total_configs})."
        )


def run_experiment(
    scenario: str,
    max_configs: int = None,
    allowed_models: list = None,
    start_config: int = None,
    end_config: int = None,
    experiment_id: str = None,
):
    """
    Run forecasting experiments for one scenario.

    Modes:
        1. Full scenario run:
           run_experiment(scenario="pokemon")

        2. Limited test run:
           run_experiment(scenario="pokemon", max_configs=5)

        3. Batch run:
           run_experiment(scenario="pokemon", start_config=0, end_config=60)

    experiment_id identifies the experiment whose rows are stored in the
    performance table.

    For final thesis runs, all batches from both scenarios must use the
    same FINAL_EXPERIMENT_ID. The final meta-model and validation scripts
    are restricted to that experiment ID so that development runs cannot
    enter the final results.
    """
    scenario = scenario.strip().lower()

    if scenario not in SUPPORTED_SCENARIOS:
        raise ValueError(
            f"Unknown scenario: {scenario}. "
            f"Use one of: {SUPPORTED_SCENARIOS}."
        )

    if max_configs is not None and (start_config is not None or end_config is not None):
        raise ValueError(
            "Use either --max-configs or --start/--end, not both."
        )

    if max_configs is not None and max_configs < 0:
        raise ValueError("max_configs must be >= 0")

    if allowed_models is None:
        allowed_models = MODEL_NAMES

    if experiment_id is None:
        experiment_id = str(uuid.uuid4())
        experiment_id_source = "auto-generated"
    else:
        experiment_id_source = "provided"

    print("=" * 80)
    print("Starting experiment")
    print(f"Scenario: {scenario}")
    print(f"Experiment ID: {experiment_id} ({experiment_id_source})")
    print(f"Database backend: {get_database_backend()}")
    print(f"Database URL: {get_database_url(mask_password=True)}")
    print(f"Allowed models: {allowed_models}")
    print(f"Batch start_config: {start_config}")
    print(f"Batch end_config: {end_config}")
    print(f"Max configs: {max_configs}")
    print("=" * 80)

    df, report = load_data(scenario, return_report=True)

    configs = config_generator(scenario)

    if allowed_models is not None:
        configs = [
            config
            for config in configs
            if config["model_name"] in allowed_models
        ]

    total_configs_before_selection = len(configs)

    validate_config_range(
        start_config=start_config,
        end_config=end_config,
        total_configs=total_configs_before_selection,
    )

    if start_config is not None or end_config is not None:
        start = start_config if start_config is not None else 0
        end = end_config if end_config is not None else len(configs)
        configs = configs[start:end]

    elif max_configs is not None:
        configs = configs[:max_configs]

    print(f"Total available configurations: {total_configs_before_selection}")
    print(f"Configurations selected for this run: {len(configs)}")
    print(f"Generated {len(configs)} configurations.")

    results = []
    failed = []

    for i, config in enumerate(configs, start=1):
        print("-" * 80)
        print(
            f"Running config {i}/{len(configs)} | "
            f"config_id={config['id']} | "
            f"scenario={config['scenario']} | "
            f"model={config['model_name']}"
        )

        start_time = time.time()

        try:
            result = evaluate_pipeline(
                config=config,
                data_df=df,
                experiment_id=experiment_id,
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

        except Exception as exc:
            runtime_seconds = time.time() - start_time

            failed.append({
                "config_id": config["id"],
                "scenario": config.get("scenario"),
                "model_name": config["model_name"],
                "runtime_seconds": runtime_seconds,
                "error": str(exc),
            })

            print(f"FAILED config_id={config['id']}: {exc}")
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


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run forecasting experiment configurations for one scenario. "
            "Can run all configs, a limited number of configs, or a batch range."
        )
    )

    parser.add_argument(
        "--scenario",
        choices=SUPPORTED_SCENARIOS,
        default=SCENARIO_ELECTRICITY,
        help="Scenario to run. Default: electricity.",
    )

    parser.add_argument(
        "--max-configs",
        type=int,
        default=None,
        help="Optional maximum number of configurations to run for testing.",
    )

    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help=(
            "Optional start config index for a batch run. "
            "Uses Python slicing, inclusive start."
        ),
    )

    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help=(
            "Optional end config index for a batch run. "
            "Uses Python slicing, exclusive end."
        ),
    )

    parser.add_argument(
        "--experiment-id",
        default=None,
        help=(
            "Optional experiment ID stored with the result rows. "
            "If omitted, a UUID is generated automatically."
        ),
    )

    parser.add_argument(
        "--models",
        default=None,
        help=(
            "Optional comma-separated model names. "
            "Default: all models from config.py. "
            "Example: ridge,random_forest,xgboost"
        ),
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run_experiment(
        scenario=args.scenario,
        max_configs=args.max_configs,
        allowed_models=normalize_allowed_models(args.models),
        start_config=args.start,
        end_config=args.end,
        experiment_id=args.experiment_id,
    )