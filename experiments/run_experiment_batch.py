import argparse

from experiments.run_experiment import run_experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--scenario", default="electricity")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--experiment-id", required=True)

    args = parser.parse_args()

    run_experiment(
        scenario=args.scenario,
        allowed_models=["ridge", "random_forest", "xgboost"],
        start_config=args.start,
        end_config=args.end,
        experiment_id=args.experiment_id
    )