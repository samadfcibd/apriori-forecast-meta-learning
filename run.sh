#run.sh

#!/bin/bash

echo "▶ Running full experiment..."

# Activate env
source venv/bin/activate

# Set project root for imports
export PYTHONPATH=.

# Run experiment
python -m experiments.run_experiment

echo "✅ Experiment finished!"

#!/bin/bash

# echo "▶ Running full experiment..."
# source venv/bin/activate
# export PYTHONPATH=.
# python -m experiments.run_experiment
# python -m forecast_meta.meta_model
# python -m tests.test_recommender
# echo "✅ Experiment finished!"