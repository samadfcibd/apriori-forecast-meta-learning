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