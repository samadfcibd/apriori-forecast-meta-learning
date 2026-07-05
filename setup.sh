#!/usr/bin/env bash

set -euo pipefail

echo "============================================================"
echo "Setting up apriori-forecast-meta-learning"
echo "============================================================"

echo ""
echo "Step 1: Creating virtual environment"
python3 -m venv venv

echo ""
echo "Step 2: Upgrading pip"
venv/bin/python -m pip install --upgrade pip

echo ""
echo "Step 3: Installing Python dependencies"
venv/bin/python -m pip install -r requirements.txt

echo ""
echo "Step 4: Creating local output folders"
mkdir -p outputs
mkdir -p outputs/final_recommendations
mkdir -p outputs/failed_configs
mkdir -p data/database

echo ""
echo "============================================================"
echo "Setup complete"
echo "============================================================"
echo ""
echo "Activate the environment:"
echo ""
echo "  Bash/zsh:"
echo "    source venv/bin/activate"
echo ""
echo "  Fish:"
echo "    source venv/bin/activate.fish"
echo ""
echo "Then follow README.md to run the experiment."
echo ""
echo "Quick smoke test:"
echo "  python3 -m experiments.run_experiment --scenario pokemon --max-configs 1"
echo ""