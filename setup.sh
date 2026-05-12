# setup.sh

#!/bin/bash

echo "🚀 Setting up project..."

# Create virtual environment
python3 -m venv venv

# Activate (Linux/macOS)
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt

# Create folders if missing
mkdir -p outputs
# mkdir -p data/pokemon
# mkdir -p data/electricity

echo "✅ Setup complete!"
echo "👉 Run: source venv/bin/activate"
echo "👉 Then: ./run.sh"