#!/bin/bash
# Example accelerate launch script.
# Usage: bash scripts/launch_accelerate.sh [path_to_accelerate_config]
CONFIG=${1:-accelerate_config.yaml}
echo "Using accelerate config: $CONFIG"
# ensure virtualenv is activated and dependencies installed
# activate venv (if you use one): source .venv/bin/activate
accelerate launch --config_file $CONFIG src/train.py --config config.yaml --output_dir artifacts/lora_model
