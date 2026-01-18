#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

echo "Running Model Comparison for DailyDelhiClimate dataset"
echo "===================================================="

python -u compare_models.py \
  --results_dir ./results/ \
  --model_id DailyDelhiClimate \
  --models DailyDelhiClimate_S_Mamba_sl120_pl30_0 DailyDelhiClimate_SeasonalNaive \
  --output_dir ./comparison_results/ \
  --test_data_path ./dataset/DailyDelhiClimateTest_processed.csv

echo "Model comparison completed!"
