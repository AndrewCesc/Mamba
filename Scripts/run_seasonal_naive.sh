#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

echo "Running Seasonal Naive Forecasting for DailyDelhiClimate dataset"
echo "================================================================"
echo "Using samples from index 1050 to 1462"
echo "For each sample, using the value from the same date in the previous year as prediction"

python -u seasonal_naive_simple.py \
  --model_id DailyDelhiClimate \
  --root_path ./dataset/ \
  --data_path DailyDelhiClimateTrain_processed.csv \
  --target meantemp \
  --start_idx 1191 \
  --end_idx 1462 \
  --output_dir ./results/ \
  --save_plots True

echo "Seasonal Naive Forecasting completed!"
