#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

python -u predict.py \
  --mode predict \
  --is_training 5 \
  --root_path ./dataset/ \
  --data_path DailyDelhiClimateTest_processed.csv \
  --model_id DailyDelhiClimate \
  --model S_Mamba \
  --data custom \
  --features MS \
  --target meantemp \
  --seq_len 120 \
  --label_len 30 \
  --pred_len 30 \
  --e_layers 4 \
  --enc_in 4\
  --dec_in 4 \
  --c_out 1 \
  --des 'Exp' \
  --d_model 256 \
  --d_ff 1024 \
  --d_state 8 \
  --train_epochs 50 \
  --batch_size 16 \
  --dropout 0.05 \
  --learning_rate 0.001 \
  --itr 1 \
  --data_split_strategy auto \
  --offset 0 \
  --test_stride 30 \
  --freq d \
  --inverse \