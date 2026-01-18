#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

python3 -u run.py \
  --is_training 4 \
  --root_path ./dataset/ \
  --data_path DailyDelhiClimateTrain_processed.csv \
  --model_id DailyDelhiClimateTrain \
  --model S_Mamba \
  --data custom \
  --features MS \
  --target meantemp \
  --seq_len 120 \
  --label_len 30 \
  --pred_len 30 \
  --e_layers 1 \
  --enc_in 4\
  --dec_in 4 \
  --c_out 1 \
  --des 'Exp' \
  --d_model 256 \
  --d_state 2 \
  --d_ff 256 \
  --itr 3 \
  --learning_rate 0.00007 \
  --data_split_strategy auto \
  --offset 0 \
  --norm Standard \
  --freq d \
  --inverse \
 
