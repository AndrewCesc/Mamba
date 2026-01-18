#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path DailyDelhiClimateTrain_processed.csv \
  --model_id DailyDelhiClimate \
  --model S_Mamba \
  --data custom \
  --features MS \
  --target meantemp \
  --seq_len 7 \
  --label_len 4 \
  --pred_len 1 \
  --e_layers 4 \
  --enc_in 4\
  --dec_in 4 \
  --c_out 1 \
  --des 'Exp' \
  --d_model 256 \
  --d_ff 1024 \
  --d_state 8 \
  --train_epochs 50 \
  --patience 5 \
  --dropout 0.05 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --itr 1 \
  --data_split_strategy auto \
  --offset 0 \
  --test_stride 1\
  --freq d \
  --norm MinMax \
  --inverse \
  --train_epochs 3 \
 