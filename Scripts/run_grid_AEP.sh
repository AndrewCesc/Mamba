#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

python3 -u run.py \
  --is_training 4 \
  --data custom \
  --root_path ./dataset/ \
  --data_path AEP_hourly_processed.csv \
  --model_id AEP_grid \
  --model S_Mamba \
  --features S \
  --target AEP_MW \
  --freq h \
  --seq_len 24 \
  --label_len 12 \
  --pred_len 24 \
  --e_layers 3 \
  --enc_in 1 \
  --dec_in 1 \
  --c_out 1 \
  --des 'Exp' \
  --d_model 256 \
  --d_state 2 \
  --d_ff 128 \
  --itr 3 \
  --learning_rate 0.001 \
  --data_split_strategy manual \
  --offset 2209 \
  --num_train_steps 1971 \
  --num_val_steps 219 \
  --num_test_steps 144 \
  --test_stride 24 \
  --norm MinMax \
  --inverse \
  --batch_size 32 \
