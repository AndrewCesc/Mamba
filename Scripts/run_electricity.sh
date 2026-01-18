#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

python -u predict.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path AEP_hourly_processed.csv \
  --model_id AEP_hourly_processed_96_96 \
  --model S_Mamba \
  --data custom \
  --features S \
  --target AEP_MW \
  --seq_len 96 \
  --label_len 36 \
  --pred_len 24 \
  --e_layers 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 512 \
  --d_ff 512 \
  --d_state 32 \
  --train_epochs 10 \
  --batch_size 32 \
  --learning_rate 0.0001 \
  --itr 1 \
  --data_split_strategy manual \
  --offset 3209 \
  --num_train_steps 11826 \
  --num_val_steps 1314 \
  --num_test_steps 288 \
  --test_stride 24 \
  --norm Standard \
  --inverse \
  --mode predict \
