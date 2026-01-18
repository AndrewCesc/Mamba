#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path DailyDelhiClimateTrain_processed.csv \
  --model_id DailyDelhiClimate \
  --model PatchMixer \
  --data custom \
  --features MS \
  --target meantemp \
  --seq_len 120 \
  --label_len 30 \
  --pred_len 30 \
  --e_layers 2 \
  --enc_in 4\
  --dec_in 4 \
  --c_out 1 \
  --des 'Exp' \
  --d_model 128 \
  --d_ff 256 \
  --d_state 8 \
  --train_epochs 10 \
  --batch_size 32 \
  --learning_rate 0.01 \
  --itr 1 \
  --data_split_strategy auto \
  --offset 0 \
  --test_stride 30\
  --freq d \
  --norm Standard \
  --patch_len 8 \
  --patch_stride 4 \
  --mixer_kernel_size 16 \
  --head_dropout 0 \
  --inverse \