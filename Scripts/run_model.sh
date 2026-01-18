#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

python3 -u run.py \
  --is_training 1 \
  --data custom \
  --root_path ./dataset/ \
  --data_path Dataset_Hh.csv \
  --model_id pv \
  --model S_Mamba \
  --features MS \
  --target RS \
  --freq h \
  --night_mask True \
  --norm MinMax \
  --offset 5832 \
  --num_train_steps 696\
  --num_val_steps 24 \
  --num_test_steps 24 \
  --seq_len 24 \
  --label_len 24 \
  --pred_len 24 \
  --e_layers 1 \
  --enc_in 3 \
  --dec_in 3 \
  --c_out 1 \
  --des 'Exp' \
  --d_model 256 \
  --d_state 16\
  --d_ff 512 \
  --itr 1 \
  --learning_rate 0.0001 \
  --batch_size 16 \
  --test_stride 24 \
  --data_split_strategy manual \
  --inverse \