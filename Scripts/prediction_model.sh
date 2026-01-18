#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

python3 -u predict.py \
  --mode predict \
  --is_training 1 \
  --data custom \
  --root_path ../dataset/ \
  --data_path dataset_Hh_prediction.csv \
  --model_id pv \
  --model S_Mamba \
  --features MS \
  --target RS \
  --freq h \
  --night_mask False \
  --norm MinMax \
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
  --test_stride 168 \
  --data_split_strategy manual \
  --inverse \