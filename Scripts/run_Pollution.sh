#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path Multivariate_pollution_processed.csv \
  --model_id Pollution \
  --model S_Mamba \
  --data custom \
  --features MS \
  --target pollution \
  --seq_len 96 \
  --label_len 12 \
  --pred_len 1 \
  --e_layers 2 \
  --enc_in 8\
  --dec_in 8 \
  --c_out 1 \
  --des 'Exp' \
  --d_model 128 \
  --d_ff 1024 \
  --d_state 64 \
  --train_epochs 15 \
  --batch_size 64 \
  --learning_rate 0.0001 \
  --itr 1 \
  --data_split_strategy manual \
  --offset 0 \
  --num_train_steps 5108 \
  --num_val_steps 714 \
  --num_test_steps 100 \
  --test_stride 1\
  --freq h \
  --norm MinMax \
  --inverse \
  --dropout 0.3 \
