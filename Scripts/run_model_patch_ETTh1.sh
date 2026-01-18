#!/bin/bash

# Change to directory containing this script, even when run via bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

python3 -u run.py \
  --is_training 1 \
  --data ETTh1 \
  --root_path ./dataset/ \
  --data_path ETTh1.csv \
  --model_id ETTh1 \
  --model PatchMixer \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --e_layers 1 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --d_model 256 \
  --d_state 2\
  --d_ff 256\
  --itr 1\
  --learning_rate 0.001 \
  --batch_size 16 \
  --patch_len 16 \
  --patch_stride 8 \
  --mixer_kernel_size 16 \
  --head_dropout 0 \
  --dropout 0.2 \
  --norm Standard \