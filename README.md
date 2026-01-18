# S-Mamba: Time Series Forecasting with State Space Models

S-Mamba is a time series forecasting framework that uses Script files containing all hyperparameters for model training and evaluation.

## Quick Start

### 1. Dataset Setup
Place your CSV dataset in the `dataset/` subfolder:
- **Location**: `S-D-Mamba_andrea/dataset/`
- **Format**: CSV file with the first column named `"date"`

### 2. Create a Training Script
Create a new script file in `S-D-Mamba_andrea/Scripts/` with the template below. Customize parameters based on your dataset and requirements.

#### Script Template (`train_model.sh`)

```bash
#!/bin/bash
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
  --norm MinMax \
  --offset 5832 \
  --num_train_steps 696 \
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
  --d_state 16 \
  --d_ff 512 \
  --itr 1 \
  --learning_rate 0.0001 \
  --batch_size 16 \
  --test_stride 24 \
  --data_split_strategy manual \
  --inverse
```

### 3. Parameter Configuration

#### Essential Parameters

| Parameter | Description | Example |
|-----------|-------------|---------|
| `--is_training` | Training mode: `1`=train & test, `3`=train & evaluate (best/worst seed), `4`=grid search | `1` |
| `--data_path` | Name of your dataset CSV file | `Dataset_Hh.csv` |
| `--model_id` | Model identifier | `pv` |
| `--features` | Forecasting task: `M`=multivariate, `S`=univariate, `MS`=multivariate predict single | `MS` |
| `--target` | Target variable name (for S or MS modes) | `RS` |
| `--freq` | Time frequency: `s`=secondly, `t`=minutely, `h`=hourly, `d`=daily, `w`=weekly, `m`=monthly | `h` |
| `--norm` | Normalization type | `MinMax` or `Standard` |
| `--data_split_strategy` | `auto` (80/20 split) or `manual` (use num_train/val/test_steps) | `manual` |

#### Data Split Parameters

| Parameter | Description | Example |
|-----------|-------------|---------|
| `--num_train_steps` | Number of training samples | `696` |
| `--num_val_steps` | Number of validation samples | `24` |
| `--num_test_steps` | Number of test samples | `24` |
| `--seq_len` | Input window size | `24` |
| `--label_len` | Label window size (set equal to `seq_len`) | `24` |
| `--pred_len` | Prediction horizon | `24` |
| `--test_stride` | **Must equal `pred_len`** | `24` |

#### Model Hyperparameters (S-Mamba)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--e_layers` | Number of encoder layers | `1` |
| `--d_model` | Model dimension | `256` |
| `--d_state` | State dimension | `16` |
| `--d_ff` | Feed-forward dimension | `512` |
| `--learning_rate` | Learning rate | `0.0001` |
| `--batch_size` | Batch size | `16` |

#### Optional Flags

| Parameter | Description |
|-----------|-------------|
| `--inverse` | Compute metrics on denormalized values |
| `--night_mask` | Apply night masking (for solar/energy data) |
| `--itr` | Number of iterations (use with `is_training=3`) |

For additional parameters, see the parser section in `run.py`.

### 4. Running the Model

#### On Windows with WSL:

```bash
# Open WSL terminal
wsl

# Navigate to project directory
cd /mnt/c/Users/Asus/OneDrive/Desktop/S-D-Mamba_andrea

# Activate virtual environment (adjust path as needed)
source /path/to/venv/bin/activate

# Run your training script
bash /mnt/c/Users/Asus/OneDrive/Desktop/S-D-Mamba_andrea/Scripts/train_model.sh
```

## Project Structure

```
S-D-Mamba_andrea/
├── dataset/                    # Data files (CSV format)
├── Scripts/                    # Training scripts
├── checkpoints/                # Trained model checkpoints
├── results/                    # Evaluation results
├── model/                      # Model definitions
├── layers/                     # Model layers
├── data_provider/              # Data loading utilities
└── run.py                      # Main training entry point
```

## Tips

- Ensure `--test_stride` equals `--pred_len` for correct test set evaluation
- Use `--inverse` flag to evaluate on original data scale
- For multiple experimental runs, set `--is_training 3` and adjust `--itr`
- Check `run.py` for additional hyperparameters not listed here