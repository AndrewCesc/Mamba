import argparse
import torch
from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast
from experiments.exp_long_term_forecasting_partial import Exp_Long_Term_Forecast_Partial
import random
import numpy as np
from utils.plot_utils import plot_forecast, plot_combined, visual_full
from utils.grid_search import run_grid_search
from itertools import product
import os
from utils.preprocess import preprocess_data


if __name__ == '__main__':

    file_path = '/mnt/d/Time-series-prediction/Tsf/Time-series-prediction/S-D-Mamba/dataset/AEP_inference.csv'
    model_path = '/mnt/d/Time-series-prediction/Tsf/Time-series-prediction/S-D-Mamba/checkpoints/AEP_hourly_processed_96_96_S_Mamba_sl72_pl24_0/checkpoint.pth'
    processed_file_path = '/mnt/d/Time-series-prediction/Tsf/Time-series-prediction/S-D-Mamba/dataset/AEP_inference_processed.csv'
    Exp = Exp_Long_Term_Forecast
    import torch.multiprocessing

    torch.multiprocessing.set_sharing_strategy('file_system')

    if os.path.exists(model_path):
        print('model found')
        checkpoint = torch.load(model_path, map_location='cuda',weights_only=False)
        args = checkpoint['args']
        model_weights = checkpoint['model_state_dict']
        print(f"Arguments loaded from checkpoint: {model_path}")
        print(f"Loaded args: {args}")
    else:
        print({"error": "No model found"}), 500

    processed_data = preprocess_data(file_path)
    processed_data.to_csv(processed_file_path, index=False)

    args.root_path = os.path.dirname(processed_file_path)
    args.data_path = os.path.basename(processed_file_path)
    args.mode = 'predict'


    # setting record of experiments
    setting = f"{args.model_id}_{args.model}_sl{args.seq_len}_pl{args.pred_len}"

    Exp = Exp_Long_Term_Forecast

    torch.multiprocessing.set_sharing_strategy('file_system')
    exp = Exp(args)  # set experiments
    print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
    df=exp.predict( model_weights=model_weights)
    torch.cuda.empty_cache()
    print(df)
