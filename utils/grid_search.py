import numpy as np
import torch
import random
from itertools import product
from typing import Dict, List, Any, Tuple
import logging
# Configure file logger
logger = logging.getLogger('grid_search')
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler('grid_search.log')
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)

def run_grid_search(args, Exp):
    # if args.model=='S_Mamba':
    #       param_grid = {
    #         'd_model': [64, 128, 256],
    #           'learning_rate': [1e-4, 1e-3, 5e-3, 1e-2],
    #           'batch_size': [8, 16, 32],
    #           'e_layers': [1, 2, 3],
    #           'd_state': [2,8,16],
    #           'd_ff': [128, 256, 512],
    #       }
    #Alternative S_Mamba configuration (commented out)
    
    if args.model=='S_Mamba':
          param_grid = {
            'd_model': [256],
              'learning_rate': [1e-4, 1e-3, 5e-3],
              'batch_size': [16, 32],
              'e_layers': [1, 2, 3],
              'd_state': [2,8,16],
              'd_ff': [256, 512],
          }
    
    #Alternative S_Mamba configuration (commented out)
    #if args.model=='S_Mamba':
    #      param_grid = {
    #        'd_model': [256, 512],
    #          'learning_rate': [1e-3, 5e-3, 1e-2],
    #          'batch_size': [16,32],
    #          'e_layers': [ 3,4,5],
    #          'd_state': [8,16],
    #          'd_ff': [512,1024],
    #      } 

    elif args.model=='PatchMixer':
        param_grid = {
            'patch_len':         [8, 16, 32],
            'stride':            [4, 8, 16],
            'mixer_kernel_size': [4, 8, 16],
            'head_dropout':      [0.0, 0.1, 0.2],
            'learning_rate': [1e-4,1e-3,1e-2],
        }
    
    else:
        logger.error('MODEL NAME ERROR!!!!!!')
        
    # For quick testing if needed (commented out):
    # param_grid = {
    #         'd_model': [64,128],
    #         'learning_rate': [5e-5],
    #         'batch_size': [8],
    #         'e_layers': [1],
    #         'dropout': [0],
    #         'moving_avg': [25],
    #         'd_state': [16],
    #         'd_ff': [128],
    #     }
      
      
        
    keys, values = zip(*param_grid.items())
    combinations = list(product(*values))

    best_rmse = float('inf')
    best_std = float('inf')
    best_params = None
    
    logger.info(f"Starting grid search with {len(combinations)} parameter combinations")
    
    for combo_idx, combo in enumerate(combinations):
        # Update args with current hyperparameter combination
        current_params = dict(zip(keys, combo))
        for key, value in current_params.items():
            setattr(args, key, value)
            
        # Print current configuration
        logger.info(f"Testing combination {combo_idx+1}/{len(combinations)}:")
        for key, value in current_params.items():
            logger.info(f"  {key}: {value}")
            
        # Run multiple iterations to get statistical significance
        combo_rmses = []
        
        for iter_idx in range(args.itr):
            # Create a unique setting identifier
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.factor,
                args.embed,
                args.distil,
                args.des,
                args.class_strategy, 
                f"grid{combo_idx}_run{iter_idx}"
            )
            
            # Create experiment instance
            exp = Exp(args)
            
            # Train model
            logger.info(f'Start training: {setting}')
            exp.train(setting)
            
            # Test model
            logger.info(f'Testing: {setting}')
            rmse, _, _ = exp.test(setting)
            combo_rmses.append(rmse)
            logger.info(f'Run {iter_idx+1}/{args.itr} RMSE: {rmse:.4f}')
            
            # Clear GPU memory
            torch.cuda.empty_cache()
            
        # Calculate statistics
        avg_rmse = np.mean(combo_rmses)
        std_rmse = np.std(combo_rmses)
        logger.info(f'Average RMSE: {avg_rmse:.4f} ± {std_rmse:.4f}')
        
        # Check if this is the best combination
        if avg_rmse < best_rmse:
            best_rmse = avg_rmse
            best_std = std_rmse
            best_params = current_params.copy()
            logger.info('New best combination found!')
    
    # Print final results
    logger.info("=== Grid Search Results ===")
    logger.info(f'Best average RMSE: {best_rmse:.4f} ± {best_std:.4f}')
    logger.info("Best parameters:")
    for k, v in best_params.items():
        logger.info(f'  {k}: {v}')
    
    return best_params, best_rmse, best_std