import argparse
import torch
from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast
from experiments.exp_long_term_forecasting_partial import Exp_Long_Term_Forecast_Partial
import random
import numpy as np
from utils.plot_utils import plot_forecast, plot_combined, visual_full, plot_loss
from utils.grid_search import run_grid_search
from itertools import product
import os
import json 

if __name__ == '__main__':
    fix_seed = 2023
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='iTransformer')

    # basic config
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status: 1=train and test, 2=bho, 3=train and evaluate multiple times with best and worst seed, 4=grid search')
    parser.add_argument('--mode', type=str, default='training', help='model mode: training or predict')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='S_Mamba',
                        help='model name, options: [S_Mamba, PatchMixer ]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='custom', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/electricity/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='electricity.csv', help='data csv file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
    parser.add_argument('--checkpoints_on', type=str, default='False', help='whether to use model checkpoints')
    parser.add_argument('--save_model', type=str, default='True', help='whether to save the model after testing')

    # dataset border parameters
    parser.add_argument('--data_split_strategy', type=str, default='auto', help='data split strategy, if set to auto, the data will be split automatically based on the data length otherwise in manual it will be split based on num_train_steps, num_val_steps, and num_test_steps')
    parser.add_argument('--offset', type=int, default=0, help='offset for the first data point (default: (31+28+31)*24)')
    parser.add_argument('--num_train_steps', type=int, default=(30*4)*24, help='number of training steps (default: 29*24)')
    parser.add_argument('--num_val_steps', type=int, default=24*2, help='number of validation steps (default: 1*24)')
    parser.add_argument('--num_test_steps', type=int, default=24*2, help='number of testing steps (default: 1*24)')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length') # no longer needed in inverted Transformers
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--stride', type=int, default=1, help='stride length of the sliding window')
    parser.add_argument('--test_stride', type=int, default=1, help='stride length of the sliding window in the test set')
    parser.add_argument('--night_mask', type=str, default='False', help='compute the rmse only on the h of the day excluding night')
    
    # model define
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size') # applicable on arbitrary number of variates in inverted Transformers
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')
    parser.add_argument('--norm', type=str, default='Standard', help='normalization type: Standard or MinMax')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--batch__val_size', type=int, default=1, help='batch size of validation data')
    parser.add_argument('--full_batch', type=str,default='False',help='if set, use the entire trainset as one batch')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # iTransformer
    parser.add_argument('--exp_name', type=str, required=False, default='MTSF',
                        help='experiemnt name, options:[MTSF, partial_train]')
    parser.add_argument('--channel_independence', type=bool, default=False, help='whether to use channel_independence mechanism')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)
    parser.add_argument('--class_strategy', type=str, default='projection', help='projection/average/cls_token')
    parser.add_argument('--target_root_path', type=str, default='./data/electricity/', help='root path of the data file')
    parser.add_argument('--target_data_path', type=str, default='electricity.csv', help='data file')
    parser.add_argument('--efficient_training', type=bool, default=False, help='whether to use efficient_training (exp_name should be partial train)') # See Figure 8 of our paper for the detail
    parser.add_argument('--use_norm', type=int, default=True, help='use norm and denorm')
    parser.add_argument('--partial_start_index', type=int, default=0, help='the start index of variates for partial training, '
                                                                           'you can select [partial_start_index, min(enc_in + partial_start_index, N)]')
    parser.add_argument('--d_state', type=int, default=32, help='parameter of Mamba Block')
    

    #for PatchMix only
    parser.add_argument('--patch_len', type=int, default=16, help='patch length for PatchMixer model')
    parser.add_argument('--patch_stride', type=int, default=8, help='patch stride for PatchMixer model')  # Renamed to avoid conflict
    parser.add_argument('--mixer_kernel_size', type=int, default=8, help='patchmixer-kernel')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='head dropout')

    # ...existing code...
    args = parser.parse_args()
    '''
    hyperparameters_path = "/mnt/d/Time-series-prediction/Tsf/Time-series-prediction/S-D-Mamba/hyperparameters.json"
    if not os.path.exists(hyperparameters_path):
        hyperparameters_path = '/mnt/d/Time-series-prediction/Tsf/Time-series-prediction/S-D-Mamba/hyperparameters.json'
        print(f"SageMaker hyperparameters not found, using local: {hyperparameters_path}")

    if os.path.exists(hyperparameters_path):
        with open(hyperparameters_path, "r") as f:
            hyperparameters = json.load(f)

        args.features = hyperparameters.get("features", "MS")
        if args.features == 'S' or args.features == 'MS':
            args.target = hyperparameters.get("target")
        args.freq = hyperparameters.get("freq", "h")
        args.seq_len = int(hyperparameters.get("seq_len", 72))  # Valore di default: 30
        args.label_len = int(hyperparameters.get("label_len",(args.seq_len//2) ))  
        args.pred_len = int(hyperparameters.get("pred_len", 24))
        args.stride = int(hyperparameters.get("stride", 1))
        args.test_stride = int(hyperparameters.get("test_stride", 24))
        args.d_model = int(hyperparameters.get("d_model", 512))  # Valore di default: 512
        args.n_heads = int(hyperparameters.get("n_heads", 8))  # Valore di default: 8
        args.e_layers = int(hyperparameters.get("e_layers", 2))  # Valore di default: 2
        args.d_layers = int(hyperparameters.get("d_layers", 1))  # Valore di default: 1
        args.d_ff = int(hyperparameters.get("d_ff", 512))  # Valore di default: 512
        args.moving_avg = int(hyperparameters.get("moving_avg", 25))  # Valore di default: 25
        args.factor = int(hyperparameters.get("factor", 1))  # Valore di default: 1
        args.dropout = float(hyperparameters.get("dropout", 0.1))  # Valore di default: 0.1
        args.train_epochs = int(hyperparameters.get("train_epochs", 10))  # Valore di default: 10
        args.batch_size = int(hyperparameters.get("batch_size", 32))  # Valore di default: 32
        args.patience = int(hyperparameters.get("patience", 3))  # Valore di default: 3
        args.learning_rate = float(hyperparameters.get("learning_rate", 0.0001))  # Valore di default: 0.0001
        args.d_state = int(hyperparameters.get("d_state", 32))  # Valore di default: 32
        args.data_split_strategy = hyperparameters.get("data_split_strategy", "auto")
        args.offset = int(hyperparameters.get("offset", 0))
        if args.data_split_strategy == 'manual':
            args.num_train_steps = int(hyperparameters.get("num_train_steps", 1000))
            args.num_val_steps = int(hyperparameters.get("num_val_steps", 200))
            args.num_test_steps = int(hyperparameters.get("num_test_steps", 200))
        args.norm= hyperparameters.get("norm", "MinMax")

    else:
        print("No hyperparameters file found, using default values.")
    print(f"Training with {args.train_epochs} epochs and learning rate {args.learning_rate}")
    print(args)

    '''

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    #print('Args in experiment:')
    #print(args)

    if args.exp_name == 'partial_train': # See Figure 8 of our paper, for the detail
        Exp = Exp_Long_Term_Forecast_Partial
    else: # MTSF: multivariate time series forecasting
        Exp = Exp_Long_Term_Forecast
    import torch.multiprocessing

    torch.multiprocessing.set_sharing_strategy('file_system')

    if args.is_training==1:
        for ii in range(args.itr):
            '''setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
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
                args.class_strategy, ii)'''
            # setting record of experiments - simplified name
            print('seq and pred len',args.seq_len,args.pred_len)
            setting = f"{args.model_id}_{args.model}_sl{args.seq_len}_pl{args.pred_len}_{ii}"

            exp = Exp(args)  # set experiments
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            _,loss,vali,_=exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            rmse,preds,trues=exp.test(setting)

            if args.do_predict:
                print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.predict(setting, True)
            if args.night_mask == 'True':
                plot_forecast(trues, preds, 'forecasting_results.png',rmse)
                plot_loss(loss,'loss.png', vali_losses=vali)
            else:
                if args.features=='S' or args.features=='MS':
                    trues=trues.reshape(-1)
                    preds=preds.reshape(-1)
                    visual_full(trues, preds, 'forecasting_results_full.png',rmse)
                    plot_loss(loss,'loss.png', vali_losses=vali)
            torch.cuda.empty_cache()
    elif args.is_training == 2:
        for ii in range(args.itr):
            setting = f"{args.model_id}_{args.model}_pl{args.pred_len}_dm{args.d_model}_{ii}"
            exp = Exp(args)
            exp.get_input(setting)

    elif args.is_training==3:
        results=[]
        rmses=[]
        for ii in range(args.itr):
            fix_seed = random.randint(0,10000)
            random.seed(fix_seed)
            torch.manual_seed(fix_seed)
            np.random.seed(fix_seed)
            setting = f"{args.model_id}_{args.model}_pl{args.pred_len}_dm{args.d_model}_{ii}"

            exp = Exp(args)  # set experiments
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            _,loss,_,epochs=exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            rmse,preds,trues=exp.test(setting)

            if args.do_predict:
                print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.predict(setting, True)
            

            rmses.append(rmse)
            results.append({
                          'rmse': rmse,
                          'pred': preds,
                          'true': trues,
                          'loss': loss,
                          'epochs': epochs
                      })

            torch.cuda.empty_cache()

        best_rmse_idx = np.argmin(rmses)
        worst_rmse_idx = np.argmax(rmses)

        best_run = results[best_rmse_idx]
        worst_run = results[worst_rmse_idx]

        avg_rmse=np.mean(rmses)
        std_rmse=np.std(rmses)

        print('avg rmse: ',avg_rmse,'+-', std_rmse)
        print('best cut', (best_run['pred'].reshape(-1)).shape)


        print(f"RMSE: {best_run['rmse']:.4f}")
        #plot_forecast(best_run['true'], best_run['pred'], 'forecasting_results_best.png',best_run['rmse'])
        try:
            plot_combined(best_run['true'].reshape(-1), best_run['pred'].reshape(-1), best_run['loss'], best_run['epochs'], 'forecasting_results_best.png',best_run['rmse'])
        except Exception as e:
            print(f"Cannot plot since there are more than one testing windows")
        #print(f"\n--- Worst Run (Seed: {worst_run['seed']}) ---")
        print(f"RMSE: {worst_run['rmse']:.4f}")
        
        try:
            plot_combined(worst_run['true'].reshape(-1), worst_run['pred'].reshape(-1), worst_run['loss'], worst_run['epochs'],'forecasting_results_worst.png', worst_run['rmse'])
        except Exception as e:
            print(f"Cannot plot since there are more than one testing windows")

    elif args.is_training==4:
      best_params, best_rmse, best_std = run_grid_search(args, Exp)
        
    else:
        ii = 0
        setting = f"{args.model_id}_{args.model}_sl{args.seq_len}_pl{args.pred_len}_{ii}"

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing 4 : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
