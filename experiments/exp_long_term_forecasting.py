import random
from data_provider.data_factory import data_provider
from experiments.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual, denormalize_data, denormalize_pred, pinball_loss
from utils.metrics import metric
from utils.plot_utils import plot_forecast, plot_generic
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import pandas as pd


warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        if self.args.model=='PatchMixer':
            model = self.model_dict[self.args.model].Model(self.args).float()
        else:
            model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        print(f"Dataset {flag}: {len(data_set)} items")
        
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        if self.args.loss == 'MSE':
            criterion = nn.MSELoss()
        elif self.args.loss == 'Pinball':
            quantile = getattr(self.args, 'quantile', 0.5)
            criterion = lambda pred, true: pinball_loss(pred, true, quantile)
        else:
            criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')
        

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()
        loss_list=[]
        vali_list=[]
        epoch_counter=0
        
        
        initial_train_loss = self.vali(train_data, train_loader, criterion)
        initial_vali_loss = self.vali(vali_data, vali_loader, criterion)
        loss_list.append(initial_train_loss)
        vali_list.append(initial_vali_loss)
        print('Initial loss:', initial_train_loss, initial_vali_loss)


        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                #print('X batch train:', batch_x.shape, 'Y batch train:', batch_y.shape)
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    # print(speed)
                    # allocated_memory = torch.cuda.memory_allocated() / (1024 * 1024 * 1024)
                    # cached_memory = torch.cuda.memory_cached() / (1024 * 1024 * 1024)
                    # total = allocated_memory + cached_memory
                    # print('allocated_memory:', allocated_memory)
                    # print('cached_memory:', cached_memory)
                    # print('total:', total)
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()


            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            #test_loss = self.vali(test_data, test_loader, criterion)
            if vali_loss is None is None:
                print("Error: Validation or test loss is None")
                break
            loss_list.append(train_loss)
            vali_list.append(vali_loss)
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss))
            epoch_counter+=1
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

            # get_cka(self.args, setting, self.model, train_loader, self.device, epoch)

        best_model_path = path + '/' + 'checkpoint.pth'
        if self.args.is_training!=4:
            #self.model.load_state_dict(torch.load(best_model_path))
            if os.path.exists(best_model_path):
                self.model.load_state_dict(torch.load(best_model_path))

            # Save model state dict and complete args configuration
            checkpoint_data = {
                'model_state_dict': self.model.state_dict(),
                'args': self.args
                }
            
            # Save the complete checkpoint with model weights and args
            torch.save(checkpoint_data, best_model_path)
            #print(f"Model weights and args saved to SageMaker directory: {model_path}")
        

        return self.model, loss_list, vali_list, epoch_counter

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            checkpoint = torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth'))
            self.model.load_state_dict(checkpoint['model_state_dict'])

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                # Print non-normalized input values
                '''print(f"\nBatch {i+1} - Non-normalized input values:")
                if test_data.scale:
                    # Inverse transform to get original values
                    input_original = test_data.inverse_transform(batch_x[0].numpy())
                    print(f"Original input sequence:\n{input_original}")
                else:
                    print(f"Input sequence (not scaled):\n{batch_x[0].numpy()}")
                '''
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    '''outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)'''
                    outputs, batch_y = denormalize_data(outputs, batch_y, test_data, self.args.features, self.args.norm)

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if i % 3 == 0 and self.args.is_training != 4:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.squeeze(0)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    preds_rmse_plot = np.array(preds)
                    trues_rmse_plot = np.array(trues)
                    rmse= np.sqrt(np.mean((preds_rmse_plot - trues_rmse_plot) ** 2))
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.png'),rmse)



        preds = np.array(preds)
        trues = np.array(trues)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        #mean = test_loader.dataset.scaler.mean_  # Adjust based on your actual implementation
        #std = test_loader.dataset.scaler.scale_   # Adjust based on your actual implementation
        
        # Use the utility function to denormalize

        #print(f"Shape after denormalization: preds_denorm {preds.shape}, trues_denorm {trues.shape}")
        # result save
        

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, rmse:{}'.format(mse, mae, rmse))
        '''f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}'.format(mse, mae))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)'''

        if self.args.night_mask=='True':
          # Adapted to handle multiple days
          days, seq_len, feat_dim = preds.shape
          preds_day = preds.reshape(days, seq_len, feat_dim)
          trues_day = trues.reshape(days, seq_len, feat_dim)

          # Denormalize in day-wise format
          #preds_denorm, trues_denorm = denormalize_data(preds_day, trues_day, test_data, self.args.features, self.args.norm)

          # Flatten back to (total_hours, 1, feat_dim)
          total = days * seq_len
          preds_flat = preds_day.reshape(total, 1, feat_dim)
          trues_flat = trues_day.reshape(total, 1, feat_dim)

          # Create daylight mask per hour across days
          sunriseHour = 7
          sunsetHour = 18
          hours = np.mod(np.arange(total), seq_len)
          mask = (hours >= sunriseHour) & (hours <= sunsetHour)

          # Apply mask: zero out nighttime values
          YPred = preds_flat.copy()
          YTrue = trues_flat.copy()
          YPred[~mask] = 0
          YTrue[~mask] = 0

          # Compute RMSE on daylight hours
          preds_rmse = YPred[mask]
          trues_rmse = YTrue[mask]

          # Set final preds and trues
          preds = YPred
          trues = YTrue

          rmse = np.sqrt(np.mean((preds_rmse - trues_rmse) ** 2))
          print('Corrected RMSE', rmse)

        elif self.args.night_mask=='False':

          #preds, trues = denormalize_data(preds, trues, test_data, self.args.features, self.args.norm)
          mae, mse, rmse, mape, mspe = metric(preds, trues)
          print('Denormalized mse:{}, mae:{}, rmse:{}'.format(mse, mae, rmse))
          print('trues and preds shape:', trues.shape, preds.shape)
          if self.args.is_training<3 and self.args.mode != 'predict':
            folder_path = './results/' + setting + '/'
            if not os.path.exists(folder_path):
                os.makedirs(folder_path)
            np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
            np.save(folder_path + 'pred.npy', preds)
            np.save(folder_path + 'true.npy', trues)
            #print('trues', trues)
            #print('preds', preds)
          #plot_forecast(trues[0,:,:], preds[0,:,:], 'forecasting_results_1_run.png',rmse)
        
        else:
          print('ERROR! night_mask can only be True or False')

        #plot_forecast(trues, preds, rmse)

        return rmse, preds, trues
    def get_input(self, setting):
        test_data, test_loader = self._get_data(flag='test')
        inputs = []
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
            input = batch_x.detach().cpu().numpy()
            inputs.append((input))
        folder_path = './results/' + setting + '/'
        np.save(folder_path + 'input.npy', inputs)

    def predict(self, model_weights=None):
        pred_data, pred_loader = self._get_data(flag='pred')

        if model_weights is None:
            raise ValueError("model_weights must be provided for prediction")
        
        # Load model weights from the provided argument
        self.model.load_state_dict(model_weights)
        print("Model weights loaded from provided argument")

        preds = []
        pred_dates = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                
                # Extract target feature dimension for MS (multivariate predict univariate)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                
                outputs = outputs.detach().cpu().numpy()
                if pred_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs= denormalize_pred(outputs, pred_data, self.args.features, self.args.norm)
                    #outputs = pred_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                preds.append(outputs)
                
                # Extract prediction dates from y_mark (which contains the future timestamps)
                # The prediction timestamps are in the last pred_len positions
                batch_pred_dates = batch_y_mark[:, -self.args.pred_len:, :].detach().cpu().numpy()
                pred_dates.append(batch_pred_dates)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        # result save
        '''folder_path = './predictions/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)'''

        # Generate prediction dates based on the input data
        # Get the last date from the input dataset and generate future dates
        input_df = pd.read_csv(os.path.join(self.args.root_path, self.args.data_path))
        input_df['date'] = pd.to_datetime(input_df['date'])
        last_date = input_df['date'].max()
        
        # Generate prediction dates starting from the day after the last input date
        prediction_dates = pd.date_range(start=last_date + pd.Timedelta(hours=1), periods=self.args.pred_len, freq='H')

        # Convert predictions to DataFrame with target column as header
        if preds.ndim == 3:
            # Reshape to 2D if needed (samples, features)
            preds_2d = preds.reshape(-1, preds.shape[-1])
        else:
            preds_2d = preds
        
        # Create DataFrame with dates and target column
        target_col = self.args.target if hasattr(self.args, 'target') else 'prediction'
        if preds_2d.shape[1] == 1:
            # Single column prediction
            df = pd.DataFrame({
                'date': prediction_dates[:len(preds_2d)],
                target_col: preds_2d.flatten()
            })
        else:
            # Multiple columns - use target as base name
            data_dict = {'date': prediction_dates[:len(preds_2d)]}
            for i in range(preds_2d.shape[1]):
                data_dict[f"{target_col}_{i}"] = preds_2d[:, i]
            df = pd.DataFrame(data_dict)
        
        # Save as CSV
        #df.to_csv(folder_path + 'real_prediction.csv', index=False)

        return df