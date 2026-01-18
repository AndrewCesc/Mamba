import numpy as np
import torch
from data_provider.data_factory import data_provider
from experiments.exp_basic import Exp_Basic
from utils.metrics import metric
from utils.tools import visual
import os
import warnings
import time

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast_XGBoost(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast_XGBoost, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        print(f"Dataset {flag}: {len(data_set)} items")
        return data_set, data_loader

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        print('>>>>>>>start training XGBoost : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
        time_now = time.time()
        
        # XGBoost doesn't need traditional epoch-based training
        # Instead, we fit the model once on all training data
        self.model.fit(train_loader, vali_loader)
        
        training_time = time.time() - time_now
        print("Training completed in {:.2f} seconds".format(training_time))

        # Save the trained model
        self.model.save_model(path)
        
        # Create dummy loss list and epoch counter for compatibility
        loss_list = [0.1]  # Dummy loss
        epoch_counter = 1  # XGBoost fits in one "epoch"
        
        return self.model, loss_list, epoch_counter

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        
        if test:
            print('Loading XGBoost model...')
            model_path = os.path.join('./checkpoints/' + setting)
            self.model.load_model(model_path)

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        print('>>>>>>>testing XGBoost : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        
        # XGBoost prediction
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float()
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float()
                batch_y_mark = batch_y_mark.float()

                # Make predictions using XGBoost
                outputs = self.model(batch_x, batch_x_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                
                # Convert to numpy
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                
                # Handle inverse transformation if needed
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                
                # Visualization (same as original)
                if i % 20 == 0 and self.args.is_training != 4:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.squeeze(0)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    preds_rmse_plot = np.array(preds)
                    trues_rmse_plot = np.array(trues)
                    rmse = np.sqrt(np.mean((preds_rmse_plot - trues_rmse_plot) ** 2))
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.png'), rmse)

        preds = np.array(preds)
        trues = np.array(trues)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        # Calculate metrics
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('XGBoost Results - mse:{}, mae:{}, rmse:{}'.format(mse, mae, rmse))

        return rmse, preds, trues

    def predict(self, setting, load=False):
        """
        Predict future values (for unseen data)
        """
        pred_data, pred_loader = self._get_data(flag='pred')
        
        if load:
            model_path = os.path.join('./checkpoints/' + setting)
            self.model.load_model(model_path)

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float()
                batch_x_mark = batch_x_mark.float()

                # Make predictions
                outputs = self.model(batch_x, batch_x_mark)

                outputs = outputs.detach().cpu().numpy()
                
                if pred_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = pred_data.inverse_transform(outputs.squeeze(0)).reshape(shape)

                preds.append(outputs)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        # Save results
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)
        
        return preds
