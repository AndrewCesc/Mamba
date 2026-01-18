import os

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd

plt.switch_backend('agg')


def pinball_loss(predictions, targets, quantile=0.5):
    """
    Simple pinball loss function for quantile regression
    Args:
        predictions: model predictions (tensor)
        targets: true values (tensor)
        quantile: quantile level (default: 0.5 for median)
    Returns:
        pinball loss value
    """
    errors = targets - predictions
    loss = torch.max(quantile * errors, (quantile - 1) * errors)
    return torch.mean(loss)


def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def visual(true, preds=None, name='./pic/test.png', RMSE=None):
    """
    Results visualization
    """
    plt.figure()
    plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    if RMSE is not None:
        plt.title(f"RMSE = {RMSE:.4f}")
    plt.legend()
    plt.savefig(name, bbox_inches='tight')


def adjustment(gt, pred):
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, 0, -1):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return gt, pred


def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)


def denormalize_data(preds, trues, test_data, features, norm):
    """
    Denormalizes prediction and ground truth data for various forecasting scenarios.
    
    Args:
        preds: Predictions array
        trues: Ground truth array
        test_data: Dataset object with scaler
        features: Feature type ('S' for univariate, 'M' for multivariate, 'MS' for multivariate to univariate)
        
    Returns:
        Denormalized predictions and ground truth
    """
    # Return original values if scaling is not applied
    if not test_data.scale:
        return preds, trues
    
    # Store original shapes for reshaping back later
    pred_shape = preds.shape
    true_shape = trues.shape
    
    # Get target index for denormalization
    target_idx = test_data.target_idx if hasattr(test_data, 'target_idx') else None
    
    # For S mode (univariate)
    if features == 'S':
        # Reshape to 2D for inverse_transform
        reshaped_preds = preds.reshape(-1, 1)
        reshaped_trues = trues.reshape(-1, 1)
        
        # Apply inverse transform
        denorm_preds = test_data.inverse_transform(reshaped_preds)
        denorm_trues = test_data.inverse_transform(reshaped_trues)
        
        # Reshape back to original shape
        return denorm_preds.reshape(pred_shape), denorm_trues.reshape(true_shape)
    
    # For MS mode (multivariate to univariate)
    elif features == 'MS':
        if target_idx is not None:
            # Create dummy arrays with all features
            num_features = test_data.data_x.shape[-1] if hasattr(test_data, 'data_x') else len(test_data.scaler.mean_)
            
            # Flatten the batch and sequence dims for the scaler
            flat_preds = preds.reshape(-1, preds.shape[-1])
            flat_trues = trues.reshape(-1, trues.shape[-1])
            
            # Create full-sized arrays for all features
            dummy_preds = np.zeros((flat_preds.shape[0], num_features))
            dummy_trues = np.zeros((flat_trues.shape[0], num_features))
            
            # Place predictions at the target index
            dummy_preds[:, target_idx:target_idx+preds.shape[-1]] = flat_preds
            dummy_trues[:, target_idx:target_idx+trues.shape[-1]] = flat_trues
            
            # Apply inverse transform
            denorm_flat_preds = test_data.inverse_transform(dummy_preds)
            denorm_flat_trues = test_data.inverse_transform(dummy_trues)
            
            # Extract only the target column(s)
            denorm_flat_preds = denorm_flat_preds[:, target_idx:target_idx+preds.shape[-1]]
            denorm_flat_trues = denorm_flat_trues[:, target_idx:target_idx+trues.shape[-1]]
            
            # Reshape back to original 3D shape
            batch_size = preds.shape[0] if len(pred_shape) > 2 else 1
            seq_len = preds.shape[1] if len(pred_shape) > 2 else pred_shape[0]
            feature_dim = preds.shape[2] if len(pred_shape) > 2 else pred_shape[1]
            
            denorm_preds = denorm_flat_preds.reshape(batch_size, seq_len, feature_dim)
            denorm_trues = denorm_flat_trues.reshape(batch_size, seq_len, feature_dim)
            
            return denorm_preds, denorm_trues
        else:
            # If no target_idx, we assume the last dimension contains the target variable
            # Flatten the batch and sequence dims for the scaler
            flat_preds = preds.reshape(-1, preds.shape[-1])
            flat_trues = trues.reshape(-1, trues.shape[-1])
            
            # Apply inverse transform
            denorm_flat_preds = test_data.inverse_transform(flat_preds)
            denorm_flat_trues = test_data.inverse_transform(flat_trues)
            
            # Reshape back to original 3D shape
            return denorm_flat_preds.reshape(pred_shape), denorm_flat_trues.reshape(true_shape)
    
    # For M mode (multivariate)
    else:
        # Flatten the batch and sequence dims for the scaler
        flat_preds = preds.reshape(-1, preds.shape[-1])
        flat_trues = trues.reshape(-1, trues.shape[-1])
        
        # Apply inverse transform
        denorm_flat_preds = test_data.inverse_transform(flat_preds)
        denorm_flat_trues = test_data.inverse_transform(flat_trues)
        
        # Reshape back to original 3D shape
        return denorm_flat_preds.reshape(pred_shape), denorm_flat_trues.reshape(true_shape)




def denormalize_pred(preds, pred_data, features, norm):
    # Return original values if scaling is not applied
    if not pred_data.scale:
        return preds
    
    # Store original shapes for reshaping back later
    pred_shape = preds.shape
    
    # Get target index for denormalization
    target_idx = pred_data.target_idx if hasattr(pred_data, 'target_idx') else None
    
    # For S mode (univariate)
    if features == 'S':
        # Reshape to 2D for inverse_transform
        reshaped_preds = preds.reshape(-1, 1)
        
        # Apply inverse transform
        denorm_preds = pred_data.inverse_transform(reshaped_preds)
        
        # Reshape back to original shape
        return denorm_preds.reshape(pred_shape)
    
    # For MS mode (multivariate to univariate)
    elif features == 'MS':
        if target_idx is not None:
            # Create dummy arrays with all features
            num_features = pred_data.data_x.shape[-1] if hasattr(pred_data, 'data_x') else len(pred_data.scaler.mean_)
            
            # Flatten the batch and sequence dims for the scaler
            flat_preds = preds.reshape(-1, preds.shape[-1])
            
            # Create full-sized arrays for all features
            dummy_preds = np.zeros((flat_preds.shape[0], num_features))
            
            # Place predictions at the target index
            dummy_preds[:, target_idx:target_idx+preds.shape[-1]] = flat_preds
            
            # Apply inverse transform
            denorm_flat_preds = pred_data.inverse_transform(dummy_preds)
            
            # Extract only the target column(s)
            denorm_flat_preds = denorm_flat_preds[:, target_idx:target_idx+preds.shape[-1]]
            
            # Reshape back to original 3D shape
            batch_size = preds.shape[0] if len(pred_shape) > 2 else 1
            seq_len = preds.shape[1] if len(pred_shape) > 2 else pred_shape[0]
            feature_dim = preds.shape[2] if len(pred_shape) > 2 else pred_shape[1]
            
            denorm_preds = denorm_flat_preds.reshape(batch_size, seq_len, feature_dim)
            
            return denorm_preds
        else:
            # If no target_idx, we assume the last dimension contains the target variable
            # Flatten the batch and sequence dims for the scaler
            flat_preds = preds.reshape(-1, preds.shape[-1])
            
            # Apply inverse transform
            denorm_flat_preds = pred_data.inverse_transform(flat_preds)
            
            # Reshape back to original 3D shape
            return denorm_flat_preds.reshape(pred_shape)
    
    # For M mode (multivariate)
    else:
        # Flatten the batch and sequence dims for the scaler
        flat_preds = preds.reshape(-1, preds.shape[-1])
        
        # Apply inverse transform
        denorm_flat_preds = pred_data.inverse_transform(flat_preds)

        # Reshape back to original 3D shape
        return denorm_flat_preds.reshape(pred_shape)
