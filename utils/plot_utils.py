import matplotlib.pyplot as plt
import numpy as np

def plot_forecast(Y_true, Y_pred,  save_path='forecasting_results.png',RMSE=None):
    print('true, pred shape', Y_true.shape, Y_pred.shape)
    #Y_true=Y_true[0,:,:]
    #Y_pred=Y_pred[0,:,:]
    Y_true=Y_true.squeeze()
    Y_pred=Y_pred.squeeze()
    plt.figure(figsize=(10,6))
    hours_of_day = np.arange(len(Y_true))
    l = len(Y_true) - 1

    plt.subplot(2,1,1)
    plt.plot(hours_of_day, Y_true, label='Observed')
    plt.plot(hours_of_day, Y_pred, '.-', label='Predicted')
    plt.ylabel("Values")
    plt.title("Forecast")
    plt.legend()
    plt.xticks(np.arange(0, l+1, 12))
    plt.xlabel("Hour of Day")

    plt.subplot(2,1,2)
    plt.stem(hours_of_day, Y_pred - Y_true, basefmt=" ")
    plt.xlabel("hour of day")
    plt.ylabel("Error")
    if RMSE is not None:
        plt.title(f"RMSE = {RMSE:.4f}")
    plt.xticks(np.arange(0, l+1, 12))
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()

def plot_loss(losses, max_epochs, save_path='loss.png'):
    plt.figure(figsize=(8,4))
    plt.plot(range(1, max_epochs+1), losses, '-o', markersize=4)
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training Loss over Epochs")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def plot_combined(Y_true, Y_pred, losses, max_epochs, save_path, RMSE=None):
    """
    Generate a single image with forecast comparison, error, and training loss plots.
    
    Parameters:
    -----------
    Y_true : array-like
        True values to be predicted
    Y_pred : array-like
        Predicted values
    losses : array-like
        Training loss values per epoch
    max_epochs : int
        Maximum number of training epochs
    save_path : str
        Path to save the combined plot
    RMSE : float, optional
        Root Mean Square Error value to display on the error plot
    """
    # Process the forecast data
    Y_true = Y_true.squeeze()
    Y_pred = Y_pred.squeeze()
    print('true, pred shape', Y_true.shape, Y_pred.shape)
    
    # Create a figure with 3 subplots arranged vertically
    fig = plt.figure(figsize=(12, 12))
    
    # Subplot 1: Forecast comparison
    hours_of_day = np.arange(len(Y_true))
    l = len(Y_true) - 1
    
    ax1 = fig.add_subplot(3, 1, 1)
    ax1.plot(hours_of_day, Y_true, label='Observed')
    ax1.plot(hours_of_day, Y_pred, '.-', label='Predicted')
    ax1.set_ylabel("Values")
    ax1.set_title("Forecast")
    ax1.legend()
    ax1.set_xticks(np.arange(0, l+1, 12))
    ax1.set_xlabel("Hour of Day")
    
    # Subplot 2: Error plot
    ax2 = fig.add_subplot(3, 1, 2)
    ax2.stem(hours_of_day, Y_pred - Y_true, basefmt=" ")
    ax2.set_xlabel("Hour of Day")
    ax2.set_ylabel("Error")
    if RMSE is not None:
        ax2.set_title(f"RMSE = {RMSE:.4f}")
    ax2.set_xticks(np.arange(0, l+1, 12))
    
    # Subplot 3: Loss plot
    ax3 = fig.add_subplot(3, 1, 3)
    ax3.plot(range(1, max_epochs+1), losses, '-o', markersize=4)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("MSE Loss")
    ax3.set_title("Training Loss over Epochs")
    ax3.grid(True)
    
    # Adjust layout, save and show the figure
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()

def plot_generic(Y_true, Y_pred, save_path='forecast_results.png', RMSE=None):
    """
    Plots observed vs predicted values and prints the RMSE.
    """
    print('true, pred shape', Y_true.shape, Y_pred.shape)
    Y_true = Y_true.squeeze()
    Y_pred = Y_pred.squeeze()

    # Calculate RMSE if not provided
    if RMSE is None:
        RMSE = np.sqrt(np.mean((Y_true - Y_pred) ** 2))
    print(f"RMSE: {RMSE:.4f}")

    # Plot observed vs predicted
    plt.figure(figsize=(10, 6))
    hours_of_day = np.arange(len(Y_true))
    plt.plot(hours_of_day, Y_true, label='Observed', color='blue')
    plt.plot(hours_of_day, Y_pred, label='Predicted', color='orange', linestyle='--')
    plt.xlabel("Time Steps")
    plt.ylabel("Values")
    plt.title("Observed vs Predicted")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def visual_full(true, preds=None, name='./pic/test.png', RMSE=None):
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


def plot_loss(losses, save_path='loss.png', ylabel='Loss', title='Loss over Epochs', vali_losses=None):
    losses = np.asarray(losses).squeeze()
    epochs = np.arange(len(losses))

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, losses, '-o', markersize=4, label='Train Loss')
    
    # Plot validation loss if provided
    if vali_losses is not None:
        vali_losses = np.asarray(vali_losses).squeeze()
        if len(vali_losses) == len(losses):
            plt.plot(epochs, vali_losses, '-s', markersize=4, label='Validation Loss')
    
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()