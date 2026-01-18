#!/usr/bin/env python3
"""
Simple Seasonal Naive Forecasting with Flexible Sample Range
This implementation creates seasonal naive forecasts by using the actual values 
from the same date in the previous year as predictions for any specified sample range.
"""

import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')


class SimpleSeasonalNaive:
    def __init__(self, data_path, target_column='meantemp'):
        """
        Initialize Simple Seasonal Naive Forecaster
        
        Args:
            data_path: Path to the CSV data file
            target_column: Name of the target column to forecast (default: 'meantemp')
        """
        self.target_column = target_column
        self.data_path = data_path
        self.df = None
        self.load_data()
    
    def load_data(self):
        """Load and prepare the dataset"""
        self.df = pd.read_csv(self.data_path)
        self.df['date'] = pd.to_datetime(self.df['date'])
        self.df = self.df.sort_values('date').reset_index(drop=True)
        
        print(f"Dataset loaded successfully!")
        print(f"Shape: {self.df.shape}")
        print(f"Date range: {self.df['date'].min()} to {self.df['date'].max()}")
        print(f"Target column: {self.target_column}")
        print("-" * 50)
    
    def forecast_samples(self, start_idx, end_idx):
        """
        Generate seasonal naive forecasts for any specified sample range
        Each sample is predicted using the meantemp value from the same date in the previous year
        
        Args:
            start_idx: Starting sample index (inclusive)
            end_idx: Ending sample index (inclusive)
        
        Returns:
            results_dict: Dictionary containing predictions, actuals, dates, and sample indices
        """
        # Validate input indices
        if start_idx < 0:
            start_idx = 0
            print(f"Warning: Adjusted start index to 0 (minimum available)")
            
        if end_idx >= len(self.df):
            end_idx = len(self.df) - 1
            print(f"Warning: Adjusted end index to {end_idx} (max available)")
            
        if start_idx > end_idx:
            raise ValueError(f"Start index ({start_idx}) cannot be greater than end index ({end_idx})")
        
        predictions = []
        actuals = []
        dates = []
        sample_indices = []
        successful_predictions = 0
        fallback_predictions = 0
        
        print(f"Generating seasonal naive forecasts for samples {start_idx} to {end_idx}")
        
        # Iterate through the specified sample range
        for idx in range(start_idx, end_idx + 1):
            current_row = self.df.iloc[idx]
            current_date = current_row['date']
            actual_value = current_row[self.target_column]
            
            # Calculate the date exactly one year ago
            try:
                previous_year_date = current_date.replace(year=current_date.year - 1)
            except ValueError:
                # Handle leap year edge case (Feb 29)
                previous_year_date = current_date.replace(year=current_date.year - 1, day=28)
            
            # Find the exact match in the previous year
            previous_year_match = self.df[self.df['date'] == previous_year_date]
            
            if len(previous_year_match) > 0:
                # Exact match found - use the meantemp from the same date last year
                prediction = previous_year_match[self.target_column].iloc[0]
                successful_predictions += 1
            else:
                # No exact match - find the closest date within ±3 days
                best_prediction = None
                best_diff = float('inf')
                
                for delta_days in range(-3, 4):
                    candidate_date = previous_year_date + timedelta(days=delta_days)
                    candidate_match = self.df[self.df['date'] == candidate_date]
                    
                    if len(candidate_match) > 0:
                        if abs(delta_days) < best_diff:
                            best_diff = abs(delta_days)
                            best_prediction = candidate_match[self.target_column].iloc[0]
                
                if best_prediction is not None:
                    prediction = best_prediction
                    fallback_predictions += 1
                else:
                    # Last resort: use the mean temperature for the same month
                    same_month_data = self.df[self.df['date'].dt.month == current_date.month]
                    if len(same_month_data) > 0:
                        prediction = same_month_data[self.target_column].mean()
                    else:
                        prediction = self.df[self.target_column].mean()
                    fallback_predictions += 1
            
            predictions.append(prediction)
            actuals.append(actual_value)
            dates.append(current_date)
            sample_indices.append(idx)
        
        print(f"Forecast generation completed!")
        print(f"Total predictions: {len(predictions)}")
        print(f"Exact matches: {successful_predictions}")
        print(f"Fallback predictions: {fallback_predictions}")
        print("-" * 50)
        
        return {
            'predictions': np.array(predictions),
            'actuals': np.array(actuals),
            'dates': np.array(dates),
            'sample_indices': np.array(sample_indices),
            'start_idx': start_idx,
            'end_idx': end_idx
        }
    
    # Keep the old method for backwards compatibility
    def forecast_samples_1372_to_1462(self):
        """
        Generate seasonal naive forecasts for samples 1372 to 1462
        (Kept for backwards compatibility - use forecast_samples() instead)
        """
        return self.forecast_samples(1372, 1462)
    
    def calculate_metrics(self, predictions, actuals):
        """
        Calculate forecast evaluation metrics
        
        Args:
            predictions: Array of predicted values
            actuals: Array of actual values
            
        Returns:
            metrics_dict: Dictionary containing various performance metrics
        """
        mae = mean_absolute_error(actuals, predictions)
        mse = mean_squared_error(actuals, predictions)
        rmse = np.sqrt(mse)
        
        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((actuals - predictions) / (actuals + 1e-8))) * 100
        
        # Mean Error (bias)
        me = np.mean(predictions - actuals)
        
        # R-squared
        ss_res = np.sum((actuals - predictions) ** 2)
        ss_tot = np.sum((actuals - np.mean(actuals)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        return {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'MAPE': mape,
            'ME': me,
            'R2': r2
        }
    
    def save_results(self, results_dict, output_dir='./results'):
        """
        Save the forecast results to files
        
        Args:
            results_dict: Dictionary containing forecast results
            output_dir: Directory to save results
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        predictions = results_dict['predictions']
        actuals = results_dict['actuals']
        dates = results_dict['dates']
        sample_indices = results_dict['sample_indices']
        start_idx = results_dict['start_idx']
        end_idx = results_dict['end_idx']
        
        # Calculate metrics
        metrics = self.calculate_metrics(predictions, actuals)
        
        # Save predictions and actuals as numpy arrays
        np.save(os.path.join(output_dir, f'seasonal_naive_pred_{start_idx}to{end_idx}.npy'), predictions)
        np.save(os.path.join(output_dir, f'seasonal_naive_true_{start_idx}to{end_idx}.npy'), actuals)
        
        # Save detailed results to CSV
        results_df = pd.DataFrame({
            'sample_index': sample_indices,
            'date': dates,
            'actual_meantemp': actuals,
            'predicted_meantemp': predictions,
            'absolute_error': np.abs(actuals - predictions),
            'percentage_error': ((predictions - actuals) / (actuals + 1e-8)) * 100
        })
        
        csv_path = os.path.join(output_dir, f'seasonal_naive_results_{start_idx}to{end_idx}.csv')
        results_df.to_csv(csv_path, index=False)
        
        # Save metrics to text file
        metrics_path = os.path.join(output_dir, f'seasonal_naive_metrics_{start_idx}to{end_idx}.txt')
        with open(metrics_path, 'w') as f:
            f.write(f"Seasonal Naive Forecasting Results\n")
            f.write(f"Sample Range: {start_idx} to {end_idx}\n")
            f.write(f"Date Range: {dates[0]} to {dates[-1]}\n")
            f.write(f"Total Samples: {len(predictions)}\n")
            f.write(f"Target: {self.target_column}\n")
            f.write("=" * 40 + "\n")
            f.write("Performance Metrics:\n")
            f.write("-" * 20 + "\n")
            for metric_name, metric_value in metrics.items():
                f.write(f"{metric_name}: {metric_value:.6f}\n")
        
        print(f"Results saved successfully!")
        print(f"CSV file: {csv_path}")
        print(f"Metrics file: {metrics_path}")
        print(f"Numpy arrays saved in: {output_dir}")
        
        # Print metrics
        print("\nPerformance Metrics:")
        print("-" * 20)
        for metric_name, metric_value in metrics.items():
            print(f"{metric_name}: {metric_value:.6f}")
        
        return metrics
    
    def plot_forecast(self, results_dict, output_dir='./results', figsize=(15, 8)):
        """
        Create and save a forecast visualization plot
        
        Args:
            results_dict: Dictionary containing forecast results
            output_dir: Directory to save the plot
            figsize: Figure size tuple
        """
        predictions = results_dict['predictions']
        actuals = results_dict['actuals']
        dates = results_dict['dates']
        start_idx = results_dict['start_idx']
        end_idx = results_dict['end_idx']
        
        plt.figure(figsize=figsize)
        
        # Plot actual vs predicted
        plt.plot(dates, actuals, label='Actual Temperature', color='blue', linewidth=2, marker='o', markersize=3)
        plt.plot(dates, predictions, label='Seasonal Naive Forecast', color='red', linewidth=2, marker='s', markersize=3)
        
        # Formatting
        plt.title(f'Seasonal Naive Forecasting: Samples {start_idx}-{end_idx}\n'
                 f'Period: {dates[0].strftime("%Y-%m-%d")} to {dates[-1].strftime("%Y-%m-%d")}', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Mean Temperature (°C)', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        # Add error shading
        error = np.abs(actuals - predictions)
        plt.fill_between(dates, actuals - error, actuals + error, alpha=0.2, color='gray', label='Absolute Error')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(output_dir, f'seasonal_naive_plot_{start_idx}to{end_idx}.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Forecast plot saved: {plot_path}")
        
        # Also create a simple error plot
        plt.figure(figsize=(12, 6))
        error_values = actuals - predictions
        plt.plot(dates, error_values, color='green', linewidth=1.5, alpha=0.7)
        plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        plt.title(f'Prediction Errors (Actual - Predicted): Samples {start_idx}-{end_idx}', fontsize=12)
        plt.xlabel('Date', fontsize=10)
        plt.ylabel('Error (°C)', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        error_plot_path = os.path.join(output_dir, f'seasonal_naive_errors_{start_idx}to{end_idx}.png')
        plt.savefig(error_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Error plot saved: {error_plot_path}")


def main():
    """Main execution function with flexible sample range"""
    
    # Configuration - NOW YOU CAN CHANGE THESE!
    data_path = './dataset/DailyDelhiClimateTrain_processed.csv'
    target_column = 'meantemp'
    output_dir = './results'
    
    # FLEXIBLE SAMPLE RANGE - Change these values as needed
    start_sample = 1050  # Change this to your desired start
    end_sample = 1462    # Change this to your desired end
    
    print("=" * 60)
    print("Simple Seasonal Naive Forecasting")
    print(f"Samples {start_sample} to {end_sample}")
    print("=" * 60)
    print(f"Data path: {data_path}")
    print(f"Target: {target_column}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)
    
    # Check if data file exists
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        print("Please check the file path and try again.")
        return
    
    try:
        # Initialize forecaster
        forecaster = SimpleSeasonalNaive(data_path, target_column)
        
        # Generate forecasts with flexible range
        results = forecaster.forecast_samples(start_sample, end_sample)
        
        # Save results and calculate metrics
        metrics = forecaster.save_results(results, output_dir)
        
        # Create plots
        forecaster.plot_forecast(results, output_dir)
        
        print("\n" + "=" * 60)
        print("SEASONAL NAIVE FORECASTING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
    except Exception as e:
        print(f"Error during execution: {str(e)}")
        print("Please check the data file and try again.")


if __name__ == '__main__':
    main()