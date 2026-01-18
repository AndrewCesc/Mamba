import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
import os
import numpy as np

def standardize_date_column(data: pd.DataFrame, start_date: str = None, freq: str = None) -> pd.DataFrame:
    """
    Dynamic date column detection, conversion to datetime, drop invalids, rename to 'date', and ensure ascending order.
    If no date column is found and start_date/freq are provided, generates a new date column.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input DataFrame
    start_date : str, optional
        Starting date for generated date column (e.g., '2020-01-01')
    freq : str, optional
        Frequency for generated dates (e.g., 'D', 'H', 'M', 'Y')
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with standardized date column
    """
    data = data.copy()
    
    # Try to find existing date column
    date_col = None
    for col in data.columns:
        if col.lower() in ('data', 'date', 'timestamp', 'time', 'datetime'):
            date_col = col
            break
    
    # If no date column found, generate one if parameters provided
    if date_col is None:
        if start_date is not None and freq is not None:
            print(f"No date column found. Generating date column starting from {start_date} with frequency {freq}")
            num_rows = len(data)
            date_range = pd.date_range(start=start_date, periods=num_rows, freq=freq)
            data.insert(0, 'date', date_range)  # Insert at the beginning
            return data.sort_values('date', ascending=True).reset_index(drop=True)
        else:
            raise ValueError("No date column found. Please ensure a column named 'date', 'data', or 'timestamp' exists, "
                           "or provide start_date and freq parameters to generate one.")
    
    # Process existing date column
    data[date_col] = pd.to_datetime(data[date_col], errors='coerce')
    invalid_count = data[date_col].isnull().sum()
    if invalid_count > 0:
        print(f"Warning: {invalid_count} invalid entries in '{date_col}' column will be dropped.")
        data = data.dropna(subset=[date_col])
    if date_col != 'date':
        data.rename(columns={date_col: 'date'}, inplace=True)

    # Ensure chronological order from earliest month/day to end of December
    if 'date' in data.columns:
        data = data.sort_values('date', ascending=True).reset_index(drop=True)
    return data


def csv_converter(data):
    first_line = data.iloc[0].to_string()
    if ';' in first_line:    
        data.to_csv('converted_dataset.csv', sep=';', index=False)
        print("Dataset converted to semicolon-separated format.")
    else:
        data.to_csv('converted_dataset.csv', index=False)
    return data


def data_interpolation(data, interpolation_tyep='linear'):
    nan_per_column, total_nans = count_nans(data)
    if total_nans > 0:
        print("NaN values per column:\n", nan_per_column)
        print(f"Total NaN values in DataFrame: {total_nans}")
        print("Starting interpolation to handle NaN values...")
        if interpolation_tyep == 'linear':
            data.interpolate(method='linear', inplace=True)
        elif interpolation_tyep == 'spline':
            data.interpolate(method='spline', inplace=True)
        else:
            print(f"Unsupported interpolation type '{interpolation_tyep}'. Using linear interpolation by default.")
            data.interpolate(method='linear', inplace=True)
    else:
        print("No NaN values found in the DataFrame.")

    print(data)
    nan_per_column, total_nans = count_nans(data)
    if total_nans > 0:
        print("NaN values remain after interpolation. Dropping columns with NaNs...")
        cols_with_nans = nan_per_column[nan_per_column > 0].index.tolist()
        print(f"Dropping columns: {cols_with_nans}")
        data.drop(columns=cols_with_nans, inplace=True)
        # Recount NaNs after dropping columns
        nan_per_column, total_nans = count_nans(data)
    print("NaN values after interpolation", total_nans)
    return data



def count_nans(data):
    nan_per_column = data.isna().sum()
    total_nans = data.isna().sum().sum()
    return nan_per_column, total_nans


def remove_duplicate_dates(data: pd.DataFrame, method: str = 'first', agg: str | dict | None = None) -> pd.DataFrame:
   

    if 'date' not in data.columns:
        raise ValueError("Expected a standardized DataFrame with a 'date' column.")

    df = data

    # Find and display duplicate dates
    duplicate_mask = df.duplicated(subset=['date'], keep=False)
    dup_count = df.duplicated(subset=['date']).sum()
    
    if dup_count == 0:
        print("No duplicate dates found.")
        return df.reset_index(drop=True)
    
    # Print the duplicate dates and their details
    duplicate_dates = df[duplicate_mask].sort_values('date')
    print(f"Found {dup_count} duplicate date entries:")
    print("Duplicate dates:")
    for date in duplicate_dates['date'].unique():
        date_entries = duplicate_dates[duplicate_dates['date'] == date]
        print(f"  Date: {date} - {len(date_entries)} occurrences")
        for idx, row in date_entries.iterrows():
            print(f"    Row {idx}: {row.to_dict()}")

    if method in ('first', 'last'):
        # Preserve existing order; no sorting
        result = df.drop_duplicates(subset=['date'], keep=method).copy()
        print(f"Removed {dup_count} duplicate dates, keeping the {method} occurrence.")
        return result.reset_index(drop=True)

    if method == 'agg':
        # Build aggregation map
        if isinstance(agg, dict):
            agg_map = agg.copy()
        else:
            numeric_cols = df.select_dtypes(include='number').columns.tolist()
            non_numeric_cols = [c for c in df.columns if c not in numeric_cols and c != 'date']
            num_func = agg if isinstance(agg, str) else 'mean'
            agg_map = {c: num_func for c in numeric_cols}
            for c in non_numeric_cols:
                agg_map[c] = 'first'

        grouped = df.groupby('date', as_index=False).agg(agg_map)
        print(f"Aggregated {dup_count} duplicate dates using method: {agg_map}")
        # Keep 'date' as first column; preserve groupby order (which is sorted by key in pandas)
        cols = ['date'] + [c for c in grouped.columns if c != 'date']
        return grouped[cols].reset_index(drop=True)

    # Fallback to 'first' if unsupported method is provided
    result = df.drop_duplicates(subset=['date'], keep='first').copy()
    return result.reset_index(drop=True)


def validate_no_missing_timestamps(data: pd.DataFrame, freq: str) -> None:
    # Check for missing timestamps
    if 'date' not in data.columns:
        raise ValueError("Expected a DataFrame with a 'date' column.")

    idx = (
        data[['date']]
        .dropna()
        .drop_duplicates()
        .sort_values('date')['date']
    )
    if len(idx) <= 1:
        return  # Not enough points to assert gaps

    full_range = pd.date_range(start=idx.iloc[0], end=idx.iloc[-1], freq=freq)
    missing = full_range.difference(idx)
    missing_count = len(missing)

    if missing_count > 0:
        # Prepare a compact message with a small sample
        head_sample = missing[:5].tolist()
        tail_sample = missing[-5:].tolist() if missing_count > 5 else []
        details = f"Missing timestamps ({missing_count}) at freq='{freq}'. " \
                  f"Head: {head_sample}"
        if tail_sample:
            details += f", Tail: {tail_sample}"
        raise ValueError(details)

    # No gaps
    return

def slice_date_range(data: pd.DataFrame, start_date=None, end_date=None) -> pd.DataFrame:
    if 'date' not in data.columns:
        raise ValueError("DataFrame must contain a 'date' column.")
    df = data.copy()
    if start_date is not None:
        start = pd.to_datetime(start_date)
        df = df[df['date'] >= start]
    if end_date is not None:
        end = pd.to_datetime(end_date)
        df = df[df['date'] <= end]
    return df.reset_index(drop=True)


def remove_outliers(data: pd.DataFrame, method: str = 'iqr', columns: list = None, 
                   threshold: float = None, replace_with: str = 'nan') -> pd.DataFrame:
    """
    Remove outliers from numeric columns in the DataFrame using various methods.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input DataFrame
    method : str, default 'iqr'
        Method for outlier detection:
        - 'iqr': Interquartile Range method (Q1 - 1.5*IQR, Q3 + 1.5*IQR)
        - 'zscore': Z-score method (absolute z-score > threshold)
        - 'modified_zscore': Modified Z-score using median absolute deviation
        - 'percentile': Remove values below/above specified percentiles
    columns : list, optional
        Specific columns to apply outlier removal. If None, applies to all numeric columns
    threshold : float, optional
        Threshold for outlier detection:
        - For 'zscore': z-score threshold (default: 3.0)
        - For 'modified_zscore': modified z-score threshold (default: 3.5)
        - For 'percentile': percentile value (default: 5, removes bottom 5% and top 5%)
        - For 'iqr': multiplier for IQR (default: 1.5)
    replace_with : str, default 'nan'
        How to handle outliers:
        - 'nan': Replace with NaN
        - 'median': Replace with median of the column
        - 'mean': Replace with mean of the column
        - 'drop': Drop entire rows containing outliers
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with outliers handled according to the specified method
    """
    
    if data.empty:
        print("DataFrame is empty. No outlier removal performed.")
        return data
    
    df = data.copy()
    
    # Determine which columns to process
    if columns is None:
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        # Exclude 'date' column if it exists and is numeric
        numeric_columns = [col for col in numeric_columns if col != 'date']
    else:
        numeric_columns = [col for col in columns if col in df.columns and df[col].dtype in [np.number, 'float64', 'int64']]
    
    if not numeric_columns:
        print("No numeric columns found for outlier removal.")
        return df
    
    print(f"Applying {method} outlier removal to columns: {numeric_columns}")
    
    # Set default thresholds
    if threshold is None:
        if method == 'zscore':
            threshold = 3.0
        elif method == 'modified_zscore':
            threshold = 3.5
        elif method == 'percentile':
            threshold = 5  # Remove bottom 5% and top 5%
        elif method == 'iqr':
            threshold = 1.5
    
    total_outliers = 0
    outlier_details = {}
    
    for col in numeric_columns:
        col_data = df[col].dropna()
        if len(col_data) == 0:
            continue
            
        outlier_mask = pd.Series(False, index=df.index)
        
        if method == 'iqr':
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            
        elif method == 'zscore':
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outlier_mask = z_scores > threshold
            
        elif method == 'modified_zscore':
            median = df[col].median()
            mad = np.median(np.abs(df[col] - median))
            modified_z_scores = 0.6745 * (df[col] - median) / mad
            outlier_mask = np.abs(modified_z_scores) > threshold
            
        elif method == 'percentile':
            lower_bound = df[col].quantile(threshold / 100)
            upper_bound = df[col].quantile(1 - threshold / 100)
            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        
        else:
            raise ValueError(f"Unsupported method: {method}. Choose from 'iqr', 'zscore', 'modified_zscore', 'percentile'")
        
        # Count outliers for this column
        col_outliers = outlier_mask.sum()
        total_outliers += col_outliers
        outlier_details[col] = col_outliers
        
        if col_outliers > 0:
            print(f"  Found {col_outliers} outliers in column '{col}'")
            
            # Handle outliers based on replace_with parameter
            if replace_with == 'nan':
                df.loc[outlier_mask, col] = np.nan
            elif replace_with == 'median':
                df.loc[outlier_mask, col] = df[col].median()
            elif replace_with == 'mean':
                df.loc[outlier_mask, col] = df[col].mean()
            elif replace_with == 'drop':
                df = df[~outlier_mask]
    
    if total_outliers > 0:
        print(f"Total outliers processed: {total_outliers}")
        print("Outliers per column:", outlier_details)
        
        if replace_with == 'drop':
            print(f"Dropped {len(data) - len(df)} rows containing outliers.")
    else:
        print("No outliers found in the specified columns.")
    
    return df.reset_index(drop=True)

def preprocess_data(file_path, interpolation_tyep='linear', outlier_method='iqr', 
                   outlier_threshold=None, outlier_replacement='nan', 
                   start_date=None, date_freq=None, output_path=None):

    try:
        # Load file based on its extension (CSV, Excel, JSON)
        ext = Path(file_path).suffix.lower()
        if ext == '.csv':
            data = pd.read_csv(file_path, sep=None, engine='python')  # Automatically detect separator
            data=csv_converter(data)
        elif ext in ('.xls', '.xlsx'):
            data = pd.read_excel(file_path)
        elif ext == '.json':
            data = pd.read_json(file_path)
        else:
            raise ValueError(f"Unsupported file type '{ext}'. Supported formats: CSV, Excel, JSON.")

        # Dynamic date column detection and conversion
        data = standardize_date_column(data, start_date=start_date, freq=date_freq)

        #slice the dataset
        data = slice_date_range(data)

        # Remove duplicate dates if present
        data = remove_duplicate_dates(data)

        # Remove outliers from numeric columns
        print("\n--- Outlier Removal ---")
        #data = remove_outliers(data, method=outlier_method, threshold=outlier_threshold, 
        #                      replace_with=outlier_replacement)

        # Move interpolation logic to a function
        print("\n--- Data Interpolation ---")
        data = data_interpolation(data, interpolation_tyep)
        print("Data after preprocessing:")
        #data_stats(data)

        # Save processed data to CSV
        '''
        if output_path is None:
            in_path = Path(file_path)
            out_name = f"{in_path.stem}_processed.csv"
            output_path = str(in_path.with_name(out_name))
        try:
            data.to_csv(output_path, index=False)
            print(f"Processed data saved to: {output_path}")
        except Exception as e:
            print(f"Failed to save processed data to CSV: {e}")
        '''

        return data
    
    except FileNotFoundError as e:
        print(f"Error: The file was not found. Please check the path. {e}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None, None