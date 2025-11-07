"""
Data generation and loading utilities for time series analysis.

This module provides functions to generate synthetic time series data
and load real-world datasets for analysis.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Optional, Tuple, Dict, Any
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def generate_synthetic_data(
    length: int = 1000,
    trend_strength: float = 0.1,
    seasonal_period: int = 12,
    seasonal_strength: float = 0.5,
    noise_level: float = 0.1,
    anomaly_probability: float = 0.05,
    random_state: int = 42
) -> pd.Series:
    """
    Generate synthetic time series data with trend, seasonality, and anomalies.
    
    Args:
        length: Length of the time series
        trend_strength: Strength of the linear trend
        seasonal_period: Period of seasonal component
        seasonal_strength: Strength of seasonal component
        noise_level: Level of random noise
        anomaly_probability: Probability of anomalies
        random_state: Random seed for reproducibility
        
    Returns:
        pd.Series: Generated time series data with datetime index
    """
    np.random.seed(random_state)
    
    # Create time index
    dates = pd.date_range(start='2020-01-01', periods=length, freq='D')
    
    # Generate components
    trend = np.linspace(0, trend_strength * length, length)
    seasonal = seasonal_strength * np.sin(2 * np.pi * np.arange(length) / seasonal_period)
    noise = np.random.normal(0, noise_level, length)
    
    # Generate anomalies
    anomalies = np.zeros(length)
    anomaly_indices = np.random.choice(length, size=int(anomaly_probability * length), replace=False)
    anomalies[anomaly_indices] = np.random.normal(0, 3 * noise_level, len(anomaly_indices))
    
    # Combine components
    values = trend + seasonal + noise + anomalies
    
    # Create series with datetime index
    series = pd.Series(values, index=dates, name='value')
    
    logger.info(f"Generated synthetic time series with {length} points")
    return series


def load_yfinance_data(
    symbol: str = "MSFT",
    start_date: str = "2020-01-01",
    end_date: str = "2023-01-01",
    resample_frequency: str = "M"
) -> pd.Series:
    """
    Load stock data from Yahoo Finance and resample.
    
    Args:
        symbol: Stock symbol
        start_date: Start date for data
        end_date: End date for data
        resample_frequency: Frequency for resampling ('D', 'W', 'M', 'Q', 'Y')
        
    Returns:
        pd.Series: Resampled stock price data
    """
    try:
        logger.info(f"Loading data for {symbol} from {start_date} to {end_date}")
        
        # Download data
        df = yf.download(symbol, start=start_date, end=end_date)
        
        if df.empty:
            raise ValueError(f"No data found for symbol {symbol}")
        
        # Resample to specified frequency
        if resample_frequency == "M":
            data = df["Close"].resample("M").mean()
        elif resample_frequency == "W":
            data = df["Close"].resample("W").mean()
        elif resample_frequency == "D":
            data = df["Close"]
        else:
            data = df["Close"].resample(resample_frequency).mean()
        
        # Remove NaN values
        data = data.dropna()
        
        logger.info(f"Loaded {len(data)} data points")
        return data
        
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise


def load_csv_data(file_path: str, date_column: str = "date", value_column: str = "value") -> pd.Series:
    """
    Load time series data from CSV file.
    
    Args:
        file_path: Path to CSV file
        date_column: Name of date column
        value_column: Name of value column
        
    Returns:
        pd.Series: Time series data with datetime index
    """
    try:
        logger.info(f"Loading data from {file_path}")
        
        df = pd.read_csv(file_path)
        
        # Convert date column to datetime
        df[date_column] = pd.to_datetime(df[date_column])
        
        # Set date as index
        df = df.set_index(date_column)
        
        # Extract value column
        data = df[value_column]
        
        # Remove NaN values
        data = data.dropna()
        
        logger.info(f"Loaded {len(data)} data points from CSV")
        return data
        
    except Exception as e:
        logger.error(f"Error loading CSV data: {e}")
        raise


def prepare_data_for_modeling(
    data: pd.Series,
    test_size: float = 0.2,
    validation_size: float = 0.1
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Split data into train, validation, and test sets.
    
    Args:
        data: Input time series data
        test_size: Proportion of data for testing
        validation_size: Proportion of data for validation
        
    Returns:
        Tuple of (train_data, validation_data, test_data)
    """
    total_length = len(data)
    test_length = int(total_length * test_size)
    validation_length = int(total_length * validation_size)
    train_length = total_length - test_length - validation_length
    
    train_data = data[:train_length]
    validation_data = data[train_length:train_length + validation_length]
    test_data = data[train_length + validation_length:]
    
    logger.info(f"Data split - Train: {len(train_data)}, Validation: {len(validation_data)}, Test: {len(test_data)}")
    
    return train_data, validation_data, test_data


def detect_outliers_iqr(data: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """
    Detect outliers using Interquartile Range (IQR) method.
    
    Args:
        data: Input time series data
        multiplier: IQR multiplier for outlier detection
        
    Returns:
        pd.Series: Boolean series indicating outliers
    """
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    outliers = (data < lower_bound) | (data > upper_bound)
    
    logger.info(f"Detected {outliers.sum()} outliers using IQR method")
    return outliers


def preprocess_data(
    data: pd.Series,
    remove_outliers: bool = True,
    fill_missing: bool = True,
    log_transform: bool = False
) -> pd.Series:
    """
    Preprocess time series data.
    
    Args:
        data: Input time series data
        remove_outliers: Whether to remove outliers
        fill_missing: Whether to fill missing values
        log_transform: Whether to apply log transformation
        
    Returns:
        pd.Series: Preprocessed data
    """
    processed_data = data.copy()
    
    # Fill missing values
    if fill_missing:
        processed_data = processed_data.fillna(method='ffill').fillna(method='bfill')
        logger.info("Filled missing values")
    
    # Remove outliers
    if remove_outliers:
        outliers = detect_outliers_iqr(processed_data)
        processed_data = processed_data[~outliers]
        logger.info(f"Removed {outliers.sum()} outliers")
    
    # Log transformation
    if log_transform:
        processed_data = np.log(processed_data)
        logger.info("Applied log transformation")
    
    return processed_data
