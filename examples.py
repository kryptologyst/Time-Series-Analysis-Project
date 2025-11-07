#!/usr/bin/env python3
"""
Example script demonstrating the time series analysis project.

This script shows how to use the project components programmatically
and provides examples of different use cases.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

from data_utils import (
    generate_synthetic_data,
    load_yfinance_data,
    preprocess_data,
    prepare_data_for_modeling
)
from models import (
    ExponentialSmoothingForecaster,
    ARIMAForecaster,
    ProphetForecaster,
    LSTMForecaster,
    AnomalyDetector
)
from visualization import (
    plot_time_series,
    plot_forecast_comparison,
    plot_decomposition,
    plot_anomalies
)
from evaluation import (
    calculate_metrics,
    compare_models,
    evaluate_model_performance
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_synthetic_data():
    """Example: Generate and analyze synthetic data."""
    print("="*60)
    print("EXAMPLE 1: SYNTHETIC DATA ANALYSIS")
    print("="*60)
    
    # Generate synthetic data
    data = generate_synthetic_data(
        length=500,
        trend_strength=0.05,
        seasonal_period=12,
        seasonal_strength=0.3,
        noise_level=0.1,
        anomaly_probability=0.02,
        random_state=42
    )
    
    print(f"Generated {len(data)} data points")
    print(f"Date range: {data.index[0]} to {data.index[-1]}")
    print(f"Value range: {data.min():.2f} to {data.max():.2f}")
    
    # Plot the data
    plot_time_series(data, title="Synthetic Time Series Data")
    plt.show()
    
    return data


def example_stock_data():
    """Example: Analyze stock market data."""
    print("="*60)
    print("EXAMPLE 2: STOCK MARKET DATA ANALYSIS")
    print("="*60)
    
    try:
        # Load stock data
        data = load_yfinance_data(
            symbol="AAPL",
            start_date="2020-01-01",
            end_date="2023-01-01",
            resample_frequency="M"
        )
        
        print(f"Loaded {len(data)} data points for AAPL")
        print(f"Date range: {data.index[0]} to {data.index[-1]}")
        print(f"Price range: ${data.min():.2f} to ${data.max():.2f}")
        
        # Plot the data
        plot_time_series(data, title="Apple Stock Price (Monthly)")
        plt.show()
        
        return data
        
    except Exception as e:
        print(f"Error loading stock data: {e}")
        return None


def example_forecasting(data):
    """Example: Train multiple models and compare forecasts."""
    print("="*60)
    print("EXAMPLE 3: FORECASTING COMPARISON")
    print("="*60)
    
    # Preprocess data
    processed_data = preprocess_data(data)
    
    # Split data
    train_data, validation_data, test_data = prepare_data_for_modeling(
        processed_data,
        test_size=0.2,
        validation_size=0.1
    )
    
    print(f"Data split - Train: {len(train_data)}, Test: {len(test_data)}")
    
    # Initialize models
    models = {
        'Exponential Smoothing': ExponentialSmoothingForecaster(trend='add'),
        'ARIMA': ARIMAForecaster(auto_select=True),
        'Prophet': ProphetForecaster(yearly_seasonality=True),
        'LSTM': LSTMForecaster(sequence_length=30, epochs=20)
    }
    
    # Train models and make predictions
    trained_models = {}
    forecasts = {}
    
    for model_name, model in models.items():
        print(f"Training {model_name}...")
        
        try:
            # Fit model
            model.fit(train_data)
            
            # Make predictions
            forecast = model.predict(len(test_data))
            
            trained_models[model_name] = model
            forecasts[model_name] = forecast
            
            print(f"{model_name} trained successfully")
            
        except Exception as e:
            print(f"Error training {model_name}: {e}")
    
    # Evaluate models
    print("\nModel Performance:")
    for model_name, model in trained_models.items():
        forecast = forecasts[model_name]
        test_forecast = forecast[:len(test_data)]
        
        metrics = calculate_metrics(test_data, test_forecast)
        
        print(f"\n{model_name}:")
        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  MAE: {metrics['mae']:.4f}")
        print(f"  MAPE: {metrics['mape']:.2f}%")
        print(f"  R²: {metrics['r2']:.4f}")
    
    # Plot forecast comparison
    plot_forecast_comparison(
        train_data,
        forecasts,
        title="Forecast Comparison"
    )
    plt.show()
    
    return trained_models, forecasts


def example_anomaly_detection(data):
    """Example: Detect anomalies in time series data."""
    print("="*60)
    print("EXAMPLE 4: ANOMALY DETECTION")
    print("="*60)
    
    # Initialize anomaly detector
    detector = AnomalyDetector(contamination=0.1, random_state=42)
    
    # Fit detector
    detector.fit(data)
    
    # Predict anomalies
    anomalies = detector.predict(data)
    anomaly_scores = detector.get_anomaly_score(data)
    
    print(f"Detected {anomalies.sum()} anomalies out of {len(data)} points")
    print(f"Anomaly rate: {anomalies.mean()*100:.2f}%")
    
    # Plot anomalies
    plot_anomalies(data, anomalies, title="Anomaly Detection Results")
    plt.show()
    
    return anomalies


def example_decomposition(data):
    """Example: Time series decomposition."""
    print("="*60)
    print("EXAMPLE 5: TIME SERIES DECOMPOSITION")
    print("="*60)
    
    # Perform decomposition
    plot_decomposition(data, title="Time Series Decomposition")
    plt.show()


def example_model_comparison(data):
    """Example: Compare multiple models."""
    print("="*60)
    print("EXAMPLE 6: MODEL COMPARISON")
    print("="*60)
    
    # Preprocess data
    processed_data = preprocess_data(data)
    
    # Split data
    train_data, validation_data, test_data = prepare_data_for_modeling(
        processed_data,
        test_size=0.2,
        validation_size=0.1
    )
    
    # Initialize models
    models = {
        'Exponential Smoothing': ExponentialSmoothingForecaster(trend='add'),
        'ARIMA': ARIMAForecaster(auto_select=True),
        'Prophet': ProphetForecaster(yearly_seasonality=True)
    }
    
    # Compare models
    comparison_results = compare_models(models, train_data, test_data)
    
    print("Model Comparison Results:")
    print(comparison_results.round(4))
    
    # Find best model
    best_model = comparison_results['rmse'].idxmin()
    print(f"\nBest model: {best_model}")
    print(f"RMSE: {comparison_results.loc[best_model, 'rmse']:.4f}")


def main():
    """Main function to run all examples."""
    print("TIME SERIES ANALYSIS PROJECT - EXAMPLES")
    print("="*60)
    
    try:
        # Example 1: Synthetic data
        data = example_synthetic_data()
        
        # Example 2: Stock data (optional)
        # stock_data = example_stock_data()
        
        # Example 3: Forecasting
        trained_models, forecasts = example_forecasting(data)
        
        # Example 4: Anomaly detection
        anomalies = example_anomaly_detection(data)
        
        # Example 5: Decomposition
        example_decomposition(data)
        
        # Example 6: Model comparison
        example_model_comparison(data)
        
        print("\n" + "="*60)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Error running examples: {e}")
        raise


if __name__ == "__main__":
    main()
