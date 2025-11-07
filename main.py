"""
Main script for time series analysis project.

This script demonstrates the complete workflow of the time series analysis project,
including data generation, model training, evaluation, and visualization.
"""

import sys
from pathlib import Path
import logging
import yaml
import pandas as pd
import numpy as np
from typing import Dict, Any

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
    plot_anomalies,
    plot_model_performance
)
from evaluation import (
    calculate_metrics,
    compare_models,
    evaluate_model_performance,
    generate_evaluation_report
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/time_series_analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info("Configuration loaded successfully")
        return config
    except FileNotFoundError:
        logger.warning("Configuration file not found, using default settings")
        return {}


def setup_directories():
    """Create necessary directories for the project."""
    directories = ['logs', 'data', 'models', 'notebooks', 'tests']
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        logger.info(f"Created directory: {directory}")


def generate_or_load_data(config: Dict[str, Any]) -> pd.Series:
    """Generate synthetic data or load real data based on configuration."""
    
    data_config = config.get('data', {})
    source = data_config.get('source', 'synthetic')
    
    if source == 'synthetic':
        logger.info("Generating synthetic data")
        synthetic_config = data_config.get('synthetic', {})
        
        data = generate_synthetic_data(
            length=synthetic_config.get('length', 1000),
            trend_strength=synthetic_config.get('trend_strength', 0.1),
            seasonal_period=synthetic_config.get('seasonal_period', 12),
            seasonal_strength=synthetic_config.get('seasonal_strength', 0.5),
            noise_level=synthetic_config.get('noise_level', 0.1),
            anomaly_probability=synthetic_config.get('anomaly_probability', 0.05)
        )
        
    elif source == 'yfinance':
        logger.info("Loading data from Yahoo Finance")
        data = load_yfinance_data(
            symbol=data_config.get('yfinance_symbol', 'MSFT'),
            start_date=data_config.get('start_date', '2020-01-01'),
            end_date=data_config.get('end_date', '2023-01-01'),
            resample_frequency=data_config.get('resample_frequency', 'M')
        )
        
    else:
        raise ValueError(f"Unknown data source: {source}")
    
    logger.info(f"Data loaded successfully: {len(data)} points")
    return data


def preprocess_data_pipeline(data: pd.Series, config: Dict[str, Any]) -> pd.Series:
    """Apply preprocessing pipeline to the data."""
    
    logger.info("Applying preprocessing pipeline")
    
    # Apply preprocessing
    processed_data = preprocess_data(
        data,
        remove_outliers=True,
        fill_missing=True,
        log_transform=False
    )
    
    logger.info(f"Preprocessing completed: {len(processed_data)} points remaining")
    return processed_data


def train_models(data: pd.Series, config: Dict[str, Any]) -> Dict[str, Any]:
    """Train multiple forecasting models."""
    
    logger.info("Training forecasting models")
    
    # Split data
    train_data, validation_data, test_data = prepare_data_for_modeling(
        data,
        test_size=config.get('forecasting', {}).get('test_size', 0.2),
        validation_size=0.1
    )
    
    # Initialize models
    models = {}
    
    # Exponential Smoothing
    es_config = config.get('models', {}).get('exponential_smoothing', {})
    models['Exponential Smoothing'] = ExponentialSmoothingForecaster(
        trend=es_config.get('trend', 'add'),
        seasonal=es_config.get('seasonal', None),
        seasonal_periods=es_config.get('seasonal_periods', 12)
    )
    
    # ARIMA
    arima_config = config.get('models', {}).get('arima', {})
    models['ARIMA'] = ARIMAForecaster(
        auto_select=True,
        order=tuple(arima_config.get('order', [1, 1, 1]))
    )
    
    # Prophet
    prophet_config = config.get('models', {}).get('prophet', {})
    models['Prophet'] = ProphetForecaster(
        yearly_seasonality=prophet_config.get('yearly_seasonality', True),
        weekly_seasonality=prophet_config.get('weekly_seasonality', False),
        daily_seasonality=prophet_config.get('daily_seasonality', False),
        seasonality_mode=prophet_config.get('seasonality_mode', 'additive')
    )
    
    # LSTM
    lstm_config = config.get('models', {}).get('lstm', {})
    models['LSTM'] = LSTMForecaster(
        sequence_length=lstm_config.get('sequence_length', 60),
        hidden_size=lstm_config.get('hidden_size', 50),
        num_layers=lstm_config.get('num_layers', 2),
        dropout=lstm_config.get('dropout', 0.2),
        epochs=lstm_config.get('epochs', 100),
        batch_size=lstm_config.get('batch_size', 32),
        learning_rate=lstm_config.get('learning_rate', 0.001)
    )
    
    # Train models
    trained_models = {}
    forecasts = {}
    
    for model_name, model in models.items():
        try:
            logger.info(f"Training {model_name}")
            
            # Fit model
            model.fit(train_data)
            
            # Make predictions
            forecast_steps = config.get('forecasting', {}).get('forecast_steps', 12)
            forecast = model.predict(forecast_steps)
            
            trained_models[model_name] = model
            forecasts[model_name] = forecast
            
            logger.info(f"{model_name} trained successfully")
            
        except Exception as e:
            logger.error(f"Error training {model_name}: {e}")
    
    return {
        'models': trained_models,
        'forecasts': forecasts,
        'train_data': train_data,
        'validation_data': validation_data,
        'test_data': test_data
    }


def evaluate_models(results: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate trained models and generate performance metrics."""
    
    logger.info("Evaluating models")
    
    models = results['models']
    forecasts = results['forecasts']
    test_data = results['test_data']
    
    # Calculate metrics for each model
    model_metrics = {}
    
    for model_name, model in models.items():
        try:
            forecast = forecasts[model_name]
            
            # Evaluate on test data
            test_forecast = forecast[:len(test_data)]
            metrics = calculate_metrics(test_data, test_forecast)
            model_metrics[model_name] = metrics
            
            logger.info(f"{model_name} - RMSE: {metrics.get('rmse', 'N/A'):.4f}")
            
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
    
    # Model comparison
    comparison_results = compare_models(models, results['train_data'], test_data)
    
    return {
        'model_metrics': model_metrics,
        'comparison_results': comparison_results
    }


def detect_anomalies(data: pd.Series, config: Dict[str, Any]) -> Dict[str, Any]:
    """Detect anomalies in the time series data."""
    
    logger.info("Detecting anomalies")
    
    anomaly_config = config.get('anomaly_detection', {}).get('isolation_forest', {})
    
    detector = AnomalyDetector(
        contamination=anomaly_config.get('contamination', 0.1),
        random_state=anomaly_config.get('random_state', 42)
    )
    
    # Fit detector
    detector.fit(data)
    
    # Predict anomalies
    anomalies = detector.predict(data)
    anomaly_scores = detector.get_anomaly_score(data)
    
    logger.info(f"Detected {anomalies.sum()} anomalies")
    
    return {
        'anomalies': anomalies,
        'anomaly_scores': anomaly_scores,
        'detector': detector
    }


def create_visualizations(data: pd.Series, results: Dict[str, Any], config: Dict[str, Any]):
    """Create comprehensive visualizations."""
    
    logger.info("Creating visualizations")
    
    # Create plots directory
    plots_dir = Path("plots")
    plots_dir.mkdir(exist_ok=True)
    
    # Plot original data
    plot_time_series(
        data,
        title="Original Time Series Data",
        save_path="plots/original_data.png"
    )
    
    # Plot decomposition
    plot_decomposition(
        data,
        title="Time Series Decomposition",
        save_path="plots/decomposition.png"
    )
    
    # Plot forecast comparison
    if results.get('forecasts'):
        plot_forecast_comparison(
            results['train_data'],
            results['forecasts'],
            title="Forecast Comparison",
            save_path="plots/forecast_comparison.png"
        )
    
    # Plot model performance
    if results.get('model_metrics'):
        plot_model_performance(
            results['model_metrics'],
            title="Model Performance Comparison",
            save_path="plots/model_performance.png"
        )
    
    # Plot anomalies
    if results.get('anomalies') is not None:
        plot_anomalies(
            data,
            results['anomalies'],
            title="Anomaly Detection Results",
            save_path="plots/anomalies.png"
        )
    
    logger.info("Visualizations created successfully")


def save_results(results: Dict[str, Any], config: Dict[str, Any]):
    """Save results to files."""
    
    logger.info("Saving results")
    
    # Save forecasts
    if results.get('forecasts'):
        forecasts_df = pd.DataFrame(results['forecasts'])
        forecasts_df.to_csv('data/forecasts.csv')
        logger.info("Forecasts saved to data/forecasts.csv")
    
    # Save model metrics
    if results.get('model_metrics'):
        metrics_df = pd.DataFrame(results['model_metrics']).T
        metrics_df.to_csv('data/model_metrics.csv')
        logger.info("Model metrics saved to data/model_metrics.csv")
    
    # Save anomalies
    if results.get('anomalies') is not None:
        anomalies_df = pd.DataFrame({
            'anomaly': results['anomalies'],
            'anomaly_score': results['anomaly_scores']
        })
        anomalies_df.to_csv('data/anomalies.csv')
        logger.info("Anomaly results saved to data/anomalies.csv")
    
    # Save model information
    if results.get('models'):
        model_info = []
        for model_name, model in results['models'].items():
            info = model.get_model_info()
            info['model_name'] = model_name
            model_info.append(info)
        
        model_info_df = pd.DataFrame(model_info)
        model_info_df.to_csv('data/model_info.csv')
        logger.info("Model information saved to data/model_info.csv")


def generate_report(results: Dict[str, Any], config: Dict[str, Any]):
    """Generate comprehensive analysis report."""
    
    logger.info("Generating analysis report")
    
    report = f"""
# Time Series Analysis Report

## Overview
This report presents the results of a comprehensive time series analysis project.

## Data Summary
- **Data Points**: {len(results.get('train_data', [])) + len(results.get('test_data', []))}
- **Training Points**: {len(results.get('train_data', []))}
- **Test Points**: {len(results.get('test_data', []))}

## Model Performance

"""
    
    # Add model performance section
    if results.get('model_metrics'):
        report += "### Performance Metrics\n\n"
        for model_name, metrics in results['model_metrics'].items():
            report += f"#### {model_name}\n"
            for metric, value in metrics.items():
                report += f"- **{metric.upper()}**: {value:.4f}\n"
            report += "\n"
    
    # Add anomaly detection section
    if results.get('anomalies') is not None:
        report += "### Anomaly Detection\n\n"
        report += f"- **Total Anomalies**: {results['anomalies'].sum()}\n"
        report += f"- **Anomaly Rate**: {results['anomalies'].mean()*100:.2f}%\n\n"
    
    # Add recommendations
    report += "### Recommendations\n\n"
    
    if results.get('model_metrics'):
        best_model = min(results['model_metrics'].items(), 
                        key=lambda x: x[1].get('rmse', float('inf')))
        report += f"- **Best Model**: {best_model[0]} (RMSE: {best_model[1].get('rmse', 'N/A'):.4f})\n"
    
    report += "- Consider ensemble methods for improved accuracy\n"
    report += "- Regular model retraining is recommended\n"
    report += "- Monitor for concept drift in production\n\n"
    
    # Save report
    with open('analysis_report.md', 'w') as f:
        f.write(report)
    
    logger.info("Analysis report generated")


def main():
    """Main execution function."""
    
    logger.info("Starting time series analysis project")
    
    try:
        # Setup
        setup_directories()
        config = load_config()
        
        # Data pipeline
        data = generate_or_load_data(config)
        processed_data = preprocess_data_pipeline(data, config)
        
        # Model training
        results = train_models(processed_data, config)
        
        # Model evaluation
        evaluation_results = evaluate_models(results, config)
        results.update(evaluation_results)
        
        # Anomaly detection
        anomaly_results = detect_anomalies(processed_data, config)
        results.update(anomaly_results)
        
        # Visualization
        create_visualizations(processed_data, results, config)
        
        # Save results
        save_results(results, config)
        
        # Generate report
        generate_report(results, config)
        
        logger.info("Time series analysis project completed successfully")
        
        # Print summary
        print("\n" + "="*50)
        print("TIME SERIES ANALYSIS PROJECT SUMMARY")
        print("="*50)
        print(f"Data points processed: {len(processed_data)}")
        print(f"Models trained: {len(results.get('models', {}))}")
        print(f"Anomalies detected: {results.get('anomalies', pd.Series()).sum()}")
        print("\nResults saved to:")
        print("- data/forecasts.csv")
        print("- data/model_metrics.csv")
        print("- data/anomalies.csv")
        print("- data/model_info.csv")
        print("- plots/ (visualization files)")
        print("- analysis_report.md")
        print("\nTo run the interactive dashboard:")
        print("streamlit run streamlit_app.py")
        print("="*50)
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        raise


if __name__ == "__main__":
    main()
