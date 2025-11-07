"""
Model evaluation utilities for time series forecasting.

This module provides comprehensive evaluation metrics and cross-validation
functions for time series models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging

logger = logging.getLogger(__name__)


def calculate_metrics(
    actual: pd.Series,
    predicted: pd.Series,
    metrics: List[str] = None
) -> Dict[str, float]:
    """
    Calculate various evaluation metrics for time series forecasting.
    
    Args:
        actual: Actual values
        predicted: Predicted values
        metrics: List of metrics to calculate
        
    Returns:
        Dictionary of metric names and values
    """
    if metrics is None:
        metrics = ['mse', 'rmse', 'mae', 'mape', 'smape', 'r2', 'mape_symmetric']
    
    results = {}
    
    # Ensure same length
    min_len = min(len(actual), len(predicted))
    actual = actual.iloc[:min_len]
    predicted = predicted.iloc[:min_len]
    
    # Remove any NaN values
    mask = ~(np.isnan(actual) | np.isnan(predicted))
    actual = actual[mask]
    predicted = predicted[mask]
    
    if len(actual) == 0:
        logger.warning("No valid data points for metric calculation")
        return {metric: np.nan for metric in metrics}
    
    # Calculate metrics
    if 'mse' in metrics:
        results['mse'] = mean_squared_error(actual, predicted)
    
    if 'rmse' in metrics:
        results['rmse'] = np.sqrt(mean_squared_error(actual, predicted))
    
    if 'mae' in metrics:
        results['mae'] = mean_absolute_error(actual, predicted)
    
    if 'mape' in metrics:
        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        results['mape'] = mape
    
    if 'smape' in metrics:
        # Symmetric Mean Absolute Percentage Error
        smape = np.mean(2 * np.abs(actual - predicted) / (np.abs(actual) + np.abs(predicted))) * 100
        results['smape'] = smape
    
    if 'mape_symmetric' in metrics:
        # Alternative symmetric MAPE
        mape_sym = np.mean(np.abs(actual - predicted) / ((np.abs(actual) + np.abs(predicted)) / 2)) * 100
        results['mape_symmetric'] = mape_sym
    
    if 'r2' in metrics:
        results['r2'] = r2_score(actual, predicted)
    
    if 'mape_log' in metrics:
        # Log-based MAPE
        mape_log = np.mean(np.abs(np.log(actual) - np.log(predicted))) * 100
        results['mape_log'] = mape_log
    
    if 'theil_u' in metrics:
        # Theil's U statistic
        theil_u = np.sqrt(np.mean((actual - predicted) ** 2)) / np.sqrt(np.mean(actual ** 2))
        results['theil_u'] = theil_u
    
    return results


def time_series_cross_validation(
    model,
    data: pd.Series,
    n_splits: int = 5,
    test_size: float = 0.2,
    metrics: List[str] = None
) -> Dict[str, List[float]]:
    """
    Perform time series cross-validation.
    
    Args:
        model: Model object with fit and predict methods
        data: Time series data
        n_splits: Number of CV splits
        test_size: Proportion of data for testing
        metrics: List of metrics to calculate
        
    Returns:
        Dictionary of metric names and lists of values across folds
    """
    if metrics is None:
        metrics = ['mse', 'rmse', 'mae', 'mape']
    
    results = {metric: [] for metric in metrics}
    
    data_length = len(data)
    test_length = int(data_length * test_size)
    
    for i in range(n_splits):
        # Calculate split indices
        start_idx = i * (data_length - test_length) // n_splits
        end_idx = start_idx + (data_length - test_length)
        
        train_data = data.iloc[start_idx:end_idx]
        test_data = data.iloc[end_idx:end_idx + test_length]
        
        if len(test_data) == 0:
            continue
        
        try:
            # Fit model and predict
            model.fit(train_data)
            predictions = model.predict(len(test_data))
            
            # Calculate metrics
            fold_metrics = calculate_metrics(test_data, predictions, metrics)
            
            # Store results
            for metric in metrics:
                results[metric].append(fold_metrics[metric])
                
        except Exception as e:
            logger.error(f"Error in CV fold {i}: {e}")
            for metric in metrics:
                results[metric].append(np.nan)
    
    return results


def evaluate_model_performance(
    model,
    train_data: pd.Series,
    test_data: pd.Series,
    metrics: List[str] = None
) -> Dict[str, float]:
    """
    Evaluate model performance on test data.
    
    Args:
        model: Model object with fit and predict methods
        train_data: Training data
        test_data: Test data
        metrics: List of metrics to calculate
        
    Returns:
        Dictionary of metric names and values
    """
    if metrics is None:
        metrics = ['mse', 'rmse', 'mae', 'mape', 'r2']
    
    try:
        # Fit model
        model.fit(train_data)
        
        # Make predictions
        predictions = model.predict(len(test_data))
        
        # Calculate metrics
        results = calculate_metrics(test_data, predictions, metrics)
        
        logger.info(f"Model evaluation completed. RMSE: {results.get('rmse', 'N/A'):.4f}")
        
        return results
        
    except Exception as e:
        logger.error(f"Error evaluating model: {e}")
        return {metric: np.nan for metric in metrics}


def compare_models(
    models: Dict[str, Any],
    train_data: pd.Series,
    test_data: pd.Series,
    metrics: List[str] = None
) -> pd.DataFrame:
    """
    Compare multiple models on the same dataset.
    
    Args:
        models: Dictionary of model names and model objects
        train_data: Training data
        test_data: Test data
        metrics: List of metrics to calculate
        
    Returns:
        DataFrame with model comparison results
    """
    if metrics is None:
        metrics = ['mse', 'rmse', 'mae', 'mape', 'r2']
    
    results = []
    
    for model_name, model in models.items():
        logger.info(f"Evaluating model: {model_name}")
        
        try:
            # Evaluate model
            model_metrics = evaluate_model_performance(model, train_data, test_data, metrics)
            model_metrics['model'] = model_name
            results.append(model_metrics)
            
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
            # Add failed model with NaN values
            failed_metrics = {metric: np.nan for metric in metrics}
            failed_metrics['model'] = model_name
            results.append(failed_metrics)
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df.set_index('model')
    
    return results_df


def calculate_forecast_accuracy(
    actual: pd.Series,
    predicted: pd.Series,
    horizon: int = 1
) -> Dict[str, float]:
    """
    Calculate forecast accuracy metrics for different horizons.
    
    Args:
        actual: Actual values
        predicted: Predicted values
        horizon: Forecast horizon
        
    Returns:
        Dictionary of accuracy metrics
    """
    if len(actual) != len(predicted):
        min_len = min(len(actual), len(predicted))
        actual = actual.iloc[:min_len]
        predicted = predicted.iloc[:min_len]
    
    # Calculate basic metrics
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)
    
    # Calculate percentage errors
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    smape = np.mean(2 * np.abs(actual - predicted) / (np.abs(actual) + np.abs(predicted))) * 100
    
    # Calculate directional accuracy
    if len(actual) > 1:
        actual_direction = np.diff(actual) > 0
        predicted_direction = np.diff(predicted) > 0
        directional_accuracy = np.mean(actual_direction == predicted_direction) * 100
    else:
        directional_accuracy = np.nan
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'smape': smape,
        'directional_accuracy': directional_accuracy
    }


def calculate_model_confidence(
    model,
    data: pd.Series,
    n_bootstrap: int = 100,
    confidence_level: float = 0.95
) -> Dict[str, Any]:
    """
    Calculate model confidence intervals using bootstrap.
    
    Args:
        model: Model object
        data: Time series data
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level for intervals
        
    Returns:
        Dictionary with confidence intervals and statistics
    """
    predictions_list = []
    
    for i in range(n_bootstrap):
        try:
            # Create bootstrap sample
            bootstrap_sample = data.sample(n=len(data), replace=True).sort_index()
            
            # Fit model and predict
            model_copy = model.__class__(**model.__dict__)
            model_copy.fit(bootstrap_sample)
            predictions = model_copy.predict(len(data))
            
            predictions_list.append(predictions.values)
            
        except Exception as e:
            logger.warning(f"Bootstrap iteration {i} failed: {e}")
            continue
    
    if not predictions_list:
        logger.error("All bootstrap iterations failed")
        return {}
    
    # Calculate confidence intervals
    predictions_array = np.array(predictions_list)
    
    alpha = 1 - confidence_level
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100
    
    lower_bound = np.percentile(predictions_array, lower_percentile, axis=0)
    upper_bound = np.percentile(predictions_array, upper_percentile, axis=0)
    mean_prediction = np.mean(predictions_array, axis=0)
    
    return {
        'mean_prediction': mean_prediction,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'confidence_level': confidence_level,
        'n_bootstrap': len(predictions_list)
    }


def calculate_feature_importance(
    model,
    data: pd.Series,
    feature_names: List[str] = None
) -> Dict[str, float]:
    """
    Calculate feature importance for time series models.
    
    Args:
        model: Model object
        data: Time series data
        feature_names: Names of features
        
    Returns:
        Dictionary of feature names and importance scores
    """
    # This is a placeholder implementation
    # Real implementation would depend on the specific model type
    
    if hasattr(model, 'feature_importances_'):
        # For models with built-in feature importance
        importances = model.feature_importances_
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(importances))]
        
        return dict(zip(feature_names, importances))
    
    else:
        # For models without built-in feature importance
        logger.warning("Model does not support feature importance calculation")
        return {}


def generate_evaluation_report(
    results: Dict[str, Any],
    model_name: str = "Model",
    save_path: Optional[str] = None
) -> str:
    """
    Generate a comprehensive evaluation report.
    
    Args:
        results: Dictionary of evaluation results
        model_name: Name of the model
        save_path: Path to save the report
        
    Returns:
        String containing the evaluation report
    """
    report = f"""
# Evaluation Report for {model_name}

## Model Performance Metrics

"""
    
    # Add metrics section
    if 'metrics' in results:
        report += "### Performance Metrics\n\n"
        for metric, value in results['metrics'].items():
            report += f"- **{metric.upper()}**: {value:.4f}\n"
        report += "\n"
    
    # Add cross-validation results
    if 'cv_results' in results:
        report += "### Cross-Validation Results\n\n"
        for metric, values in results['cv_results'].items():
            mean_val = np.mean(values)
            std_val = np.std(values)
            report += f"- **{metric.upper()}**: {mean_val:.4f} ± {std_val:.4f}\n"
        report += "\n"
    
    # Add confidence intervals
    if 'confidence_intervals' in results:
        report += "### Confidence Intervals\n\n"
        ci_info = results['confidence_intervals']
        report += f"- **Confidence Level**: {ci_info['confidence_level']:.1%}\n"
        report += f"- **Bootstrap Samples**: {ci_info['n_bootstrap']}\n\n"
    
    # Add recommendations
    report += "### Recommendations\n\n"
    
    if 'metrics' in results:
        metrics = results['metrics']
        
        if metrics.get('mape', float('inf')) < 10:
            report += "- Model shows excellent accuracy (MAPE < 10%)\n"
        elif metrics.get('mape', float('inf')) < 20:
            report += "- Model shows good accuracy (MAPE < 20%)\n"
        else:
            report += "- Model accuracy could be improved (MAPE > 20%)\n"
        
        if metrics.get('r2', 0) > 0.8:
            report += "- Model explains most of the variance (R² > 0.8)\n"
        elif metrics.get('r2', 0) > 0.5:
            report += "- Model explains moderate variance (R² > 0.5)\n"
        else:
            report += "- Model explains limited variance (R² < 0.5)\n"
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(report)
        logger.info(f"Evaluation report saved to {save_path}")
    
    return report
