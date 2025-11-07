"""
Unit tests for time series analysis project.

This module provides comprehensive tests for all components of the project.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
import sys
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data_utils import (
    generate_synthetic_data,
    load_yfinance_data,
    preprocess_data,
    detect_outliers_iqr,
    prepare_data_for_modeling
)
from models import (
    ExponentialSmoothingForecaster,
    ARIMAForecaster,
    ProphetForecaster,
    LSTMForecaster,
    AnomalyDetector
)
from evaluation import (
    calculate_metrics,
    evaluate_model_performance,
    compare_models
)


class TestDataUtils:
    """Test cases for data utilities."""
    
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        data = generate_synthetic_data(length=100, random_state=42)
        
        assert isinstance(data, pd.Series)
        assert len(data) == 100
        assert data.index.name is None
        assert not data.empty
        assert not data.isna().any()
    
    def test_generate_synthetic_data_with_anomalies(self):
        """Test synthetic data generation with anomalies."""
        data = generate_synthetic_data(
            length=100, 
            anomaly_probability=0.1, 
            random_state=42
        )
        
        assert isinstance(data, pd.Series)
        assert len(data) == 100
        assert not data.empty
    
    @patch('yfinance.download')
    def test_load_yfinance_data(self, mock_download):
        """Test loading data from Yahoo Finance."""
        # Mock the yfinance response
        mock_data = pd.DataFrame({
            'Close': [100, 101, 102, 103, 104]
        }, index=pd.date_range('2020-01-01', periods=5))
        mock_download.return_value = mock_data
        
        data = load_yfinance_data('MSFT', '2020-01-01', '2020-01-05')
        
        assert isinstance(data, pd.Series)
        assert len(data) == 5
        assert not data.empty
    
    def test_preprocess_data(self):
        """Test data preprocessing."""
        # Create test data with outliers
        data = pd.Series([1, 2, 3, 100, 5, 6, 7, 8, 9, 10])
        
        processed = preprocess_data(data, remove_outliers=True)
        
        assert isinstance(processed, pd.Series)
        assert len(processed) <= len(data)
        assert not processed.empty
    
    def test_detect_outliers_iqr(self):
        """Test outlier detection using IQR method."""
        # Create test data with outliers
        data = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100])
        
        outliers = detect_outliers_iqr(data)
        
        assert isinstance(outliers, pd.Series)
        assert outliers.dtype == bool
        assert outliers.sum() > 0  # Should detect the outlier
    
    def test_prepare_data_for_modeling(self):
        """Test data splitting for modeling."""
        data = pd.Series(range(100))
        
        train, val, test = prepare_data_for_modeling(data, test_size=0.2, validation_size=0.1)
        
        assert len(train) + len(val) + len(test) == len(data)
        assert len(test) == 20  # 20% of 100
        assert len(val) == 10   # 10% of 100
        assert len(train) == 70  # Remaining 70%


class TestModels:
    """Test cases for forecasting models."""
    
    def test_exponential_smoothing_forecaster(self):
        """Test exponential smoothing forecaster."""
        # Create test data
        data = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        
        model = ExponentialSmoothingForecaster(trend='add')
        model.fit(data)
        
        forecast = model.predict(5)
        model_info = model.get_model_info()
        
        assert isinstance(forecast, pd.Series)
        assert len(forecast) == 5
        assert model_info['model_type'] == 'Exponential Smoothing'
    
    def test_arima_forecaster(self):
        """Test ARIMA forecaster."""
        # Create test data
        data = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        
        model = ARIMAForecaster(auto_select=False, order=(1, 1, 1))
        model.fit(data)
        
        forecast = model.predict(5)
        model_info = model.get_model_info()
        
        assert isinstance(forecast, pd.Series)
        assert len(forecast) == 5
        assert model_info['model_type'] == 'ARIMA'
    
    @patch('prophet.Prophet')
    def test_prophet_forecaster(self, mock_prophet):
        """Test Prophet forecaster."""
        # Mock Prophet
        mock_model = MagicMock()
        mock_prophet.return_value = mock_model
        
        # Create test data
        data = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        
        model = ProphetForecaster()
        model.fit(data)
        
        # Mock forecast
        mock_forecast = pd.DataFrame({
            'yhat': [11, 12, 13, 14, 15]
        })
        mock_model.predict.return_value = mock_forecast
        
        forecast = model.predict(5)
        model_info = model.get_model_info()
        
        assert isinstance(forecast, pd.Series)
        assert len(forecast) == 5
        assert model_info['model_type'] == 'Prophet'
    
    def test_lstm_forecaster(self):
        """Test LSTM forecaster."""
        # Create test data
        data = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        
        model = LSTMForecaster(sequence_length=3, epochs=1)
        model.fit(data)
        
        forecast = model.predict(5)
        model_info = model.get_model_info()
        
        assert isinstance(forecast, pd.Series)
        assert len(forecast) == 5
        assert model_info['model_type'] == 'LSTM'
    
    def test_anomaly_detector(self):
        """Test anomaly detector."""
        # Create test data with anomalies
        data = pd.Series([1, 2, 3, 4, 5, 100, 7, 8, 9, 10])
        
        detector = AnomalyDetector(contamination=0.1)
        detector.fit(data)
        
        anomalies = detector.predict(data)
        scores = detector.get_anomaly_score(data)
        
        assert isinstance(anomalies, pd.Series)
        assert isinstance(scores, pd.Series)
        assert anomalies.dtype == bool
        assert len(anomalies) == len(data)
        assert len(scores) == len(data)


class TestEvaluation:
    """Test cases for evaluation utilities."""
    
    def test_calculate_metrics(self):
        """Test metric calculation."""
        actual = pd.Series([1, 2, 3, 4, 5])
        predicted = pd.Series([1.1, 2.1, 3.1, 4.1, 5.1])
        
        metrics = calculate_metrics(actual, predicted)
        
        assert isinstance(metrics, dict)
        assert 'mse' in metrics
        assert 'rmse' in metrics
        assert 'mae' in metrics
        assert 'mape' in metrics
        assert 'r2' in metrics
        
        # Check that metrics are reasonable
        assert metrics['mse'] > 0
        assert metrics['rmse'] > 0
        assert metrics['mae'] > 0
    
    def test_evaluate_model_performance(self):
        """Test model performance evaluation."""
        # Create test data
        train_data = pd.Series([1, 2, 3, 4, 5, 6, 7, 8])
        test_data = pd.Series([9, 10, 11, 12])
        
        model = ExponentialSmoothingForecaster(trend='add')
        
        metrics = evaluate_model_performance(model, train_data, test_data)
        
        assert isinstance(metrics, dict)
        assert 'mse' in metrics
        assert 'rmse' in metrics
        assert 'mae' in metrics
    
    def test_compare_models(self):
        """Test model comparison."""
        # Create test data
        train_data = pd.Series([1, 2, 3, 4, 5, 6, 7, 8])
        test_data = pd.Series([9, 10, 11, 12])
        
        models = {
            'ES': ExponentialSmoothingForecaster(trend='add'),
            'ARIMA': ARIMAForecaster(auto_select=False, order=(1, 1, 1))
        }
        
        comparison = compare_models(models, train_data, test_data)
        
        assert isinstance(comparison, pd.DataFrame)
        assert len(comparison) == 2  # Two models
        assert 'mse' in comparison.columns
        assert 'rmse' in comparison.columns


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_workflow(self):
        """Test complete end-to-end workflow."""
        # Generate synthetic data
        data = generate_synthetic_data(length=100, random_state=42)
        
        # Preprocess data
        processed_data = preprocess_data(data)
        
        # Split data
        train_data, val_data, test_data = prepare_data_for_modeling(processed_data)
        
        # Train model
        model = ExponentialSmoothingForecaster(trend='add')
        model.fit(train_data)
        
        # Make predictions
        forecast = model.predict(len(test_data))
        
        # Evaluate model
        metrics = calculate_metrics(test_data, forecast)
        
        # Assertions
        assert len(forecast) == len(test_data)
        assert 'rmse' in metrics
        assert metrics['rmse'] > 0
    
    def test_anomaly_detection_workflow(self):
        """Test anomaly detection workflow."""
        # Generate data with anomalies
        data = generate_synthetic_data(
            length=100, 
            anomaly_probability=0.1, 
            random_state=42
        )
        
        # Detect anomalies
        detector = AnomalyDetector(contamination=0.1)
        detector.fit(data)
        anomalies = detector.predict(data)
        
        # Assertions
        assert isinstance(anomalies, pd.Series)
        assert anomalies.sum() > 0  # Should detect some anomalies


# Fixtures for common test data
@pytest.fixture
def sample_data():
    """Sample time series data for testing."""
    return pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])


@pytest.fixture
def sample_data_with_trend():
    """Sample time series data with trend."""
    return pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])


@pytest.fixture
def sample_data_with_anomalies():
    """Sample time series data with anomalies."""
    return pd.Series([1, 2, 3, 4, 5, 100, 7, 8, 9, 10])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
