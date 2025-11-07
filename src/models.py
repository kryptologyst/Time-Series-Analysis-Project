"""
Time series forecasting models.

This module provides implementations of various time series forecasting methods
including exponential smoothing, ARIMA, Prophet, and deep learning approaches.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
from abc import ABC, abstractmethod

# Traditional time series models
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from prophet import Prophet

# Deep learning models
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

# Anomaly detection
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class BaseForecaster(ABC):
    """Abstract base class for time series forecasters."""
    
    @abstractmethod
    def fit(self, data: pd.Series) -> 'BaseForecaster':
        """Fit the model to the data."""
        pass
    
    @abstractmethod
    def predict(self, steps: int) -> pd.Series:
        """Make predictions for future steps."""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and parameters."""
        pass


class ExponentialSmoothingForecaster(BaseForecaster):
    """Exponential Smoothing forecaster with Holt-Winters method."""
    
    def __init__(
        self,
        trend: str = "add",
        seasonal: Optional[str] = None,
        seasonal_periods: int = 12,
        damped: bool = False
    ):
        self.trend = trend
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods
        self.damped = damped
        self.model = None
        self.fitted_model = None
        
    def fit(self, data: pd.Series) -> 'ExponentialSmoothingForecaster':
        """Fit the exponential smoothing model."""
        try:
            self.model = ExponentialSmoothing(
                data,
                trend=self.trend,
                seasonal=self.seasonal,
                seasonal_periods=self.seasonal_periods,
                damped=self.damped
            )
            self.fitted_model = self.model.fit()
            logger.info("Exponential smoothing model fitted successfully")
            return self
        except Exception as e:
            logger.error(f"Error fitting exponential smoothing model: {e}")
            raise
    
    def predict(self, steps: int) -> pd.Series:
        """Make predictions for future steps."""
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before making predictions")
        
        forecast = self.fitted_model.forecast(steps=steps)
        return forecast
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "model_type": "Exponential Smoothing",
            "trend": self.trend,
            "seasonal": self.seasonal,
            "seasonal_periods": self.seasonal_periods,
            "damped": self.damped,
            "aic": self.fitted_model.aic if self.fitted_model else None,
            "bic": self.fitted_model.bic if self.fitted_model else None
        }


class ARIMAForecaster(BaseForecaster):
    """ARIMA forecaster with automatic parameter selection."""
    
    def __init__(self, auto_select: bool = True, order: Tuple[int, int, int] = (1, 1, 1)):
        self.auto_select = auto_select
        self.order = order
        self.model = None
        self.fitted_model = None
        
    def fit(self, data: pd.Series) -> 'ARIMAForecaster':
        """Fit the ARIMA model."""
        try:
            if self.auto_select:
                # Use auto_arima for automatic parameter selection
                self.fitted_model = auto_arima(
                    data,
                    start_p=0, start_q=0,
                    max_p=5, max_q=5,
                    seasonal=True,
                    stepwise=True,
                    suppress_warnings=True,
                    error_action='ignore'
                )
                self.order = self.fitted_model.order
            else:
                # Use manual order
                self.model = ARIMA(data, order=self.order)
                self.fitted_model = self.model.fit()
            
            logger.info(f"ARIMA model fitted with order {self.order}")
            return self
        except Exception as e:
            logger.error(f"Error fitting ARIMA model: {e}")
            raise
    
    def predict(self, steps: int) -> pd.Series:
        """Make predictions for future steps."""
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before making predictions")
        
        forecast = self.fitted_model.predict(n_periods=steps)
        return forecast
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "model_type": "ARIMA",
            "order": self.order,
            "auto_select": self.auto_select,
            "aic": self.fitted_model.aic() if self.fitted_model else None,
            "bic": self.fitted_model.bic() if self.fitted_model else None
        }


class ProphetForecaster(BaseForecaster):
    """Prophet forecaster for time series with seasonality."""
    
    def __init__(
        self,
        yearly_seasonality: bool = True,
        weekly_seasonality: bool = False,
        daily_seasonality: bool = False,
        seasonality_mode: str = "additive"
    ):
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.seasonality_mode = seasonality_mode
        self.model = None
        
    def fit(self, data: pd.Series) -> 'ProphetForecaster':
        """Fit the Prophet model."""
        try:
            # Prepare data for Prophet
            df = pd.DataFrame({
                'ds': data.index,
                'y': data.values
            })
            
            self.model = Prophet(
                yearly_seasonality=self.yearly_seasonality,
                weekly_seasonality=self.weekly_seasonality,
                daily_seasonality=self.daily_seasonality,
                seasonality_mode=self.seasonality_mode
            )
            
            self.model.fit(df)
            logger.info("Prophet model fitted successfully")
            return self
        except Exception as e:
            logger.error(f"Error fitting Prophet model: {e}")
            raise
    
    def predict(self, steps: int) -> pd.Series:
        """Make predictions for future steps."""
        if self.model is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=steps)
        forecast = self.model.predict(future)
        
        # Return only the forecasted values
        forecast_values = forecast['yhat'].tail(steps)
        return forecast_values
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "model_type": "Prophet",
            "yearly_seasonality": self.yearly_seasonality,
            "weekly_seasonality": self.weekly_seasonality,
            "daily_seasonality": self.daily_seasonality,
            "seasonality_mode": self.seasonality_mode
        }


class LSTMForecaster(BaseForecaster):
    """LSTM-based forecaster for time series."""
    
    def __init__(
        self,
        sequence_length: int = 60,
        hidden_size: int = 50,
        num_layers: int = 2,
        dropout: float = 0.2,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.001
    ):
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.model = None
        self.scaler = MinMaxScaler()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM training."""
        X, y = [], []
        for i in range(self.sequence_length, len(data)):
            X.append(data[i-self.sequence_length:i])
            y.append(data[i])
        return np.array(X), np.array(y)
    
    def fit(self, data: pd.Series) -> 'LSTMForecaster':
        """Fit the LSTM model."""
        try:
            # Prepare data
            scaled_data = self.scaler.fit_transform(data.values.reshape(-1, 1)).flatten()
            X, y = self._create_sequences(scaled_data)
            
            # Convert to tensors
            X = torch.FloatTensor(X).to(self.device)
            y = torch.FloatTensor(y).to(self.device)
            
            # Create model
            self.model = LSTMModel(
                input_size=1,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                dropout=self.dropout
            ).to(self.device)
            
            # Training
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
            
            for epoch in range(self.epochs):
                self.model.train()
                optimizer.zero_grad()
                outputs = self.model(X)
                loss = criterion(outputs, y)
                loss.backward()
                optimizer.step()
                
                if epoch % 20 == 0:
                    logger.info(f"Epoch {epoch}, Loss: {loss.item():.6f}")
            
            logger.info("LSTM model fitted successfully")
            return self
        except Exception as e:
            logger.error(f"Error fitting LSTM model: {e}")
            raise
    
    def predict(self, steps: int) -> pd.Series:
        """Make predictions for future steps."""
        if self.model is None:
            raise ValueError("Model must be fitted before making predictions")
        
        self.model.eval()
        with torch.no_grad():
            # Get last sequence
            last_sequence = self.scaler.transform(
                self.last_data[-self.sequence_length:].values.reshape(-1, 1)
            ).flatten()
            
            predictions = []
            current_sequence = torch.FloatTensor(last_sequence).unsqueeze(0).to(self.device)
            
            for _ in range(steps):
                pred = self.model(current_sequence)
                predictions.append(pred.item())
                
                # Update sequence
                current_sequence = torch.cat([
                    current_sequence[:, 1:, :],
                    pred.unsqueeze(0).unsqueeze(0)
                ], dim=1)
        
        # Inverse transform
        predictions = self.scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        ).flatten()
        
        return pd.Series(predictions)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "model_type": "LSTM",
            "sequence_length": self.sequence_length,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate
        }


class LSTMModel(nn.Module):
    """LSTM neural network model."""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, dropout=dropout, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


class AnomalyDetector:
    """Anomaly detection using Isolation Forest."""
    
    def __init__(self, contamination: float = 0.1, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state
        )
        self.scaler = StandardScaler()
        
    def fit(self, data: pd.Series) -> 'AnomalyDetector':
        """Fit the anomaly detection model."""
        try:
            # Prepare data for anomaly detection
            X = data.values.reshape(-1, 1)
            X_scaled = self.scaler.fit_transform(X)
            
            self.model.fit(X_scaled)
            logger.info("Anomaly detection model fitted successfully")
            return self
        except Exception as e:
            logger.error(f"Error fitting anomaly detection model: {e}")
            raise
    
    def predict(self, data: pd.Series) -> pd.Series:
        """Predict anomalies in the data."""
        X = data.values.reshape(-1, 1)
        X_scaled = self.scaler.transform(X)
        
        predictions = self.model.predict(X_scaled)
        anomalies = predictions == -1
        
        return pd.Series(anomalies, index=data.index)
    
    def get_anomaly_score(self, data: pd.Series) -> pd.Series:
        """Get anomaly scores for the data."""
        X = data.values.reshape(-1, 1)
        X_scaled = self.scaler.transform(X)
        
        scores = self.model.decision_function(X_scaled)
        return pd.Series(scores, index=data.index)
