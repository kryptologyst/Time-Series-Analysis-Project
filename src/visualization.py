"""
Visualization utilities for time series analysis.

This module provides comprehensive plotting functions for time series data,
forecasts, and analysis results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def plot_time_series(
    data: pd.Series,
    title: str = "Time Series Data",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot time series data with basic styling.
    
    Args:
        data: Time series data
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(data.index, data.values, linewidth=2, alpha=0.8)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def plot_forecast_comparison(
    historical_data: pd.Series,
    forecasts: Dict[str, pd.Series],
    title: str = "Forecast Comparison",
    figsize: Tuple[int, int] = (15, 8),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot historical data and multiple forecasts for comparison.
    
    Args:
        historical_data: Historical time series data
        forecasts: Dictionary of model names and their forecasts
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot historical data
    ax.plot(historical_data.index, historical_data.values, 
            label='Historical Data', linewidth=2, color='black', alpha=0.8)
    
    # Plot forecasts
    colors = plt.cm.Set1(np.linspace(0, 1, len(forecasts)))
    for i, (model_name, forecast) in enumerate(forecasts.items()):
        ax.plot(forecast.index, forecast.values, 
                label=f'{model_name} Forecast', linewidth=2, 
                linestyle='--', color=colors[i], alpha=0.8)
    
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Forecast comparison plot saved to {save_path}")
    
    return fig


def plot_decomposition(
    data: pd.Series,
    model: str = 'additive',
    period: int = 12,
    title: str = "Time Series Decomposition",
    figsize: Tuple[int, int] = (15, 10),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot time series decomposition (trend, seasonal, residual).
    
    Args:
        data: Time series data
        model: Decomposition model ('additive' or 'multiplicative')
        period: Seasonal period
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        
    Returns:
        matplotlib Figure object
    """
    from statsmodels.tsa.seasonal import seasonal_decompose
    
    # Perform decomposition
    decomposition = seasonal_decompose(data, model=model, period=period)
    
    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)
    
    # Original data
    axes[0].plot(data.index, data.values, linewidth=2)
    axes[0].set_title('Original', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Trend
    axes[1].plot(decomposition.trend.index, decomposition.trend.values, linewidth=2)
    axes[1].set_title('Trend', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # Seasonal
    axes[2].plot(decomposition.seasonal.index, decomposition.seasonal.values, linewidth=2)
    axes[2].set_title('Seasonal', fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    # Residual
    axes[3].plot(decomposition.resid.index, decomposition.resid.values, linewidth=2)
    axes[3].set_title('Residual', fontweight='bold')
    axes[3].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Decomposition plot saved to {save_path}")
    
    return fig


def plot_anomalies(
    data: pd.Series,
    anomalies: pd.Series,
    title: str = "Anomaly Detection",
    figsize: Tuple[int, int] = (15, 8),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot time series data with highlighted anomalies.
    
    Args:
        data: Time series data
        anomalies: Boolean series indicating anomalies
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot normal data
    normal_data = data[~anomalies]
    ax.plot(normal_data.index, normal_data.values, 
            color='blue', linewidth=2, alpha=0.7, label='Normal')
    
    # Plot anomalies
    if anomalies.any():
        anomaly_data = data[anomalies]
        ax.scatter(anomaly_data.index, anomaly_data.values, 
                  color='red', s=50, alpha=0.8, label='Anomalies', zorder=5)
    
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Anomaly plot saved to {save_path}")
    
    return fig


def plot_model_performance(
    metrics: Dict[str, Dict[str, float]],
    title: str = "Model Performance Comparison",
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot model performance metrics comparison.
    
    Args:
        metrics: Dictionary of model names and their metrics
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        
    Returns:
        matplotlib Figure object
    """
    # Prepare data for plotting
    models = list(metrics.keys())
    metric_names = list(metrics[models[0]].keys())
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()
    
    for i, metric_name in enumerate(metric_names[:4]):  # Plot first 4 metrics
        values = [metrics[model][metric_name] for model in models]
        
        bars = axes[i].bar(models, values, alpha=0.7)
        axes[i].set_title(f'{metric_name}', fontweight='bold')
        axes[i].set_ylabel('Value')
        axes[i].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Performance comparison plot saved to {save_path}")
    
    return fig


def create_interactive_plot(
    data: pd.Series,
    forecasts: Optional[Dict[str, pd.Series]] = None,
    anomalies: Optional[pd.Series] = None,
    title: str = "Interactive Time Series Plot"
) -> go.Figure:
    """
    Create an interactive Plotly plot for time series data.
    
    Args:
        data: Time series data
        forecasts: Dictionary of model names and their forecasts
        anomalies: Boolean series indicating anomalies
        title: Plot title
        
    Returns:
        Plotly Figure object
    """
    fig = go.Figure()
    
    # Add historical data
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data.values,
        mode='lines',
        name='Historical Data',
        line=dict(color='black', width=2)
    ))
    
    # Add forecasts if provided
    if forecasts:
        colors = px.colors.qualitative.Set1
        for i, (model_name, forecast) in enumerate(forecasts.items()):
            fig.add_trace(go.Scatter(
                x=forecast.index,
                y=forecast.values,
                mode='lines',
                name=f'{model_name} Forecast',
                line=dict(color=colors[i % len(colors)], width=2, dash='dash')
            ))
    
    # Add anomalies if provided
    if anomalies is not None and anomalies.any():
        anomaly_data = data[anomalies]
        fig.add_trace(go.Scatter(
            x=anomaly_data.index,
            y=anomaly_data.values,
            mode='markers',
            name='Anomalies',
            marker=dict(color='red', size=8, symbol='x')
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='Value',
        hovermode='x unified',
        template='plotly_white'
    )
    
    return fig


def plot_correlation_heatmap(
    data: pd.DataFrame,
    title: str = "Correlation Heatmap",
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot correlation heatmap for time series features.
    
    Args:
        data: DataFrame with time series features
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Calculate correlation matrix
    corr_matrix = data.corr()
    
    # Create heatmap
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, ax=ax, cbar_kws={'shrink': 0.8})
    
    ax.set_title(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Correlation heatmap saved to {save_path}")
    
    return fig


def plot_residuals(
    actual: pd.Series,
    predicted: pd.Series,
    title: str = "Residuals Analysis",
    figsize: Tuple[int, int] = (15, 5),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot residual analysis for model evaluation.
    
    Args:
        actual: Actual values
        predicted: Predicted values
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        
    Returns:
        matplotlib Figure object
    """
    residuals = actual - predicted
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Residuals over time
    axes[0].plot(residuals.index, residuals.values, alpha=0.7)
    axes[0].axhline(y=0, color='red', linestyle='--')
    axes[0].set_title('Residuals Over Time')
    axes[0].set_xlabel('Date')
    axes[0].set_ylabel('Residuals')
    axes[0].grid(True, alpha=0.3)
    
    # Residuals histogram
    axes[1].hist(residuals.values, bins=30, alpha=0.7, edgecolor='black')
    axes[1].set_title('Residuals Distribution')
    axes[1].set_xlabel('Residuals')
    axes[1].set_ylabel('Frequency')
    axes[1].grid(True, alpha=0.3)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(residuals.values, dist="norm", plot=axes[2])
    axes[2].set_title('Q-Q Plot')
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Residuals plot saved to {save_path}")
    
    return fig
