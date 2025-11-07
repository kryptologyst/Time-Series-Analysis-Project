"""
Streamlit dashboard for time series analysis.

This module provides a comprehensive web interface for exploring time series data,
training models, and visualizing results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yaml
import logging
from pathlib import Path
import sys

# Add src directory to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data_utils import (
    generate_synthetic_data, 
    load_yfinance_data, 
    load_csv_data,
    preprocess_data,
    detect_outliers_iqr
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
    create_interactive_plot
)
from evaluation import (
    calculate_metrics,
    compare_models,
    evaluate_model_performance
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Time Series Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load configuration
@st.cache_data
def load_config():
    """Load configuration from YAML file."""
    try:
        with open("config/config.yaml", "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        st.error("Configuration file not found. Using default settings.")
        return {}


def main():
    """Main Streamlit application."""
    
    # Load configuration
    config = load_config()
    
    # Title and description
    st.title("📈 Time Series Analysis Dashboard")
    st.markdown("""
    This dashboard provides comprehensive time series analysis capabilities including:
    - Data loading and preprocessing
    - Multiple forecasting models (Exponential Smoothing, ARIMA, Prophet, LSTM)
    - Anomaly detection
    - Model evaluation and comparison
    - Interactive visualizations
    """)
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Data source selection
    data_source = st.sidebar.selectbox(
        "Data Source",
        ["Synthetic", "Yahoo Finance", "CSV Upload"],
        help="Choose the data source for analysis"
    )
    
    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'models' not in st.session_state:
        st.session_state.models = {}
    if 'forecasts' not in st.session_state:
        st.session_state.forecasts = {}
    
    # Data loading section
    st.header("📊 Data Loading")
    
    if data_source == "Synthetic":
        st.subheader("Generate Synthetic Data")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            length = st.number_input("Data Length", min_value=100, max_value=5000, value=1000)
            trend_strength = st.slider("Trend Strength", 0.0, 1.0, 0.1, 0.01)
        
        with col2:
            seasonal_period = st.number_input("Seasonal Period", min_value=2, max_value=100, value=12)
            seasonal_strength = st.slider("Seasonal Strength", 0.0, 1.0, 0.5, 0.01)
        
        with col3:
            noise_level = st.slider("Noise Level", 0.0, 1.0, 0.1, 0.01)
            anomaly_prob = st.slider("Anomaly Probability", 0.0, 0.2, 0.05, 0.01)
        
        if st.button("Generate Data"):
            with st.spinner("Generating synthetic data..."):
                data = generate_synthetic_data(
                    length=length,
                    trend_strength=trend_strength,
                    seasonal_period=seasonal_period,
                    seasonal_strength=seasonal_strength,
                    noise_level=noise_level,
                    anomaly_probability=anomaly_prob
                )
                st.session_state.data = data
                st.success(f"Generated {len(data)} data points")
    
    elif data_source == "Yahoo Finance":
        st.subheader("Load Yahoo Finance Data")
        
        col1, col2 = st.columns(2)
        
        with col1:
            symbol = st.text_input("Stock Symbol", value="MSFT")
            start_date = st.date_input("Start Date", value=pd.to_datetime("2020-01-01"))
        
        with col2:
            end_date = st.date_input("End Date", value=pd.to_datetime("2023-01-01"))
            frequency = st.selectbox("Frequency", ["D", "W", "M", "Q", "Y"])
        
        if st.button("Load Data"):
            with st.spinner("Loading data from Yahoo Finance..."):
                try:
                    data = load_yfinance_data(
                        symbol=symbol,
                        start_date=start_date.strftime("%Y-%m-%d"),
                        end_date=end_date.strftime("%Y-%m-%d"),
                        resample_frequency=frequency
                    )
                    st.session_state.data = data
                    st.success(f"Loaded {len(data)} data points for {symbol}")
                except Exception as e:
                    st.error(f"Error loading data: {e}")
    
    elif data_source == "CSV Upload":
        st.subheader("Upload CSV File")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.write("Preview of uploaded data:")
                st.dataframe(df.head())
                
                col1, col2 = st.columns(2)
                
                with col1:
                    date_column = st.selectbox("Date Column", df.columns)
                
                with col2:
                    value_column = st.selectbox("Value Column", df.columns)
                
                if st.button("Process Data"):
                    with st.spinner("Processing uploaded data..."):
                        data = load_csv_data(
                            file_path=uploaded_file.name,
                            date_column=date_column,
                            value_column=value_column
                        )
                        st.session_state.data = data
                        st.success(f"Processed {len(data)} data points")
                        
            except Exception as e:
                st.error(f"Error processing CSV: {e}")
    
    # Data visualization section
    if st.session_state.data is not None:
        st.header("📈 Data Visualization")
        
        data = st.session_state.data
        
        # Basic statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Data Points", len(data))
        
        with col2:
            st.metric("Mean", f"{data.mean():.2f}")
        
        with col3:
            st.metric("Std Dev", f"{data.std():.2f}")
        
        with col4:
            st.metric("Range", f"{data.max() - data.min():.2f}")
        
        # Interactive plot
        fig = create_interactive_plot(data, title="Time Series Data")
        st.plotly_chart(fig, use_container_width=True)
        
        # Decomposition
        if st.checkbox("Show Decomposition"):
            try:
                from statsmodels.tsa.seasonal import seasonal_decompose
                
                decomposition = seasonal_decompose(data, model='additive', period=12)
                
                fig = make_subplots(
                    rows=4, cols=1,
                    subplot_titles=('Original', 'Trend', 'Seasonal', 'Residual'),
                    vertical_spacing=0.05
                )
                
                fig.add_trace(go.Scatter(x=data.index, y=data.values, name='Original'), row=1, col=1)
                fig.add_trace(go.Scatter(x=decomposition.trend.index, y=decomposition.trend.values, name='Trend'), row=2, col=1)
                fig.add_trace(go.Scatter(x=decomposition.seasonal.index, y=decomposition.seasonal.values, name='Seasonal'), row=3, col=1)
                fig.add_trace(go.Scatter(x=decomposition.resid.index, y=decomposition.resid.values, name='Residual'), row=4, col=1)
                
                fig.update_layout(height=800, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error in decomposition: {e}")
        
        # Model training section
        st.header("🤖 Model Training")
        
        # Model selection
        selected_models = st.multiselect(
            "Select Models to Train",
            ["Exponential Smoothing", "ARIMA", "Prophet", "LSTM"],
            default=["Exponential Smoothing"]
        )
        
        # Training parameters
        col1, col2 = st.columns(2)
        
        with col1:
            test_size = st.slider("Test Size", 0.1, 0.5, 0.2, 0.05)
            forecast_steps = st.number_input("Forecast Steps", min_value=1, max_value=100, value=12)
        
        with col2:
            cv_folds = st.number_input("CV Folds", min_value=2, max_value=10, value=5)
            enable_cv = st.checkbox("Enable Cross-Validation", value=False)
        
        if st.button("Train Models"):
            if not selected_models:
                st.warning("Please select at least one model to train.")
            else:
                with st.spinner("Training models..."):
                    # Split data
                    split_idx = int(len(data) * (1 - test_size))
                    train_data = data[:split_idx]
                    test_data = data[split_idx:]
                    
                    # Train selected models
                    for model_name in selected_models:
                        try:
                            if model_name == "Exponential Smoothing":
                                model = ExponentialSmoothingForecaster(trend="add", seasonal=None)
                            elif model_name == "ARIMA":
                                model = ARIMAForecaster(auto_select=True)
                            elif model_name == "Prophet":
                                model = ProphetForecaster(yearly_seasonality=True)
                            elif model_name == "LSTM":
                                model = LSTMForecaster(sequence_length=60, epochs=50)
                            
                            # Fit model
                            model.fit(train_data)
                            
                            # Make predictions
                            forecast = model.predict(forecast_steps)
                            
                            # Store results
                            st.session_state.models[model_name] = model
                            st.session_state.forecasts[model_name] = forecast
                            
                            st.success(f"{model_name} trained successfully")
                            
                        except Exception as e:
                            st.error(f"Error training {model_name}: {e}")
        
        # Model evaluation section
        if st.session_state.models:
            st.header("📊 Model Evaluation")
            
            # Performance comparison
            if st.checkbox("Show Model Comparison"):
                try:
                    # Calculate metrics for all models
                    comparison_results = {}
                    
                    for model_name, model in st.session_state.models.items():
                        forecast = st.session_state.forecasts[model_name]
                        
                        # Evaluate on test data
                        test_forecast = forecast[:len(test_data)]
                        metrics = calculate_metrics(test_data, test_forecast)
                        comparison_results[model_name] = metrics
                    
                    # Create comparison DataFrame
                    comparison_df = pd.DataFrame(comparison_results).T
                    
                    st.subheader("Performance Metrics")
                    st.dataframe(comparison_df.round(4))
                    
                    # Plot comparison
                    fig = go.Figure()
                    
                    for model_name, forecast in st.session_state.forecasts.items():
                        fig.add_trace(go.Scatter(
                            x=forecast.index,
                            y=forecast.values,
                            mode='lines',
                            name=f'{model_name} Forecast',
                            line=dict(dash='dash')
                        ))
                    
                    fig.add_trace(go.Scatter(
                        x=data.index,
                        y=data.values,
                        mode='lines',
                        name='Historical Data',
                        line=dict(color='black')
                    ))
                    
                    fig.update_layout(
                        title="Model Comparison",
                        xaxis_title="Date",
                        yaxis_title="Value",
                        hovermode='x unified'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error in model comparison: {e}")
        
        # Anomaly detection section
        st.header("🔍 Anomaly Detection")
        
        if st.checkbox("Enable Anomaly Detection"):
            contamination = st.slider("Contamination", 0.01, 0.3, 0.1, 0.01)
            
            if st.button("Detect Anomalies"):
                with st.spinner("Detecting anomalies..."):
                    try:
                        detector = AnomalyDetector(contamination=contamination)
                        detector.fit(data)
                        anomalies = detector.predict(data)
                        
                        # Plot anomalies
                        fig = go.Figure()
                        
                        # Normal data
                        normal_data = data[~anomalies]
                        fig.add_trace(go.Scatter(
                            x=normal_data.index,
                            y=normal_data.values,
                            mode='lines',
                            name='Normal',
                            line=dict(color='blue')
                        ))
                        
                        # Anomalies
                        if anomalies.any():
                            anomaly_data = data[anomalies]
                            fig.add_trace(go.Scatter(
                                x=anomaly_data.index,
                                y=anomaly_data.values,
                                mode='markers',
                                name='Anomalies',
                                marker=dict(color='red', size=8, symbol='x')
                            ))
                        
                        fig.update_layout(
                            title="Anomaly Detection Results",
                            xaxis_title="Date",
                            yaxis_title="Value"
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Anomaly statistics
                        st.subheader("Anomaly Statistics")
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Total Anomalies", anomalies.sum())
                        
                        with col2:
                            st.metric("Anomaly Rate", f"{anomalies.mean()*100:.2f}%")
                        
                        with col3:
                            st.metric("Normal Points", (~anomalies).sum())
                        
                    except Exception as e:
                        st.error(f"Error in anomaly detection: {e}")
        
        # Export section
        st.header("💾 Export Results")
        
        if st.session_state.forecasts:
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("Export Forecasts"):
                    # Create forecast DataFrame
                    forecast_df = pd.DataFrame(st.session_state.forecasts)
                    csv = forecast_df.to_csv()
                    
                    st.download_button(
                        label="Download Forecasts CSV",
                        data=csv,
                        file_name="forecasts.csv",
                        mime="text/csv"
                    )
            
            with col2:
                if st.button("Export Model Info"):
                    # Create model info DataFrame
                    model_info = []
                    for model_name, model in st.session_state.models.items():
                        info = model.get_model_info()
                        info['model_name'] = model_name
                        model_info.append(info)
                    
                    model_df = pd.DataFrame(model_info)
                    csv = model_df.to_csv()
                    
                    st.download_button(
                        label="Download Model Info CSV",
                        data=csv,
                        file_name="model_info.csv",
                        mime="text/csv"
                    )


if __name__ == "__main__":
    main()
