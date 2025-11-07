# Time Series Analysis Project

A comprehensive time series analysis project featuring multiple forecasting methods, anomaly detection, and interactive visualization capabilities.

## Features

- **Multiple Forecasting Models**: Exponential Smoothing, ARIMA, Prophet, and LSTM
- **Anomaly Detection**: Isolation Forest-based anomaly detection
- **Data Sources**: Synthetic data generation, Yahoo Finance integration, CSV upload
- **Interactive Dashboard**: Streamlit-based web interface
- **Comprehensive Evaluation**: Multiple metrics and cross-validation
- **Visualization**: Static and interactive plots with Plotly
- **Configuration Management**: YAML-based configuration
- **Logging**: Comprehensive logging system
- **Testing**: Unit tests for all components

## Project Structure

```
├── src/                    # Source code modules
│   ├── data_utils.py      # Data generation and preprocessing
│   ├── models.py          # Forecasting models
│   ├── visualization.py   # Plotting utilities
│   └── evaluation.py      # Model evaluation metrics
├── config/                # Configuration files
│   └── config.yaml       # Main configuration
├── data/                 # Data storage
├── models/               # Saved models
├── plots/                # Generated plots
├── logs/                 # Log files
├── tests/                # Unit tests
├── notebooks/            # Jupyter notebooks
├── main.py              # Main execution script
├── streamlit_app.py     # Streamlit dashboard
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Time-Series-Analysis-Project.git
cd Time-Series-Analysis-Project
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Command Line Interface

Run the complete analysis pipeline:

```bash
python main.py
```

This will:
- Generate synthetic data (or load from Yahoo Finance)
- Train multiple forecasting models
- Evaluate model performance
- Detect anomalies
- Generate visualizations
- Save results to CSV files
- Create an analysis report

### Interactive Dashboard

Launch the Streamlit dashboard:

```bash
streamlit run streamlit_app.py
```

The dashboard provides:
- Data loading and visualization
- Interactive model training
- Real-time performance comparison
- Anomaly detection
- Export capabilities

### Configuration

Modify `config/config.yaml` to customize:
- Data source and parameters
- Model hyperparameters
- Evaluation settings
- Visualization options

## Models

### Exponential Smoothing
- Holt-Winters method
- Supports additive/multiplicative trends
- Configurable seasonality

### ARIMA
- Automatic parameter selection
- Seasonal ARIMA support
- Cross-validation

### Prophet
- Facebook's Prophet algorithm
- Handles seasonality and holidays
- Robust to missing data

### LSTM
- Deep learning approach
- Sequence-to-sequence prediction
- Configurable architecture

## Evaluation Metrics

- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error
- **SMAPE**: Symmetric Mean Absolute Percentage Error
- **R²**: Coefficient of Determination
- **Directional Accuracy**: Trend prediction accuracy

## Anomaly Detection

The project includes anomaly detection using:
- Isolation Forest algorithm
- Configurable contamination level
- Anomaly scoring
- Visualization of detected anomalies

## Data Sources

### Synthetic Data
- Configurable trend, seasonality, and noise
- Anomaly injection
- Reproducible with random seeds

### Yahoo Finance
- Real stock market data
- Multiple symbols supported
- Flexible date ranges
- Automatic resampling

### CSV Upload
- Custom data upload
- Flexible column mapping
- Data validation

## Visualization

The project provides comprehensive visualization capabilities:

- Time series plots
- Decomposition analysis
- Forecast comparisons
- Model performance metrics
- Anomaly detection results
- Interactive Plotly charts

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Tests cover:
- Data utilities
- Model implementations
- Evaluation metrics
- Integration workflows

## Configuration Options

### Data Configuration
```yaml
data:
  source: "synthetic"  # or "yfinance", "file"
  synthetic:
    length: 1000
    trend_strength: 0.1
    seasonal_period: 12
    seasonal_strength: 0.5
    noise_level: 0.1
    anomaly_probability: 0.05
```

### Model Configuration
```yaml
models:
  exponential_smoothing:
    trend: "add"
    seasonal: None
    seasonal_periods: 12
  arima:
    order: [1, 1, 1]
    seasonal_order: [1, 1, 1, 12]
  prophet:
    yearly_seasonality: true
    weekly_seasonality: false
    daily_seasonality: false
  lstm:
    sequence_length: 60
    hidden_size: 50
    num_layers: 2
    epochs: 100
```

## Output Files

The project generates several output files:

- `data/forecasts.csv`: Model predictions
- `data/model_metrics.csv`: Performance metrics
- `data/anomalies.csv`: Anomaly detection results
- `data/model_info.csv`: Model parameters
- `plots/`: Visualization files
- `analysis_report.md`: Comprehensive analysis report
- `logs/time_series_analysis.log`: Execution logs

## Dependencies

### Core Libraries
- numpy >= 1.24.0
- pandas >= 2.0.0
- scipy >= 1.10.0

### Time Series Analysis
- statsmodels >= 0.14.0
- pmdarima >= 2.0.0
- prophet >= 1.1.0
- tslearn >= 0.6.0
- darts >= 0.24.0
- sktime >= 0.20.0

### Machine Learning
- scikit-learn >= 1.3.0
- torch >= 2.0.0
- tensorflow >= 2.13.0

### Visualization
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- plotly >= 5.15.0

### Web Interface
- streamlit >= 1.25.0

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License.

## Acknowledgments

- Statsmodels for time series analysis
- Facebook Prophet for forecasting
- Streamlit for web interface
- Plotly for interactive visualizations

## Support

For questions or issues:
1. Check the documentation
2. Review the test cases
3. Open an issue on GitHub
4. Contact the maintainers

## Changelog

### Version 1.0.0
- Initial release
- Multiple forecasting models
- Anomaly detection
- Interactive dashboard
- Comprehensive testing
- Documentation
# Time-Series-Analysis-Project
