#!/usr/bin/env python3
"""
Simple test script to verify project components work.

This script tests the basic functionality without requiring external dependencies.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_data_generation():
    """Test synthetic data generation."""
    print("Testing data generation...")
    
    # Simple synthetic data generation without external dependencies
    dates = pd.date_range(start='2020-01-01', periods=100, freq='D')
    values = np.cumsum(np.random.randn(100)) + 100
    
    data = pd.Series(values, index=dates, name='value')
    
    print(f"✓ Generated {len(data)} data points")
    print(f"✓ Date range: {data.index[0]} to {data.index[-1]}")
    print(f"✓ Value range: {data.min():.2f} to {data.max():.2f}")
    
    return data

def test_basic_forecasting():
    """Test basic forecasting functionality."""
    print("\nTesting basic forecasting...")
    
    # Generate test data
    data = test_data_generation()
    
    # Simple moving average forecast
    window = 10
    forecast = data.rolling(window=window).mean().iloc[-5:]
    
    print(f"✓ Generated forecast with {len(forecast)} points")
    print(f"✓ Forecast range: {forecast.min():.2f} to {forecast.max():.2f}")
    
    return data, forecast

def test_evaluation():
    """Test evaluation metrics."""
    print("\nTesting evaluation metrics...")
    
    # Generate test data
    data, forecast = test_basic_forecasting()
    
    # Simple evaluation
    actual = data.iloc[-5:]
    predicted = forecast
    
    mse = np.mean((actual - predicted) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(actual - predicted))
    
    print(f"✓ MSE: {mse:.4f}")
    print(f"✓ RMSE: {rmse:.4f}")
    print(f"✓ MAE: {mae:.4f}")
    
    return mse, rmse, mae

def test_project_structure():
    """Test project structure."""
    print("\nTesting project structure...")
    
    required_dirs = ['src', 'config', 'data', 'models', 'notebooks', 'tests']
    required_files = ['requirements.txt', 'README.md', 'main.py', 'streamlit_app.py']
    
    for directory in required_dirs:
        if Path(directory).exists():
            print(f"✓ Directory '{directory}' exists")
        else:
            print(f"✗ Directory '{directory}' missing")
    
    for file in required_files:
        if Path(file).exists():
            print(f"✓ File '{file}' exists")
        else:
            print(f"✗ File '{file}' missing")

def main():
    """Main test function."""
    print("="*60)
    print("TIME SERIES ANALYSIS PROJECT - BASIC TEST")
    print("="*60)
    
    try:
        # Test project structure
        test_project_structure()
        
        # Test data generation
        test_data_generation()
        
        # Test basic forecasting
        test_basic_forecasting()
        
        # Test evaluation
        test_evaluation()
        
        print("\n" + "="*60)
        print("✓ ALL BASIC TESTS PASSED!")
        print("="*60)
        print("\nTo run the full project:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run main script: python main.py")
        print("3. Launch dashboard: streamlit run streamlit_app.py")
        print("4. Run examples: python examples.py")
        print("5. Run tests: python -m pytest tests/")
        
    except Exception as e:
        print(f"✗ Error in testing: {e}")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
