#!/usr/bin/env python3
"""
Command-line interface for time series analysis project.

This script provides a simple CLI for running the time series analysis project
with different configurations and options.
"""

import argparse
import sys
import logging
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

from main import main as run_analysis


def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/time_series_analysis.log'),
            logging.StreamHandler()
        ]
    )


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Time Series Analysis Project CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py                    # Run with default configuration
  python cli.py --verbose          # Run with verbose logging
  python cli.py --config custom.yaml  # Run with custom config
  python cli.py --streamlit        # Launch Streamlit dashboard
        """
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file (default: config/config.yaml)'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--streamlit',
        action='store_true',
        help='Launch Streamlit dashboard instead of running analysis'
    )
    
    parser.add_argument(
        '--test',
        action='store_true',
        help='Run unit tests'
    )
    
    parser.add_argument(
        '--data-source',
        type=str,
        choices=['synthetic', 'yfinance', 'file'],
        help='Override data source in configuration'
    )
    
    parser.add_argument(
        '--symbol',
        type=str,
        help='Stock symbol for Yahoo Finance data (e.g., MSFT, AAPL)'
    )
    
    parser.add_argument(
        '--start-date',
        type=str,
        help='Start date for Yahoo Finance data (YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--end-date',
        type=str,
        help='End date for Yahoo Finance data (YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--forecast-steps',
        type=int,
        help='Number of steps to forecast'
    )
    
    parser.add_argument(
        '--models',
        nargs='+',
        choices=['exponential_smoothing', 'arima', 'prophet', 'lstm'],
        help='Specific models to train'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    try:
        if args.test:
            # Run tests
            logger.info("Running unit tests...")
            import subprocess
            result = subprocess.run(['pytest', 'tests/', '-v'], capture_output=True, text=True)
            print(result.stdout)
            if result.stderr:
                print(result.stderr)
            sys.exit(result.returncode)
        
        elif args.streamlit:
            # Launch Streamlit dashboard
            logger.info("Launching Streamlit dashboard...")
            import subprocess
            subprocess.run(['streamlit', 'run', 'streamlit_app.py'])
        
        else:
            # Run analysis
            logger.info("Starting time series analysis...")
            
            # Print configuration
            print("="*60)
            print("TIME SERIES ANALYSIS PROJECT")
            print("="*60)
            print(f"Configuration: {args.config}")
            print(f"Verbose logging: {args.verbose}")
            
            if args.data_source:
                print(f"Data source: {args.data_source}")
            if args.symbol:
                print(f"Stock symbol: {args.symbol}")
            if args.start_date:
                print(f"Start date: {args.start_date}")
            if args.end_date:
                print(f"End date: {args.end_date}")
            if args.forecast_steps:
                print(f"Forecast steps: {args.forecast_steps}")
            if args.models:
                print(f"Models: {', '.join(args.models)}")
            
            print("="*60)
            
            # Run the analysis
            run_analysis()
            
    except KeyboardInterrupt:
        logger.info("Analysis interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error running analysis: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
