"""
Configuration file for Southbound Capital Flow Analysis
Hong Kong Stock Market Pricing Efficiency and Volatility Study
"""

import os
from datetime import datetime

# Project Settings
PROJECT_NAME = "Southbound_Capital_Flow_Analysis"
DATA_DIR = os.path.join(os.getcwd(), "data")
RESULTS_DIR = os.path.join(os.getcwd(), "results")
FIGURES_DIR = os.path.join(os.getcwd(), "figures")

# Create directories if they don't exist
for directory in [DATA_DIR, RESULTS_DIR, FIGURES_DIR]:
    os.makedirs(directory, exist_ok=True)

# Stock Connect Launch Dates (Key Event Dates)
STOCK_CONNECT_DATES = {
    'shanghai_connect': datetime(2014, 11, 17),  # Shanghai-Hong Kong Stock Connect
    'shenzhen_connect': datetime(2016, 12, 5),   # Shenzhen-Hong Kong Stock Connect
}

# Analysis Parameters
ANALYSIS_CONFIG = {
    # Event Study Parameters
    'event_window': (-30, 30),  # Days before and after event
    'estimation_window': 120,   # Trading days for market model estimation
    'significance_level': 0.05,
    
    # GARCH Model Parameters
    'garch_p': 1,  # GARCH lag order
    'garch_q': 1,  # ARCH lag order
    'distribution': 'normal',  # Error distribution
    
    # VAR Model Parameters
    'var_max_lags': 10,        # Maximum lags to test
    'var_criterion': 'aic',    # Information criterion for lag selection
    'var_trend': 'ct',         # Trend specification (constant and trend)
    
    # ARDL Model Parameters
    'ardl_max_lags': 8,        # Maximum lags for ARDL bounds test
    'cointegration_significance': 0.05,
    
    # Machine Learning Parameters
    'train_test_split': 0.8,   # 80% training, 20% testing
    'lstm_units': 50,          # LSTM hidden units
    'gru_units': 50,           # GRU hidden units
    'epochs': 100,             # Training epochs
    'batch_size': 32,          # Batch size for training
    'lookback_window': 30,     # Days to look back for ML models
    'dropout_rate': 0.2,       # Dropout rate for regularization
}

# Market Indices and Symbols
MARKET_DATA = {
    'hsi_symbol': '^HSI',                    # Hang Seng Index
    'hscei_symbol': '^HSCE',                 # Hang Seng China Enterprises Index
    'shanghai_symbol': '000001.SS',          # Shanghai Composite Index
    'shenzhen_symbol': '399001.SZ',          # Shenzhen Component Index
    'sp500_symbol': '^GSPC',                 # S&P 500 (control variable)
    'vix_symbol': '^VIX',                    # VIX (volatility measure)
}

# A-H Share Pairs for Dual-Listed Analysis
AH_SHARE_PAIRS = [
    {'A_share': '600036.SS', 'H_share': '0023.HK', 'name': 'China Merchants Bank'},
    {'A_share': '601398.SS', 'H_share': '0939.HK', 'name': 'Industrial and Commercial Bank of China'},
    {'A_share': '600000.SS', 'H_share': '1398.HK', 'name': 'Pudong Development Bank'},
    {'A_share': '601328.SS', 'H_share': '3328.HK', 'name': 'Bank of Communications'},
    {'A_share': '601857.SS', 'H_share': '6837.HK', 'name': 'PetroChina Company Limited'},
    # Add more pairs as needed
]

# Data Collection Parameters
DATA_CONFIG = {
    'start_date': '2010-01-01',    # Start date for data collection
    'end_date': datetime.now().strftime('%Y-%m-%d'),  # End date (today)
    'frequency': 'daily',          # Data frequency
    'currency': 'HKD',             # Base currency
}

# Statistical Test Parameters
STATISTICAL_CONFIG = {
    'adf_regression': 'c',         # ADF test regression type
    'kpss_regression': 'c',        # KPSS test regression type
    'johansen_trend': 'c',         # Johansen cointegration trend
    'granger_maxlag': 12,          # Maximum lags for Granger causality
}

# Output Settings
OUTPUT_CONFIG = {
    'figure_format': 'png',        # Figure file format
    'figure_dpi': 300,             # Figure resolution
    'table_format': 'csv',         # Table output format
    'decimal_places': 4,           # Decimal places for results
}

# Model Validation Parameters
VALIDATION_CONFIG = {
    'rolling_window': 252,         # Rolling window for out-of-sample validation
    'cv_folds': 5,                 # Cross-validation folds
    'performance_metrics': ['mse', 'mae', 'rmse', 'mape'],
}

print(f"Configuration loaded for {PROJECT_NAME}")
print(f"Data directory: {DATA_DIR}")
print(f"Results directory: {RESULTS_DIR}")
print(f"Figures directory: {FIGURES_DIR}")