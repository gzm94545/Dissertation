"""
Configuration file for Southbound Capital Flow Analysis
UCL Dissertation Project
"""

import os
from datetime import datetime, date

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_PATH = os.path.join(PROJECT_ROOT, 'data', 'raw')
DATA_PROCESSED_PATH = os.path.join(PROJECT_ROOT, 'data', 'processed')
RESULTS_PATH = os.path.join(PROJECT_ROOT, 'data', 'results')

# Study period parameters
STOCK_CONNECT_LAUNCH_DATE = date(2014, 11, 17)  # Shanghai-Hong Kong Stock Connect
SHENZHEN_CONNECT_DATE = date(2016, 12, 5)       # Shenzhen-Hong Kong Stock Connect
STUDY_START_DATE = date(2012, 1, 1)             # Pre-period for comparison
STUDY_END_DATE = date(2023, 12, 31)             # Current analysis end

# Event study parameters
EVENT_WINDOW = (-10, 10)  # Days around event
ESTIMATION_WINDOW = 250   # Days for normal performance estimation

# Model parameters
GARCH_LAG_P = 1
GARCH_LAG_Q = 1
VAR_MAX_LAGS = 5
ARIMA_MAX_ORDER = (5, 1, 5)

# ML Model parameters
LSTM_UNITS = 50
GRU_UNITS = 50
EPOCHS = 100
BATCH_SIZE = 32
TRAIN_SPLIT = 0.8
VALIDATION_SPLIT = 0.1
SEQUENCE_LENGTH = 20  # Days of historical data for prediction

# Statistical significance levels
ALPHA_001 = 0.001
ALPHA_01 = 0.01
ALPHA_05 = 0.05

# Market indices and tickers
HSI_TICKER = '^HSI'          # Hang Seng Index
SHANGHAI_TICKER = '000001.SS' # Shanghai Composite
SHENZHEN_TICKER = '399001.SZ' # Shenzhen Component
CSI300_TICKER = '000300.SS'   # CSI 300

# Currency
USD_HKD_TICKER = 'USDHKD=X'
USD_CNY_TICKER = 'USDCNY=X'

# Southbound flow data (placeholder - adjust based on actual data source)
SOUTHBOUND_FLOW_COLUMNS = [
    'date',
    'shanghai_hk_flow',
    'shenzhen_hk_flow',
    'total_southbound_flow'
]