"""
Configuration File
Settings and parameters for Southbound Capital Flow analysis
"""

# Data Configuration
DATA_CONFIG = {
    'start_date': '2014-01-01',
    'end_date': '2024-12-31',
    'data_frequency': 'daily',
    'timezone': 'Asia/Hong_Kong'
}

# Event Study Configuration
EVENT_STUDY_CONFIG = {
    'events': {
        'shanghai_connect': {
            'date': '2014-11-17',
            'description': 'Shanghai-Hong Kong Stock Connect Launch',
            'event_window': (-10, 10),
            'estimation_window': (-120, -11)
        },
        'shenzhen_connect': {
            'date': '2016-12-05',
            'description': 'Shenzhen-Hong Kong Stock Connect Launch',
            'event_window': (-10, 10),
            'estimation_window': (-120, -11)
        },
        'etf_connect': {
            'date': '2022-04-11',
            'description': 'ETF Connect Launch',
            'event_window': (-10, 10),
            'estimation_window': (-120, -11)
        }
    },
    'market_model': 'market_model',  # or 'constant_mean', 'factor_model'
    'abnormal_return_method': 'market_adjusted'
}

# Market Efficiency Configuration
MARKET_EFFICIENCY_CONFIG = {
    'efficiency_measures': [
        'Bid_Ask_Spread',
        'Price_Impact', 
        'Return_Autocorr',
        'AH_Premium'
    ],
    'independent_variables': [
        'Southbound_Flow',
        'Southbound_Flow_Lag1',
        'Volume',
        'Market_Cap'
    ],
    'fixed_effects': {
        'entity_effects': True,
        'time_effects': True
    },
    'ardl_max_lag': 4
}

# GARCH Configuration
GARCH_CONFIG = {
    'models_to_test': [
        {'name': 'GARCH(1,1)', 'p': 1, 'q': 1},
        {'name': 'GARCH(2,1)', 'p': 2, 'q': 1},
        {'name': 'GARCH(1,2)', 'p': 1, 'q': 2},
        {'name': 'GJR-GARCH(1,1)', 'p': 1, 'q': 1, 'o': 1}
    ],
    'mean_model': 'Constant',  # or 'AR', 'ARX'
    'volatility_model': 'GARCH',  # or 'EGARCH', 'GARCH'
    'distribution': 'normal',  # or 'studentst', 'skewstudent'
    'exogenous_variables': ['Southbound_Flow'],
    'structural_break_dates': [
        '2014-11-17',
        '2016-12-05', 
        '2022-04-11'
    ]
}

# VAR Configuration
VAR_CONFIG = {
    'variables': [
        'HSI_Return',
        'Mainland_Return', 
        'Southbound_Flow',
        'HSI_Volatility'
    ],
    'max_lag': 10,
    'lag_selection_criteria': 'BIC',  # or 'AIC', 'HQIC'
    'impulse_response_periods': 20,
    'forecast_steps': 10
}

# Machine Learning Configuration
ML_CONFIG = {
    'sequence_length': 20,
    'test_size': 0.2,
    'validation_size': 0.2,
    'feature_columns': [
        'Returns',
        'Southbound_Flow',
        'Volume',
        'VIX',
        'Returns_MA5',
        'Returns_MA20',
        'Volatility_MA5'
    ],
    'target_column': 'Volatility',
    'models': {
        'lstm': {
            'units': [50, 25],
            'dropout': 0.2,
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 32
        },
        'gru': {
            'units': [40, 20],
            'dropout': 0.3,
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 32
        },
        'hybrid': {
            'units': [50, 25],
            'dropout': 0.2,
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 32
        }
    }
}

# Data Sources Configuration
DATA_SOURCES = {
    'primary_sources': {
        'hsi_data': 'Bloomberg Terminal or Wind Database',
        'southbound_flows': 'HKEX Stock Connect Statistics',
        'mainland_indices': 'Wind Database or Bloomberg',
        'ah_shares': 'Wind Database or Bloomberg'
    },
    'alternative_sources': {
        'yfinance': 'Free alternative for HSI data',
        'fred': 'Federal Reserve Economic Data',
        'world_bank': 'World Bank Open Data'
    }
}

# Output Configuration
OUTPUT_CONFIG = {
    'results_directory': 'results',
    'plots_directory': 'plots',
    'reports_directory': 'reports',
    'save_plots': True,
    'save_reports': True,
    'plot_format': 'png',  # or 'pdf', 'svg'
    'dpi': 300
}

# Analysis Phases Configuration
PHASES_CONFIG = {
    'run_phase1': True,
    'run_phase2': True,
    'run_phase3': True,
    'run_phase4': True,
    'run_ml_analysis': True,
    'generate_comprehensive_report': True
}

# Statistical Testing Configuration
STATISTICAL_CONFIG = {
    'significance_level': 0.05,
    'confidence_level': 0.95,
    'bootstrap_samples': 1000,
    'robustness_checks': True
}

# Visualization Configuration
VISUALIZATION_CONFIG = {
    'style': 'seaborn-v0_8',
    'figure_size': (12, 8),
    'color_palette': 'viridis',
    'grid_alpha': 0.3,
    'line_width': 2,
    'marker_size': 6
}

# Logging Configuration
LOGGING_CONFIG = {
    'level': 'INFO',  # or 'DEBUG', 'WARNING', 'ERROR'
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_file': 'analysis.log'
}

# Performance Configuration
PERFORMANCE_CONFIG = {
    'parallel_processing': False,
    'n_jobs': -1,
    'memory_efficient': True,
    'chunk_size': 1000
}

# Validation Configuration
VALIDATION_CONFIG = {
    'check_stationarity': True,
    'check_normality': True,
    'check_heteroskedasticity': True,
    'check_autocorrelation': True,
    'outlier_detection': True,
    'data_quality_threshold': 0.95
}

# Model Selection Configuration
MODEL_SELECTION_CONFIG = {
    'information_criteria': ['AIC', 'BIC', 'HQIC'],
    'cross_validation_folds': 5,
    'time_series_cv': True,
    'walk_forward_validation': True
}

# Reporting Configuration
REPORTING_CONFIG = {
    'include_descriptive_statistics': True,
    'include_diagnostic_tests': True,
    'include_model_comparisons': True,
    'include_economic_interpretation': True,
    'include_policy_implications': True,
    'report_format': 'txt'  # or 'html', 'pdf'
}

# All configurations combined
ANALYSIS_CONFIG = {
    'data': DATA_CONFIG,
    'event_study': EVENT_STUDY_CONFIG,
    'market_efficiency': MARKET_EFFICIENCY_CONFIG,
    'garch': GARCH_CONFIG,
    'var': VAR_CONFIG,
    'ml': ML_CONFIG,
    'data_sources': DATA_SOURCES,
    'output': OUTPUT_CONFIG,
    'phases': PHASES_CONFIG,
    'statistical': STATISTICAL_CONFIG,
    'visualization': VISUALIZATION_CONFIG,
    'logging': LOGGING_CONFIG,
    'performance': PERFORMANCE_CONFIG,
    'validation': VALIDATION_CONFIG,
    'model_selection': MODEL_SELECTION_CONFIG,
    'reporting': REPORTING_CONFIG
}