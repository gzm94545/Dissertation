# Southbound Capital Flow Analysis: Impact on Hong Kong Stock Market

## Dissertation Topic
**Analysis of the Impact of Southbound Capital Flow on Hong Kong Stock Market's Pricing Efficiency and Volatility: An Empirical Study Based on Daily Data**

This repository contains a comprehensive analysis framework implementing the strategic four-phase sequence for analyzing the impact of Southbound capital flows through the Stock Connect mechanism on Hong Kong stock market dynamics.

## Table of Contents
- [Project Overview](#project-overview)
- [Methodology](#methodology)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Analysis Phases](#analysis-phases)
- [Key Features](#key-features)
- [Results](#results)
- [Contributing](#contributing)

## Project Overview

The Stock Connect mechanism, launched in 2014 (Shanghai) and 2016 (Shenzhen), created unprecedented cross-border investment channels between Mainland China and Hong Kong markets. This research framework provides a comprehensive empirical analysis of how Southbound capital flows impact:

- **Market Pricing Efficiency**: Cross-market arbitrage opportunities and A-H share premium convergence
- **Volatility Dynamics**: GARCH modeling with external Southbound flow regressors
- **Cross-Market Spillovers**: VAR analysis of return and volatility transmission
- **Forecasting Performance**: Machine learning models incorporating capital flow features

## Methodology

### Strategic Four-Phase Implementation Sequence

#### Phase 1: Event Studies (Weeks 1-2)
- **Objective**: Establish baseline impact evidence around Stock Connect launch dates
- **Methods**: Market model estimation, abnormal return calculation, statistical significance testing
- **Outputs**: Cumulative abnormal returns (CAR), event study plots, significance tests

#### Phase 2: Market Efficiency Analysis (Weeks 2-3)
- **Objective**: Analyze efficiency improvements and cross-sectional variation
- **Methods**: Panel regression techniques, A-H share premium analysis
- **Outputs**: Efficiency metrics, premium convergence analysis *(Framework ready for implementation)*

#### Phase 3: GARCH Volatility Models (Weeks 3-4)
- **Objective**: Advanced econometric analysis of volatility dynamics
- **Methods**: GARCH(1,1), GJR-GARCH, EGARCH with Southbound flow regressors
- **Outputs**: Conditional volatility estimates, model comparisons, likelihood ratio tests

#### Phase 4: VAR Analysis & Integration (Weeks 4-5)
- **Objective**: Cross-market return and volatility transmission analysis
- **Methods**: Vector Autoregression, Granger causality, Impulse Response Functions
- **Outputs**: Spillover analysis, causality tests, variance decomposition

### Additional: Machine Learning Analysis
- **Objective**: Advanced volatility forecasting with Southbound flow features
- **Methods**: LSTM, GRU, CNN-LSTM, Deep LSTM architectures
- **Outputs**: Forecasting accuracy metrics, feature importance analysis

## Installation

### Prerequisites
- Python 3.8+
- Git

### Setup Instructions

1. **Clone the repository**
```bash
git clone <repository-url>
cd southbound-capital-flow-analysis
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Verify installation**
```bash
python config.py
```

### Dependencies
The project uses the following key packages:
- **Data Analysis**: pandas, numpy, scipy
- **Financial Econometrics**: arch, statsmodels, linearmodels
- **Machine Learning**: tensorflow, scikit-learn
- **Visualization**: matplotlib, seaborn, plotly
- **Data Collection**: yfinance

## Project Structure

```
southbound-capital-flow-analysis/
│
├── main_analysis.py              # Main orchestration script
├── config.py                     # Configuration and parameters
├── requirements.txt              # Python dependencies
├── README.md                     # This file
│
├── utils/                        # Utility modules
│   ├── __init__.py
│   ├── data_loader.py            # Data loading and preprocessing
│   ├── data_preprocessor.py      # Data preprocessing utilities
│   ├── statistical_tests.py     # Statistical testing functions
│   └── visualization.py         # Visualization utilities
│
├── models/                       # Analysis models
│   ├── __init__.py
│   ├── event_study.py            # Phase 1: Event study analysis
│   ├── market_efficiency.py     # Phase 2: Market efficiency analysis
│   ├── volatility_models.py     # Phase 3: GARCH volatility models
│   ├── var_analysis.py          # Phase 4: VAR analysis
│   └── ml_models.py              # Machine learning models
│
├── data/                         # Data directory (created automatically)
├── results/                      # Analysis results (created automatically)
└── figures/                      # Generated plots (created automatically)
```

## Usage

### Quick Start

Run the complete analysis framework:

```bash
python main_analysis.py
```

This will execute all four phases sequentially and generate comprehensive results.

### Individual Phase Analysis

```python
from main_analysis import SouthboundCapitalFlowAnalysis

# Initialize analysis
analysis = SouthboundCapitalFlowAnalysis()

# Load dataset
dataset = analysis.load_comprehensive_dataset()

# Run individual phases
phase1_results = analysis.phase1_event_studies()
phase3_results = analysis.phase3_volatility_models()
phase4_results = analysis.phase4_var_analysis()
ml_results = analysis.machine_learning_analysis()
```

### Custom Configuration

Modify parameters in `config.py`:

```python
# Event Study Parameters
ANALYSIS_CONFIG = {
    'event_window': (-30, 30),     # Days before/after event
    'estimation_window': 120,      # Market model estimation period
    'garch_p': 1,                  # GARCH lag order
    'garch_q': 1,                  # ARCH lag order
    'var_max_lags': 10,            # Maximum VAR lags
    'lookback_window': 30,         # ML sequence length
}
```

## Analysis Phases

### Phase 1: Event Studies
**Files**: `models/event_study.py`

**Key Components**:
- Market model estimation using OLS regression
- Abnormal return calculation during event windows
- Statistical significance testing (t-tests, sign tests, rank tests)
- Cumulative abnormal return (CAR) analysis

**Example Usage**:
```python
from models.event_study import EventStudyAnalysis

event_analyzer = EventStudyAnalysis(
    event_dates=STOCK_CONNECT_DATES,
    estimation_window=120,
    event_window=(-30, 30)
)

results = event_analyzer.run_event_study(hsi_data, market_data)
event_analyzer.plot_event_study_results()
```

### Phase 3: Volatility Models
**Files**: `models/volatility_models.py`

**Key Components**:
- GARCH(1,1), GJR-GARCH, EGARCH model estimation
- External regressors (Southbound flows) in variance equation
- Model comparison using AIC/BIC
- Volatility forecasting and backtesting

**Example Usage**:
```python
from models.volatility_models import VolatilityModels

vol_analyzer = VolatilityModels()
vol_data = vol_analyzer.prepare_volatility_data(returns, flows, controls)
results = vol_analyzer.run_comprehensive_volatility_analysis(vol_data)
```

### Phase 4: VAR Analysis
**Files**: `models/var_analysis.py`

**Key Components**:
- Vector Autoregression model estimation
- Granger causality testing
- Impulse Response Functions (IRF)
- Forecast Error Variance Decomposition (FEVD)

**Example Usage**:
```python
from models.var_analysis import VARAnalysis

var_analyzer = VARAnalysis(max_lags=10, ic='aic')
var_data = var_analyzer.prepare_var_data(hsi_returns, mainland_returns, flows)
results = var_analyzer.run_comprehensive_var_analysis(var_data)
```

### Machine Learning Analysis
**Files**: `models/ml_models.py`

**Key Components**:
- LSTM, GRU, CNN-LSTM architectures
- Feature engineering with Southbound flow variables
- Model comparison and performance evaluation
- Time series forecasting with sequence modeling

**Example Usage**:
```python
from models.ml_models import MLVolatilityModels

ml_analyzer = MLVolatilityModels(lookback_window=30, train_split=0.8)
ml_data = ml_analyzer.prepare_ml_data(returns, flows, controls)
results = ml_analyzer.run_comprehensive_ml_analysis(ml_data)
```

## Key Features

### 1. Comprehensive Data Pipeline
- Automated data loading from Yahoo Finance
- Synthetic Southbound flow generation (replaceable with real HKEX data)
- A-H share pair analysis for dual-listed companies
- Control variable integration (VIX, exchange rates, etc.)

### 2. Robust Statistical Framework
- Multiple model specifications for robustness
- Comprehensive diagnostic testing
- Model comparison using information criteria
- Out-of-sample validation and backtesting

### 3. Advanced Econometric Methods
- ARCH/GARCH family models with external regressors
- Vector Autoregression with structural analysis
- Cointegration and error correction modeling (framework ready)
- Panel data techniques for cross-sectional analysis

### 4. Modern Machine Learning Integration
- Deep learning architectures for volatility forecasting
- Feature engineering with financial time series
- Hyperparameter optimization and regularization
- Ensemble methods and model averaging

### 5. Professional Visualization
- High-quality academic plots and charts
- Interactive dashboard capabilities
- Comprehensive result summaries
- Publication-ready figure generation

## Results

The framework generates multiple output types:

### Plots and Visualizations
- `figures/phase1_event_study_results.png`: Event study analysis
- `figures/phase3_volatility_analysis.png`: GARCH model results  
- `figures/phase4_var_analysis.png`: VAR analysis and spillovers
- `figures/ml_volatility_forecasting.png`: ML model performance

### Analytical Reports
- `results/final_comprehensive_report.json`: Complete analysis summary
- Individual phase reports with statistical test results
- Model comparison tables and performance metrics
- Policy implications and research contributions

### Key Findings Framework
The analysis framework is designed to identify:

1. **Event Impact**: Significant market reactions to Stock Connect launches
2. **Volatility Transmission**: Southbound flows' impact on conditional volatility
3. **Cross-Market Spillovers**: Granger causal relationships between markets
4. **Forecasting Improvements**: ML models' ability to incorporate flow information
5. **Policy Effectiveness**: Evidence of improved market integration

## Contributing

This framework is designed for academic research and can be extended in several directions:

### Potential Enhancements
1. **Real Data Integration**: Replace synthetic flows with actual HKEX data
2. **Additional Models**: Implement ARDL bounds testing, regime-switching models
3. **Extended Analysis**: Add options pricing, liquidity analysis, microstructure effects
4. **International Comparison**: Extend to other Stock Connect mechanisms
5. **Risk Management**: Implement VaR models and stress testing

### Development Guidelines
- Follow existing code structure and documentation standards
- Include comprehensive testing for new model implementations
- Maintain backward compatibility with existing analysis phases
- Update configuration parameters for new features

For questions or contributions, please refer to the project documentation or contact the research team.

---

**Citation**: If you use this framework in your research, please cite the associated dissertation and acknowledge the comprehensive methodology developed herein.

**License**: This project is for academic research purposes. Please ensure compliance with data usage policies and financial regulations in your jurisdiction.