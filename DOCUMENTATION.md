# Dissertation Analysis Framework Documentation

## Overview

This framework provides a comprehensive analysis of the impact of Southbound Capital Flow on Hong Kong Stock Market's pricing efficiency and volatility. The analysis is structured in four main phases plus machine learning components, following the strategic implementation sequence outlined in your dissertation.

## Project Structure

```
dissertation/
├── README.md                           # Project overview
├── requirements.txt                    # Python dependencies
├── main_analysis.py                   # Main execution script
├── data_collection.py                 # Data collection and preprocessing
├── methodology/
│   └── methodology_framework.md       # Detailed methodology
├── src/
│   ├── phase1_event_studies.py       # Event studies analysis
│   ├── phase2_market_efficiency.py   # Market efficiency analysis
│   ├── phase3_garch_models.py        # GARCH volatility models
│   ├── phase4_var_analysis.py        # VAR analysis
│   └── ml_volatility_forecasting.py  # Machine learning models
└── data/                             # Data storage (created during execution)
```

## Installation and Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify Installation

```python
import pandas as pd
import numpy as np
import statsmodels.api as sm
from arch import arch_model
import tensorflow as tf
print("All dependencies installed successfully!")
```

## Methodology Framework

### Phase 1: Event Studies (Week 1-2)

**Objective**: Analyze immediate market reactions to Stock Connect policy changes

**Key Features**:
- Event window: [-10, +10] trading days
- Estimation window: [-120, -11] trading days
- Market model: R_it = α_i + β_i * R_mt + ε_it
- Cross-sectional analysis with stock characteristics

**Implementation**:
```python
from src.phase1_event_studies import EventStudy

# Initialize event study
event_study = EventStudy(data, event_dates)

# Run analysis
event_study.run_event_study()

# Cross-sectional analysis
event_study.cross_sectional_analysis(stock_characteristics)
```

### Phase 2: Market Efficiency Analysis (Week 2-3)

**Objective**: Analyze the impact on pricing efficiency measures

**Key Features**:
- Panel regression with fixed effects
- ARDL model for cointegration testing
- Efficiency measures: bid-ask spreads, price impact, A-H premiums
- Structural break testing

**Implementation**:
```python
from src.phase2_market_efficiency import MarketEfficiencyAnalysis

# Initialize efficiency analysis
efficiency_analysis = MarketEfficiencyAnalysis(data, southbound_flows)

# Calculate efficiency measures
efficiency_analysis.calculate_efficiency_measures()

# Panel regression analysis
efficiency_analysis.panel_regression_analysis()

# ARDL cointegration analysis
efficiency_analysis.ardl_cointegration_analysis(ah_premium_data)
```

### Phase 3: GARCH Volatility Models (Week 3-4)

**Objective**: Analyze volatility dynamics and structural breaks

**Key Features**:
- GARCH(1,1) and GJR-GARCH models
- Exogenous variables for Southbound flows
- Structural break testing
- Volatility forecasting

**Implementation**:
```python
from src.phase3_garch_models import GARCHVolatilityAnalysis

# Initialize GARCH analysis
garch_analysis = GARCHVolatilityAnalysis(returns_data, southbound_flows)

# Run complete analysis
garch_results = garch_analysis.run_complete_analysis()
```

### Phase 4: VAR Analysis (Week 4-5)

**Objective**: Analyze cross-market transmission effects

**Key Features**:
- Vector Autoregression models
- Impulse response functions
- Granger causality testing
- Variance decomposition

**Implementation**:
```python
from src.phase4_var_analysis import VARAnalysis

# Initialize VAR analysis
var_analysis = VARAnalysis(hsi_returns, mainland_returns, southbound_flows, hsi_volatility)

# Run complete analysis
var_results = var_analysis.run_complete_analysis()
```

### Machine Learning Components

**Objective**: Advanced volatility forecasting using neural networks

**Key Features**:
- LSTM and GRU models
- Hybrid GARCH-LSTM approach
- Feature engineering with technical indicators
- Model performance comparison

**Implementation**:
```python
from src.ml_volatility_forecasting import MLVolatilityForecasting

# Initialize ML forecasting
ml_forecasting = MLVolatilityForecasting(volatility_data, southbound_flows, returns_data)

# Run complete analysis
ml_results = ml_forecasting.run_complete_analysis()
```

## Data Collection

### Real Data Sources

The framework includes a comprehensive data collection module:

```python
from data_collection import DataCollector

# Initialize data collector
collector = DataCollector(start_date='2014-01-01', end_date='2024-01-01')

# Collect all data
data = collector.run_complete_collection()
```

**Available Data Sources**:
- HSI (Hang Seng Index) via yfinance
- Mainland China indices (Shanghai, Shenzhen, CSI 300)
- A-H share premium data
- Southbound capital flow data (synthetic for demonstration)
- Stock Connect usage data

### Data Structure

**Event Studies Data**:
```python
# Panel data with columns:
['date', 'stock_id', 'returns', 'market_returns']
```

**Market Efficiency Data**:
```python
# Efficiency measures with columns:
['date', 'stock_id', 'bid_ask_spread', 'price_impact', 'amihud_illiquidity', 'volume']
```

**GARCH Data**:
```python
# Returns and volatility data:
['date', 'returns', 'southbound_flow']
```

**VAR Data**:
```python
# Multi-variable time series:
['date', 'hsi_returns', 'mainland_returns', 'southbound_flows', 'hsi_volatility']
```

## Running the Complete Analysis

### Option 1: Run All Phases

```python
from main_analysis import DissertationAnalysis

# Initialize and run complete analysis
dissertation_analysis = DissertationAnalysis()
results = dissertation_analysis.run_complete_analysis()
```

### Option 2: Run Individual Phases

```python
# Phase 1: Event Studies
from src.phase1_event_studies import main as run_event_studies
event_results = run_event_studies()

# Phase 2: Market Efficiency
from src.phase2_market_efficiency import main as run_efficiency
efficiency_results = run_efficiency()

# Phase 3: GARCH Models
from src.phase3_garch_models import main as run_garch
garch_results = run_garch()

# Phase 4: VAR Analysis
from src.phase4_var_analysis import main as run_var
var_results = run_var()

# Machine Learning
from src.ml_volatility_forecasting import main as run_ml
ml_results = run_ml()
```

## Key Research Questions Addressed

### 1. Volatility Impact
- **Question**: How do Southbound capital flows affect HSI volatility?
- **Method**: GARCH models with exogenous variables
- **Output**: Quantified impact coefficients and structural breaks

### 2. Pricing Efficiency
- **Question**: What is the impact on pricing efficiency of dually-listed A-H shares?
- **Method**: ARDL cointegration analysis
- **Output**: Long-run relationship and convergence evidence

### 3. Structural Breaks
- **Question**: Are there structural breaks around Stock Connect policy changes?
- **Method**: Chow tests and CUSUM analysis
- **Output**: Break date identification and significance testing

### 4. Cross-Market Integration
- **Question**: How do cross-market spillovers evolve over time?
- **Method**: VAR models with impulse response functions
- **Output**: Dynamic transmission effects and causality patterns

## Model Specifications

### GARCH Models

**Basic GARCH(1,1)**:
```
Mean Equation: R_t = μ + ε_t
Variance Equation: σ²_t = ω + α * ε²_{t-1} + β * σ²_{t-1} + γ * Southbound_Flow_{t-1}
```

**GJR-GARCH (Asymmetric)**:
```
Variance Equation: σ²_t = ω + α * ε²_{t-1} + β * σ²_{t-1} + γ * I_{t-1} * ε²_{t-1} + δ * Southbound_Flow_{t-1}
```

### VAR Models

**4-Variable VAR**:
```
Y_t = c + Σᵏᵢ₌₁ Aᵢ * Y_{t-i} + ε_t
Where Y_t = [R_hk, R_cn, Flow_sb, Vol_hk]'
```

### Machine Learning Models

**LSTM Architecture**:
```
Input Layer: 60 time steps
LSTM Layers: 50, 30, 20 units
Dropout: 0.2
Output: Next-day volatility
```

## Output and Results

### Event Studies
- Cumulative abnormal returns plots
- Cross-sectional regression results
- Statistical significance testing

### Market Efficiency
- Panel regression coefficients
- ARDL bounds testing results
- Efficiency evolution charts

### GARCH Models
- Model fit statistics (AIC, BIC)
- Parameter estimates and significance
- Volatility forecasts

### VAR Analysis
- Impulse response functions
- Granger causality test results
- Variance decomposition

### Machine Learning
- Model performance metrics (MSE, MAE, RMSE)
- Training history plots
- Prediction accuracy visualizations

## Robustness Checks

### Alternative Specifications
- Different GARCH orders (p,q)
- Alternative volatility measures
- Various Southbound flow proxies
- Different time windows

### Sub-sample Analysis
- Pre vs. post Stock Connect
- Crisis vs. normal periods
- High vs. low volatility regimes

### Endogeneity Concerns
- Instrumental variables approach
- Natural experiments
- Placebo tests

## Expected Outcomes

### Volatility Impact
- Quantified effect of Southbound flows on HSI volatility
- Identification of asymmetric effects
- Structural break evidence around policy changes

### Pricing Efficiency
- Convergence of A-H share premiums
- Reduction in bid-ask spreads
- Improved market liquidity measures

### Cross-Market Integration
- Evidence of return and volatility spillovers
- Lead-lag relationships between markets
- Integration evolution over time

### Policy Implications
- Optimal Stock Connect design
- Risk management recommendations
- Market development suggestions

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Issues**: Check data format and missing values
   ```python
   # Check data structure
   print(data.info())
   print(data.isnull().sum())
   ```

3. **Model Convergence**: Adjust parameters or use different specifications
   ```python
   # Try different GARCH orders
   model = arch_model(returns, vol='GARCH', p=2, q=1)
   ```

4. **Memory Issues**: Reduce data size or use chunked processing
   ```python
   # Process data in chunks
   chunk_size = 1000
   for chunk in data.groupby(np.arange(len(data)) // chunk_size):
       # Process chunk
   ```

### Performance Optimization

1. **Use GPU for ML models**:
   ```python
   import tensorflow as tf
   gpus = tf.config.experimental.list_physical_devices('GPU')
   if gpus:
       tf.config.experimental.set_memory_growth(gpus[0], True)
   ```

2. **Parallel processing for large datasets**:
   ```python
   from multiprocessing import Pool
   with Pool() as pool:
       results = pool.map(process_function, data_chunks)
   ```

## Contributing

To extend the framework:

1. **Add new models**: Create new classes following the existing pattern
2. **Add new data sources**: Extend the DataCollector class
3. **Add new metrics**: Implement new evaluation functions
4. **Add new visualizations**: Create new plotting functions

## Citation

If you use this framework in your research, please cite:

```
Dissertation Analysis Framework for Southbound Capital Flow Impact Study
Author: [Your Name]
Institution: UCL
Year: 2024
```

## License

This framework is provided for academic research purposes. Please ensure compliance with data usage agreements and institutional requirements.

## Support

For technical support or questions about the methodology:

1. Check the methodology documentation in `methodology/methodology_framework.md`
2. Review the example implementations in the `src/` directory
3. Run the test scripts to verify functionality
4. Consult the troubleshooting section above

## Future Enhancements

### Planned Features
- Real-time data integration
- Additional machine learning models (Transformer, TCN)
- Interactive dashboards
- Automated report generation
- Cloud deployment options

### Research Extensions
- International comparison studies
- Alternative market efficiency measures
- Advanced causality testing methods
- Portfolio optimization applications