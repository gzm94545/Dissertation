# Quick Start Guide: Southbound Capital Flow Analysis

## Overview
This comprehensive analysis framework examines the impact of Southbound Capital Flow on Hong Kong Stock Market's pricing efficiency and volatility using multiple methodologies.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Sample Data
```bash
python data_preparation.py
```
This creates sample data files in the `data/` directory.

### 3. Run Complete Analysis
```bash
python main_analysis.py
```
This runs all phases of the analysis and generates results.

## 📊 Analysis Phases

### Phase 1: Event Studies (Week 1-2)
- **Purpose**: Analyze immediate market reactions to Stock Connect policy changes
- **Key Events**: Shanghai Connect (2014), Shenzhen Connect (2016), ETF Connect (2022)
- **Output**: Abnormal returns, cumulative abnormal returns, cross-sectional analysis

### Phase 2: Market Efficiency Analysis (Week 2-3)
- **Purpose**: Examine pricing efficiency improvements
- **Methods**: Panel regression, ARDL models
- **Measures**: Bid-ask spreads, price impact, return autocorrelation, A-H premiums

### Phase 3: GARCH Volatility Models (Week 3-4)
- **Purpose**: Analyze volatility dynamics and structural breaks
- **Models**: GARCH(1,1), GJR-GARCH, GARCH with exogenous variables
- **Tests**: Structural break testing, model diagnostics

### Phase 4: VAR Analysis (Week 4-5)
- **Purpose**: Cross-market spillovers and causality
- **Methods**: Vector Autoregression, Impulse Response Functions, Granger Causality
- **Variables**: HSI returns, Mainland returns, Southbound flows, volatility

### Machine Learning: Volatility Forecasting
- **Purpose**: Advanced volatility prediction
- **Models**: LSTM, GRU, Hybrid GARCH-LSTM
- **Features**: Technical indicators, Southbound flows, market variables

## 📁 Project Structure

```
dissertation/
├── README.md                    # Project overview
├── requirements.txt             # Python dependencies
├── config.py                   # Analysis configuration
├── main_analysis.py            # Main execution script
├── data_preparation.py         # Data preparation utilities
├── QUICK_START.md             # This guide
├── methodology/
│   └── methodology_framework.md # Detailed methodology
├── src/
│   ├── phase1_event_studies.py      # Event study analysis
│   ├── phase2_market_efficiency.py  # Market efficiency analysis
│   ├── phase3_garch_volatility.py   # GARCH volatility models
│   ├── phase4_var_analysis.py       # VAR analysis
│   └── ml_volatility_forecasting.py # Machine learning models
├── data/                       # Data files
│   ├── sample_time_series_data.csv
│   ├── sample_panel_data.csv
│   ├── time_series_template.csv
│   └── panel_template.csv
└── results/                    # Analysis outputs
    ├── event_study_results.csv
    ├── market_efficiency_results.csv
    ├── garch_model_comparison.csv
    ├── structural_break_results.csv
    ├── granger_causality_results.csv
    ├── ml_model_comparison.csv
    └── comprehensive_report.txt
```

## 🔧 Configuration

### Data Requirements
- **Time Series Data**: Daily HSI returns, Southbound flows, market variables
- **Panel Data**: Stock-level efficiency measures, firm characteristics
- **Event Dates**: Stock Connect policy change dates

### Key Parameters
- **Event Windows**: [-10, +10] trading days
- **Estimation Windows**: [-120, -11] trading days
- **GARCH Models**: GARCH(1,1), GJR-GARCH(1,1)
- **VAR Lag Selection**: BIC criterion
- **ML Sequence Length**: 20 time steps

## 📈 Expected Results

### Event Studies
- Abnormal returns around Stock Connect launches
- Cross-sectional analysis of market reactions
- Statistical significance tests

### Market Efficiency
- Panel regression results with Southbound flow effects
- ARDL bounds testing for cointegration
- Efficiency measure improvements

### Volatility Analysis
- GARCH model comparisons (AIC, BIC)
- Structural break tests around policy changes
- Conditional volatility dynamics

### VAR Analysis
- Granger causality tests
- Impulse response functions
- Cross-market spillover effects

### Machine Learning
- Model performance comparisons (RMSE, MAE, R²)
- Training history plots
- Prediction accuracy analysis

## 🎯 Key Research Questions

1. **How do Southbound capital flows affect HSI volatility?**
   - GARCH models with exogenous Southbound flow variables
   - Structural break testing around policy changes

2. **What is the impact on pricing efficiency?**
   - Panel regression analysis of efficiency measures
   - A-H share premium convergence analysis

3. **Are there cross-market spillovers?**
   - VAR analysis with impulse response functions
   - Granger causality testing

4. **Can ML models improve volatility forecasting?**
   - LSTM, GRU, and hybrid model comparisons
   - Feature importance analysis

## 🔍 Data Sources

### Primary Sources (Recommended)
- **Bloomberg Terminal**: HSI data, Southbound flows
- **Wind Database**: Chinese market data, A-H shares
- **HKEX**: Stock Connect statistics
- **Hang Seng Indexes**: HSI components and weights

### Alternative Sources
- **yfinance**: Free HSI data (limited)
- **FRED**: Economic indicators
- **World Bank**: Macroeconomic data

## 📊 Output Files

### Results CSV Files
- `event_study_results.csv`: Event study statistics
- `market_efficiency_results.csv`: Panel regression results
- `garch_model_comparison.csv`: GARCH model diagnostics
- `structural_break_results.csv`: Break test results
- `granger_causality_results.csv`: Causality test results
- `ml_model_comparison.csv`: ML model performance

### Reports
- `comprehensive_report.txt`: Complete analysis summary
- Individual phase reports with detailed results

## 🛠️ Customization

### Modify Configuration
Edit `config.py` to adjust:
- Event dates and windows
- Model parameters
- Statistical significance levels
- Output settings

### Add Your Data
1. Prepare data in the format shown in templates
2. Update data paths in analysis scripts
3. Adjust variable names if needed

### Extend Analysis
- Add new efficiency measures
- Include additional GARCH specifications
- Implement new ML architectures
- Add robustness checks

## 🚨 Troubleshooting

### Common Issues
1. **Missing Dependencies**: Run `pip install -r requirements.txt`
2. **Data Format**: Use provided templates as guides
3. **Memory Issues**: Reduce data size or enable memory-efficient processing
4. **Convergence Issues**: Adjust GARCH model parameters

### Performance Tips
- Use sample data for testing
- Run phases individually for debugging
- Monitor memory usage with large datasets
- Enable parallel processing for speed

## 📚 Methodology Details

For detailed methodology information, see:
- `methodology/methodology_framework.md`: Complete methodology
- Individual phase scripts: Implementation details
- Configuration file: Parameter explanations

## 🎓 Academic Use

This framework is designed for:
- **UCL Dissertation**: Comprehensive analysis structure
- **Academic Research**: Reproducible methodology
- **Policy Analysis**: Stock Connect impact assessment
- **Market Research**: Hong Kong market efficiency analysis

## 📞 Support

For questions or issues:
1. Check the methodology framework
2. Review configuration options
3. Examine sample data formats
4. Run individual phases for debugging

---

**Happy Analyzing! 🚀**