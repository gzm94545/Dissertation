# Southbound Capital Flow Analysis
## Analysis of the Impact on Hong Kong Stock Market's Pricing Efficiency and Volatility

**UCL Dissertation Project**  
*An Empirical Study Based on Daily Data*

---

## 📊 Project Overview

This repository contains a comprehensive analysis framework for examining the impact of Southbound Capital Flow (via Shanghai-Hong Kong and Shenzhen-Hong Kong Stock Connect programs) on Hong Kong stock market pricing efficiency and volatility.

### Key Research Questions
1. How do Stock Connect programs affect Hong Kong stock market pricing efficiency?
2. What is the impact on market volatility and return dynamics?
3. How do cross-market spillover effects manifest through these programs?
4. Can machine learning models improve volatility forecasting in this context?

---

## 🎯 Strategic Implementation Sequence

### Phase 1: Event Studies (Week 1-2) ✅ **COMPLETED**
- **Objective**: Establish baseline impact evidence
- **Methods**: Classical event study methodology with multiple model specifications
- **Key Features**:
  - Market Model, Mean Return Model, CAPM implementations
  - Comprehensive statistical testing (t-tests, sign tests, bootstrap)
  - Standardized abnormal returns and cross-sectional tests
  - Visualization and interpretation tools

### Phase 2: Market Efficiency Analysis (Week 2-3) 🚧 **IN PROGRESS**
- **Objective**: Deeper analysis of efficiency improvements
- **Methods**: Panel regression techniques and cross-sectional variation analysis
- **Features**: Time-varying efficiency metrics, structural break analysis

### Phase 3: GARCH Volatility Models (Week 3-4) ⏳ **PENDING**
- **Objective**: Advanced econometric analysis of volatility dynamics
- **Methods**: GARCH(1,1), GJR-GARCH with southbound flows as exogenous variables
- **Features**: Structural break testing, spillover analysis

### Phase 4: VAR Analysis & Integration (Week 4-5) ⏳ **PENDING**
- **Objective**: Cross-market return and volatility transmission
- **Methods**: Vector Autoregression, Impulse Response Functions, Granger causality
- **Features**: Comprehensive market integration analysis

### Machine Learning Approaches ⏳ **PENDING**
- **LSTM & GRU Models**: Next-day volatility forecasting
- **Hybrid Models**: GARCH-LSTM, ARIMA-GRU, ARIMA-LSTM combinations
- **Features**: Advanced neural network architectures for financial forecasting

### Pricing Efficiency Analysis ⏳ **PENDING**
- **VAR Spillovers**: Cross-market impact analysis
- **ARDL Cointegration**: A-H share premium convergence testing
- **Features**: Long-run equilibrium and short-term dynamics

---

## 🚀 Quick Start

### Prerequisites
```bash
# Install required packages
pip install -r requirements.txt
```

### Running Phase 1 Event Study Analysis
```bash
# Run the comprehensive demonstration
python demo_phase1.py
```

This will:
1. Load market data and synthetic southbound flow data
2. Perform event study analysis for both Stock Connect launches
3. Apply multiple model specifications (Mean Return, Market Model, CAPM)
4. Conduct comprehensive statistical testing
5. Generate visualizations and save results

---

## 📁 Project Structure

```
├── config/
│   └── config.py                 # Project configuration and parameters
├── src/
│   ├── utils/                    # Utility modules
│   │   ├── data_loader.py        # Data loading and preprocessing
│   │   ├── statistical_tests.py  # Comprehensive statistical testing suite
│   │   └── visualization.py      # Visualization utilities
│   ├── phase1_event_studies/     # Phase 1: Event Study Analysis
│   │   ├── event_study.py        # Main event study analyzer
│   │   └── abnormal_returns.py   # Advanced abnormal returns calculator
│   ├── phase2_market_efficiency/ # Phase 2: Market Efficiency Analysis
│   ├── phase3_garch_models/      # Phase 3: GARCH Volatility Models
│   ├── phase4_var_analysis/      # Phase 4: VAR Analysis
│   ├── machine_learning/         # ML Models (LSTM, GRU)
│   ├── hybrid_models/            # Hybrid Approaches
│   └── pricing_efficiency/       # Pricing Efficiency Analysis
├── data/
│   ├── raw/                      # Raw data files
│   ├── processed/                # Processed datasets
│   └── results/                  # Analysis results and outputs
├── notebooks/                    # Jupyter notebooks for interactive analysis
├── tests/                        # Unit tests
├── docs/                         # Documentation
├── demo_phase1.py               # Phase 1 demonstration script
└── requirements.txt             # Python dependencies
```

---

## 🔬 Methodology Details

### Event Study Framework
- **Event Windows**: [-10, +10] days around Stock Connect launches
- **Estimation Windows**: 250 trading days before event window
- **Statistical Tests**: 
  - Cumulative Abnormal Returns (CAR) t-tests
  - Patell standardized test
  - Sign tests for directional accuracy
  - Bootstrap significance testing

### Model Specifications
1. **Mean Return Model**: `AR_i,t = R_i,t - μ_i`
2. **Market Model**: `AR_i,t = R_i,t - (α_i + β_i × R_m,t)`
3. **CAPM Model**: `AR_i,t = (R_i,t - R_f,t) - [α_i + β_i × (R_m,t - R_f,t)]`

### Key Events Analyzed
- **Shanghai-Hong Kong Stock Connect**: November 17, 2014
- **Shenzhen-Hong Kong Stock Connect**: December 5, 2016

---

## 📈 Sample Results

### Phase 1 Event Study Key Findings
- ✅ Comprehensive event study methodology successfully implemented
- ✅ Multiple model specifications for robustness testing
- ✅ Statistical significance testing with multiple approaches
- ✅ Immediate market reaction detection and quantification

### Visualization Outputs
- Daily and cumulative abnormal returns plots
- Standardized abnormal returns analysis
- Bootstrap distribution testing
- Cross-sectional analysis across events

---

## 🛠️ Technical Features

### Data Infrastructure
- **Automated Data Loading**: Yahoo Finance integration for market data
- **Synthetic Data Generation**: Realistic southbound flow simulation
- **Data Validation**: Comprehensive data quality checks
- **Flexible Configuration**: Easy parameter adjustment via config files

### Statistical Robustness
- **Multiple Model Specifications**: Comparative analysis across methodologies
- **Bootstrap Testing**: Non-parametric significance testing
- **Cross-sectional Analysis**: Portfolio-level statistical inference
- **Residual Analysis**: Model diagnostics and validation

### Visualization & Reporting
- **Professional Plots**: Publication-ready visualizations
- **Interactive Analysis**: Plotly-based interactive charts
- **Comprehensive Reports**: Automated results summarization
- **Export Capabilities**: Multiple output formats (PNG, HTML, CSV)

---

## 📊 Data Requirements

### Market Data (via Yahoo Finance)
- **Hang Seng Index** (^HSI): Primary target index
- **Shanghai Composite** (000001.SS): Market model benchmark
- **Shenzhen Component** (399001.SZ): Alternative benchmark
- **CSI 300** (000300.SS): Broad market proxy

### Southbound Flow Data
- Daily Shanghai-Hong Kong Connect flows
- Daily Shenzhen-Hong Kong Connect flows
- Total aggregated southbound flows
- *Note: Currently using synthetic data for demonstration*

---

## 🔄 Development Roadmap

### Phase 2: Market Efficiency Analysis
- [ ] Panel regression implementation
- [ ] Time-varying efficiency metrics
- [ ] Cross-sectional variation analysis
- [ ] Structural break testing

### Phase 3: GARCH Models
- [ ] GARCH(1,1) with exogenous variables
- [ ] GJR-GARCH for leverage effects
- [ ] Volatility spillover analysis
- [ ] Model comparison and selection

### Phase 4: VAR Integration
- [ ] Vector Autoregression modeling
- [ ] Impulse Response Functions
- [ ] Granger causality testing
- [ ] Cross-market integration metrics

### Machine Learning Enhancement
- [ ] LSTM volatility forecasting
- [ ] GRU model implementation  
- [ ] Hybrid GARCH-LSTM models
- [ ] Performance benchmarking

---

## 🤝 Contributing

This is a dissertation project, but suggestions and improvements are welcome:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create a Pull Request

---

## 📚 References

### Key Academic Papers
- MacKinlay, A. C. (1997). Event studies in economics and finance
- Campbell, J. Y., Lo, A. W., & MacKinlay, A. C. (1997). The econometrics of financial markets
- Patell, J. M. (1976). Corporate forecasts of earnings per share and stock price behavior
- Boehmer, E., Masumeci, J., & Poulsen, A. B. (1991). Event-study methodology under conditions of event-induced variance

### Data Sources
- Yahoo Finance API for market data
- Hong Kong Stock Exchange for Stock Connect information
- Shanghai Stock Exchange for mainland market data

---

## 📝 License

This project is for academic purposes as part of a UCL dissertation. Please cite appropriately if using any components.

---

## 📧 Contact

For questions regarding this analysis framework or methodology:
- **Project**: UCL Dissertation - Southbound Capital Flow Analysis
- **Topic**: Analysis of Impact on Hong Kong Stock Market Pricing Efficiency and Volatility
- **Methodology**: Event Studies, GARCH Models, VAR Analysis, Machine Learning

---

*Last Updated: January 2025*  
*Status: Phase 1 Completed ✅, Phase 2 In Progress 🚧*