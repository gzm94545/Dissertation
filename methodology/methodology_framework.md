# Methodology Framework: Southbound Capital Flow Impact Analysis

## 1. Event Studies Analysis (Phase 1)

### 1.1 Event Study Design
**Objective**: Analyze immediate market reactions to Stock Connect policy changes

**Key Events**:
- November 17, 2014: Shanghai-Hong Kong Stock Connect launch
- December 5, 2016: Shenzhen-Hong Kong Stock Connect launch
- April 11, 2022: ETF Connect launch
- Policy changes and quota adjustments

**Methodology**:
```python
# Event window: [-10, +10] trading days
# Estimation window: [-120, -11] trading days
# Market model: R_it = α_i + β_i * R_mt + ε_it
# Abnormal returns: AR_it = R_it - (α̂_i + β̂_i * R_mt)
# Cumulative abnormal returns: CAR_i = Σ AR_it
```

### 1.2 Cross-Sectional Analysis
- **Dependent Variable**: Cumulative Abnormal Returns (CAR)
- **Independent Variables**: 
  - Stock characteristics (market cap, beta, liquidity)
  - Southbound flow intensity
  - Sector dummies
  - Policy change magnitude

## 2. Market Efficiency Analysis (Phase 2)

### 2.1 Panel Regression Framework
**Model Specification**:
```
Efficiency_ijt = α + β₁ * Southbound_Flow_t + β₂ * Market_Controls_t + 
                 β₃ * Stock_Characteristics_ij + β₄ * Time_Fixed_Effects_t + 
                 β₅ * Stock_Fixed_Effects_ij + ε_ijt
```

**Efficiency Measures**:
- Bid-ask spreads
- Price impact measures
- Return autocorrelation
- A-H share price premium convergence

### 2.2 ARDL Model for Cointegration
**Objective**: Test long-run relationship between A-H share premiums and Southbound flows

**Model**:
```
ΔPremium_t = α + Σᵏᵢ₌₁ βᵢ * ΔPremium_{t-i} + Σᵏᵢ₌₀ γᵢ * ΔSouthbound_{t-i} + 
              δ₁ * Premium_{t-1} + δ₂ * Southbound_{t-1} + ε_t
```

**Bounds Testing**:
- H₀: δ₁ = δ₂ = 0 (No cointegration)
- Critical values from Pesaran et al. (2001)

## 3. GARCH Volatility Models (Phase 3)

### 3.1 Basic GARCH(1,1) Model
**Mean Equation**:
```
R_t = μ + ε_t
```

**Variance Equation**:
```
σ²_t = ω + α * ε²_{t-1} + β * σ²_{t-1} + γ * Southbound_Flow_{t-1}
```

### 3.2 GJR-GARCH Model (Asymmetric)
**Variance Equation**:
```
σ²_t = ω + α * ε²_{t-1} + β * σ²_{t-1} + γ * Southbound_Flow_{t-1} + 
        λ * I_{t-1} * ε²_{t-1}
```
Where I_{t-1} = 1 if ε_{t-1} < 0, 0 otherwise

### 3.3 Structural Break Testing
**Chow Test**: Test for structural breaks around Stock Connect dates
**CUSUM Test**: Continuous monitoring of parameter stability

## 4. VAR Analysis (Phase 4)

### 4.1 VAR Model Specification
**Variables**:
- HSI returns (R_hk)
- Mainland index returns (R_cn)
- Southbound capital flows (Flow_sb)
- HSI volatility (Vol_hk)

**Model**:
```
Y_t = A₀ + Σᵏᵢ₌₁ Aᵢ * Y_{t-i} + ε_t
```
Where Y_t = [R_hk, R_cn, Flow_sb, Vol_hk]'

### 4.2 Impulse Response Functions
- Trace effects of Southbound flow shocks on HSI returns
- Analyze volatility spillovers
- Test for asymmetric responses

### 4.3 Granger Causality Testing
- H₀: Southbound flows do not Granger-cause HSI returns
- H₀: HSI returns do not Granger-cause Southbound flows

## 5. Machine Learning Approaches

### 5.1 LSTM Model for Volatility Forecasting
**Architecture**:
- Input layer: 20 time steps
- LSTM layers: 2 layers (50, 25 units)
- Dropout: 0.2
- Dense layer: 1 unit (volatility forecast)

**Features**:
- Lagged returns (1-20 days)
- Lagged volatility (1-20 days)
- Lagged Southbound flows (1-20 days)
- Technical indicators

### 5.2 GRU Model
**Architecture**:
- Input layer: 20 time steps
- GRU layers: 2 layers (40, 20 units)
- Dropout: 0.3
- Dense layer: 1 unit

### 5.3 Hybrid Models

#### GARCH-LSTM Hybrid
**Stage 1**: Fit GARCH model to get predicted volatility and standardized residuals
**Stage 2**: Use GARCH outputs + Southbound flows as LSTM inputs

#### ARIMA-GRU Hybrid
**Stage 1**: ARIMA for trend and seasonality
**Stage 2**: GRU for residual forecasting with Southbound flow features

## 6. Model Evaluation Framework

### 6.1 Econometric Model Diagnostics
- **Stationarity**: ADF, KPSS tests
- **Normality**: Jarque-Bera test
- **Heteroskedasticity**: ARCH-LM test
- **Autocorrelation**: Ljung-Box test
- **Model Selection**: AIC, BIC, HQIC

### 6.2 Machine Learning Evaluation
- **In-sample**: R², RMSE, MAE
- **Out-of-sample**: Walk-forward validation
- **Cross-validation**: Time series CV
- **Model Comparison**: Diebold-Mariano test

### 6.3 Economic Significance
- **Volatility Reduction**: Percentage change in conditional volatility
- **Efficiency Gains**: Reduction in bid-ask spreads
- **Risk-Adjusted Returns**: Sharpe ratio improvements
- **Market Integration**: Convergence in A-H premiums

## 7. Robustness Checks

### 7.1 Alternative Specifications
- Different GARCH orders (GARCH(2,1), GARCH(1,2))
- Alternative efficiency measures
- Different event windows
- Various Southbound flow proxies

### 7.2 Sub-sample Analysis
- Pre vs. Post Stock Connect
- High vs. Low volatility periods
- Different market regimes
- Sector-specific analysis

### 7.3 Endogeneity Concerns
- Instrumental Variables approach
- Natural experiments
- Placebo tests
- Reverse causality testing

## 8. Data Requirements

### 8.1 Primary Data
- **HSI**: Daily returns, prices, volume (2014-2024)
- **Southbound Flows**: Daily net flows, gross flows, turnover
- **A-H Shares**: Daily prices, premiums, trading volume
- **Market Indices**: CSI 300, SSE Composite, SZSE Component

### 8.2 Control Variables
- **Macroeconomic**: Interest rates, exchange rates, GDP growth
- **Market**: VIX, global market indices, commodity prices
- **Policy**: Central bank actions, regulatory changes
- **Technical**: Moving averages, momentum indicators

### 8.3 Data Sources
- **Bloomberg Terminal**: Market data, flows
- **Wind Database**: Chinese market data
- **Hang Seng Indexes**: HSI components and weights
- **HKEX**: Trading statistics, Stock Connect data