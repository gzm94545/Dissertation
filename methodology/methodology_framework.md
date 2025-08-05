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
              δ * Premium_{t-1} + θ * Southbound_{t-1} + ε_t
```

**Bounds Testing**:
- H₀: δ = θ = 0 (No cointegration)
- H₁: δ ≠ 0 or θ ≠ 0 (Cointegration exists)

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
σ²_t = ω + α * ε²_{t-1} + β * σ²_{t-1} + γ * I_{t-1} * ε²_{t-1} + 
        δ * Southbound_Flow_{t-1}
```
Where I_t = 1 if ε_t < 0, 0 otherwise

### 3.3 Structural Break Testing
**Chow Test**: Test for structural breaks around Stock Connect dates
**CUSUM Test**: Continuous monitoring for parameter stability

## 4. VAR Analysis (Phase 4)

### 4.1 VAR Model Specification
**Variables**:
- HSI returns (R_hk)
- Mainland index returns (R_cn)
- Southbound capital flows (Flow_sb)
- HSI volatility (Vol_hk)

**Model**:
```
Y_t = c + Σᵏᵢ₌₁ Aᵢ * Y_{t-i} + ε_t
```
Where Y_t = [R_hk, R_cn, Flow_sb, Vol_hk]'

### 4.2 Impulse Response Functions
- Trace dynamic effects of Southbound flow shocks
- Analyze volatility spillovers
- Measure persistence of effects

### 4.3 Granger Causality Testing
- Test directional causality between variables
- Identify lead-lag relationships

## 5. Machine Learning Approaches

### 5.1 LSTM Model for Volatility Forecasting
**Architecture**:
- Input layer: 60 time steps
- LSTM layers: 50, 30, 20 units
- Dropout: 0.2
- Output: Next-day volatility

**Features**:
- Lagged returns (1-60 days)
- Lagged volatility (1-60 days)
- Lagged Southbound flows (1-60 days)
- Technical indicators

### 5.2 GRU Model
**Advantages**:
- Faster training than LSTM
- Better for shorter sequences
- Less prone to overfitting

### 5.3 Hybrid Models

#### 5.3.1 GARCH-LSTM Hybrid
**Stage 1**: Fit GARCH model
```
σ²_garch = GARCH(returns, southbound_flows)
```

**Stage 2**: LSTM with GARCH residuals
```
Input: [GARCH_volatility, GARCH_residuals, southbound_flows]
Output: Next-day_volatility
```

#### 5.3.2 ARIMA-GRU Hybrid
**Stage 1**: ARIMA for trend and seasonality
```
ARIMA_residuals = ARIMA(volatility) - ARIMA_forecast
```

**Stage 2**: GRU for residual modeling
```
Input: [ARIMA_residuals, southbound_flows, market_controls]
Output: Volatility_residual_forecast
```

## 6. Model Evaluation Framework

### 6.1 Econometric Model Diagnostics
- **Residual Analysis**: Normality, autocorrelation, heteroskedasticity
- **Model Stability**: CUSUM, CUSUMSQ tests
- **Specification Tests**: LM test, ARCH test
- **Information Criteria**: AIC, BIC, HQIC

### 6.2 Machine Learning Evaluation
- **Metrics**: MSE, MAE, RMSE, MAPE
- **Cross-validation**: Time series CV
- **Backtesting**: Rolling window approach
- **Statistical Tests**: Diebold-Mariano test

### 6.3 Economic Significance
- **Economic Loss Functions**: Value-at-Risk, Expected Shortfall
- **Trading Strategy Performance**: Sharpe ratio, maximum drawdown
- **Cost-Benefit Analysis**: Transaction costs vs. forecasting gains

## 7. Robustness Checks

### 7.1 Alternative Specifications
- Different GARCH orders (p,q)
- Alternative volatility measures (realized volatility)
- Various Southbound flow proxies
- Different time windows

### 7.2 Sub-sample Analysis
- Pre vs. post Stock Connect
- Crisis vs. normal periods
- High vs. low volatility regimes

### 7.3 Endogeneity Concerns
- Instrumental variables approach
- Natural experiments
- Placebo tests

## 8. Implementation Timeline

### Week 1-2: Event Studies
- Data collection and cleaning
- Event study implementation
- Cross-sectional analysis
- Initial results and visualization

### Week 2-3: Market Efficiency
- Panel regression setup
- ARDL model implementation
- Efficiency measures calculation
- Results interpretation

### Week 3-4: GARCH Models
- GARCH(1,1) and GJR-GARCH fitting
- Structural break testing
- Volatility forecasting
- Model comparison

### Week 4-5: VAR and Integration
- VAR model specification
- Impulse response analysis
- Granger causality testing
- Comprehensive results synthesis

### Week 5-6: Machine Learning
- LSTM/GRU implementation
- Hybrid model development
- Performance evaluation
- Final model selection

## 9. Expected Outcomes

### 9.1 Volatility Impact
- Quantified effect of Southbound flows on HSI volatility
- Identification of asymmetric effects
- Structural break evidence around policy changes

### 9.2 Pricing Efficiency
- Convergence of A-H share premiums
- Reduction in bid-ask spreads
- Improved market liquidity measures

### 9.3 Cross-Market Integration
- Evidence of return and volatility spillovers
- Lead-lag relationships between markets
- Integration evolution over time

### 9.4 Policy Implications
- Optimal Stock Connect design
- Risk management recommendations
- Market development suggestions