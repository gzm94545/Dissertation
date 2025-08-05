"""
Phase 3: GARCH Volatility Models
Analyzes volatility dynamics and structural breaks using GARCH models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from arch import arch_model
from arch.univariate import GARCH, GJRGARCH
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import het_breuschpagan
import warnings
warnings.filterwarnings('ignore')

class GARCHVolatilityAnalysis:
    """
    Comprehensive GARCH volatility analysis with structural break testing
    """
    
    def __init__(self, returns_data, southbound_flows):
        """
        Initialize GARCH volatility analysis
        
        Parameters:
        -----------
        returns_data : pd.DataFrame
            Returns data with columns: ['date', 'returns']
        southbound_flows : pd.DataFrame
            Southbound capital flow data
        """
        self.returns_data = returns_data
        self.southbound_flows = southbound_flows
        self.results = {}
        
    def data_preparation(self):
        """
        Prepare data for GARCH analysis
        """
        # Merge data
        self.analysis_data = self.returns_data.merge(
            self.southbound_flows, on='date', how='left'
        ).dropna()
        
        # Calculate returns and volatility measures
        self.analysis_data['returns'] = self.analysis_data['returns'] * 100  # Convert to percentage
        self.analysis_data['volatility'] = abs(self.analysis_data['returns'])
        
        # Create lagged variables
        self.analysis_data['southbound_lag1'] = self.analysis_data['southbound_flow'].shift(1)
        self.analysis_data['volatility_lag1'] = self.analysis_data['volatility'].shift(1)
        
        # Remove missing values
        self.analysis_data = self.analysis_data.dropna()
        
        print(f"Data prepared: {len(self.analysis_data)} observations")
        return self.analysis_data
    
    def stationarity_tests(self):
        """
        Test for stationarity of returns and Southbound flows
        """
        print("\nStationarity Tests")
        print("=" * 50)
        
        variables = ['returns', 'southbound_flow']
        
        for var in variables:
            # ADF test
            adf_stat, adf_pvalue, _, _, _, _ = adfuller(self.analysis_data[var])
            
            print(f"\n{var.upper()} ADF Test:")
            print(f"ADF Statistic: {adf_stat:.4f}")
            print(f"P-value: {adf_pvalue:.4f}")
            print(f"Stationary: {'Yes' if adf_pvalue < 0.05 else 'No'}")
    
    def basic_garch_model(self):
        """
        Fit basic GARCH(1,1) model
        """
        print("\nBasic GARCH(1,1) Model")
        print("=" * 50)
        
        # Fit GARCH model
        model = arch_model(
            self.analysis_data['returns'],
            vol='GARCH',
            p=1, q=1,
            dist='normal'
        )
        
        garch_fit = model.fit(disp='off')
        
        print("GARCH(1,1) Model Results:")
        print(garch_fit.summary())
        
        # Store results
        self.results['garch_basic'] = garch_fit
        
        # Extract conditional volatility
        self.analysis_data['garch_volatility'] = garch_fit.conditional_volatility
        
        return garch_fit
    
    def gjr_garch_model(self):
        """
        Fit GJR-GARCH model for asymmetric effects
        """
        print("\nGJR-GARCH Model (Asymmetric)")
        print("=" * 50)
        
        # Fit GJR-GARCH model
        model = arch_model(
            self.analysis_data['returns'],
            vol='GARCH',
            p=1, q=1,
            o=1,  # Order of asymmetric terms
            dist='normal'
        )
        
        gjr_fit = model.fit(disp='off')
        
        print("GJR-GARCH Model Results:")
        print(gjr_fit.summary())
        
        # Store results
        self.results['gjr_garch'] = gjr_fit
        
        # Extract conditional volatility
        self.analysis_data['gjr_volatility'] = gjr_fit.conditional_volatility
        
        return gjr_fit
    
    def garch_with_exogenous_variables(self):
        """
        Fit GARCH model with Southbound flows as exogenous variable
        """
        print("\nGARCH Model with Southbound Flows")
        print("=" * 50)
        
        # Prepare exogenous variables
        exog_vars = ['southbound_lag1']
        
        # Fit GARCH model with exogenous variables
        model = arch_model(
            self.analysis_data['returns'],
            vol='GARCH',
            p=1, q=1,
            x=self.analysis_data[exog_vars],
            dist='normal'
        )
        
        garch_exog_fit = model.fit(disp='off')
        
        print("GARCH with Exogenous Variables Results:")
        print(garch_exog_fit.summary())
        
        # Store results
        self.results['garch_exog'] = garch_exog_fit
        
        return garch_exog_fit
    
    def structural_break_analysis(self):
        """
        Test for structural breaks in volatility dynamics
        """
        print("\nStructural Break Analysis")
        print("=" * 50)
        
        # Define potential break dates
        break_dates = [
            '2014-11-17',  # Shanghai-Hong Kong Stock Connect
            '2016-12-05',  # Shenzhen-Hong Kong Stock Connect
            '2022-04-11'   # ETF Connect
        ]
        
        # Convert to datetime
        break_dates = [pd.to_datetime(date) for date in break_dates]
        
        for break_date in break_dates:
            print(f"\nTesting structural break at {break_date.strftime('%Y-%m-%d')}")
            
            # Create dummy variable for break
            self.analysis_data[f'dummy_{break_date.strftime("%Y%m%d")}'] = (
                self.analysis_data['date'] >= break_date
            ).astype(int)
            
            # Fit GARCH model with break dummy
            dummy_var = f'dummy_{break_date.strftime("%Y%m%d")}'
            
            try:
                model = arch_model(
                    self.analysis_data['returns'],
                    vol='GARCH',
                    p=1, q=1,
                    x=self.analysis_data[[dummy_var]],
                    dist='normal'
                )
                
                break_fit = model.fit(disp='off')
                
                print(f"GARCH Model with Break Dummy ({break_date.strftime('%Y-%m-%d')}):")
                print(break_fit.summary())
                
                # Store results
                self.results[f'garch_break_{break_date.strftime("%Y%m%d")}'] = break_fit
                
            except Exception as e:
                print(f"Error fitting model for break date {break_date}: {e}")
    
    def model_comparison(self):
        """
        Compare different GARCH model specifications
        """
        print("\nModel Comparison")
        print("=" * 50)
        
        models = {}
        comparison_data = []
        
        # Collect model results
        if 'garch_basic' in self.results:
            models['GARCH(1,1)'] = self.results['garch_basic']
        
        if 'gjr_garch' in self.results:
            models['GJR-GARCH'] = self.results['gjr_garch']
        
        if 'garch_exog' in self.results:
            models['GARCH with Southbound'] = self.results['garch_exog']
        
        # Compare models
        for name, model in models.items():
            comparison_data.append({
                'Model': name,
                'AIC': model.aic,
                'BIC': model.bic,
                'Log-Likelihood': model.loglikelihood,
                'Parameters': len(model.params)
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        print("\nModel Comparison:")
        print(comparison_df.to_string(index=False))
        
        # Plot volatility comparison
        self.plot_volatility_comparison()
        
        return comparison_df
    
    def plot_volatility_comparison(self):
        """
        Plot volatility comparison across models
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Returns
        axes[0, 0].plot(self.analysis_data['date'], self.analysis_data['returns'], 
                        'b-', alpha=0.7, linewidth=0.5)
        axes[0, 0].set_title('Returns')
        axes[0, 0].set_ylabel('Returns (%)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Southbound Flows
        axes[0, 1].plot(self.analysis_data['date'], self.analysis_data['southbound_flow'], 
                        'g-', linewidth=1)
        axes[0, 1].set_title('Southbound Capital Flows')
        axes[0, 1].set_ylabel('Flow Volume')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: GARCH Volatility
        if 'garch_basic' in self.results:
            axes[1, 0].plot(self.analysis_data['date'], self.analysis_data['garch_volatility'], 
                           'r-', linewidth=1, label='GARCH(1,1)')
        
        if 'gjr_garch' in self.results:
            axes[1, 0].plot(self.analysis_data['date'], self.analysis_data['gjr_volatility'], 
                           'b--', linewidth=1, label='GJR-GARCH')
        
        axes[1, 0].set_title('Conditional Volatility')
        axes[1, 0].set_ylabel('Volatility')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Volatility vs Southbound Flows
        axes[1, 1].scatter(self.analysis_data['southbound_lag1'], 
                           self.analysis_data['garch_volatility'], 
                           alpha=0.5, s=10)
        axes[1, 1].set_xlabel('Southbound Flows (lagged)')
        axes[1, 1].set_ylabel('GARCH Volatility')
        axes[1, 1].set_title('Volatility vs Southbound Flows')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def volatility_forecasting(self, forecast_horizon=30):
        """
        Forecast volatility using GARCH models
        """
        print(f"\nVolatility Forecasting (Horizon: {forecast_horizon} days)")
        print("=" * 50)
        
        # Use the best model for forecasting
        best_model = None
        best_aic = np.inf
        
        for name, model in self.results.items():
            if hasattr(model, 'aic') and model.aic < best_aic:
                best_aic = model.aic
                best_model = model
        
        if best_model is not None:
            print(f"Using best model: {best_model.__class__.__name__}")
            
            # Generate forecasts
            forecast = best_model.forecast(horizon=forecast_horizon)
            
            # Extract forecasted volatility
            forecasted_vol = forecast.variance.iloc[-1, :]
            
            print("\nForecasted Volatility:")
            print(forecasted_vol.head(10))
            
            # Plot forecast
            plt.figure(figsize=(12, 6))
            
            # Historical volatility
            plt.plot(self.analysis_data['date'][-100:], 
                    self.analysis_data['garch_volatility'][-100:], 
                    'b-', linewidth=1, label='Historical Volatility')
            
            # Forecasted volatility
            forecast_dates = pd.date_range(
                start=self.analysis_data['date'].iloc[-1] + pd.Timedelta(days=1),
                periods=forecast_horizon,
                freq='D'
            )
            
            plt.plot(forecast_dates, forecasted_vol, 'r--', linewidth=2, label='Forecasted Volatility')
            
            plt.title('Volatility Forecast')
            plt.xlabel('Date')
            plt.ylabel('Volatility')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
            
            return forecasted_vol
        
        return None
    
    def diagnostic_tests(self):
        """
        Perform diagnostic tests on GARCH models
        """
        print("\nDiagnostic Tests")
        print("=" * 50)
        
        for name, model in self.results.items():
            print(f"\nDiagnostics for {name}:")
            
            # Residual analysis
            residuals = model.resid
            standardized_residuals = model.resid / model.conditional_volatility
            
            # Normality test
            _, normality_pvalue = stats.normaltest(standardized_residuals)
            print(f"Normality test p-value: {normality_pvalue:.4f}")
            
            # ARCH test
            arch_stat, arch_pvalue = het_breuschpagan(residuals**2, 
                                                     sm.add_constant(np.arange(len(residuals))))
            print(f"ARCH test p-value: {arch_pvalue:.4f}")
            
            # Ljung-Box test for autocorrelation
            lb_stat, lb_pvalue = stats.acf(standardized_residuals, nlags=10, qstat=True)[2:]
            print(f"Ljung-Box test p-value: {lb_pvalue[-1]:.4f}")
    
    def run_complete_analysis(self):
        """
        Run complete GARCH volatility analysis
        """
        print("Phase 3: GARCH Volatility Analysis")
        print("=" * 50)
        
        # Prepare data
        self.data_preparation()
        
        # Stationarity tests
        self.stationarity_tests()
        
        # Fit models
        self.basic_garch_model()
        self.gjr_garch_model()
        self.garch_with_exogenous_variables()
        
        # Structural break analysis
        self.structural_break_analysis()
        
        # Model comparison
        comparison_df = self.model_comparison()
        
        # Volatility forecasting
        forecast = self.volatility_forecasting()
        
        # Diagnostic tests
        self.diagnostic_tests()
        
        print("\nGARCH volatility analysis completed!")
        return self.results

def create_sample_data():
    """
    Create sample data for demonstration
    """
    np.random.seed(42)
    
    # Create sample returns data
    dates = pd.date_range('2014-01-01', '2024-01-01', freq='D')
    
    # Generate returns with GARCH effects
    returns = []
    volatility = []
    current_vol = 0.02
    
    for i, date in enumerate(dates):
        # GARCH(1,1) process
        epsilon = np.random.normal(0, 1)
        returns.append(current_vol * epsilon)
        
        # Update volatility
        omega, alpha, beta = 0.0001, 0.1, 0.8
        current_vol = np.sqrt(omega + alpha * (current_vol * epsilon)**2 + beta * current_vol**2)
        volatility.append(current_vol)
    
    returns_data = pd.DataFrame({
        'date': dates,
        'returns': returns
    })
    
    # Create Southbound flows data
    southbound_data = []
    for date in dates:
        # Generate Southbound flows with trend and volatility
        trend = (date - pd.Timestamp('2014-01-01')).days / 365
        southbound_flow = 1000000 * (1 + 0.2 * trend) + np.random.normal(0, 200000)
        
        southbound_data.append({
            'date': date,
            'southbound_flow': southbound_flow
        })
    
    return returns_data, pd.DataFrame(southbound_data)

def main():
    """
    Main execution function
    """
    # Create sample data
    returns_data, southbound_flows = create_sample_data()
    
    # Initialize analysis
    garch_analysis = GARCHVolatilityAnalysis(returns_data, southbound_flows)
    
    # Run complete analysis
    results = garch_analysis.run_complete_analysis()
    
    return garch_analysis

if __name__ == "__main__":
    garch_analysis = main()