"""
Phase 4: VAR Analysis
Analyzes cross-market return and volatility transmission using VAR models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.vector_ar.irf import IRAnalysis
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

class VARAnalysis:
    """
    Comprehensive VAR analysis for cross-market transmission effects
    """
    
    def __init__(self, hsi_returns, mainland_returns, southbound_flows, hsi_volatility):
        """
        Initialize VAR analysis
        
        Parameters:
        -----------
        hsi_returns : pd.DataFrame
            HSI returns data with columns: ['date', 'returns']
        mainland_returns : pd.DataFrame
            Mainland market returns data
        southbound_flows : pd.DataFrame
            Southbound capital flow data
        hsi_volatility : pd.DataFrame
            HSI volatility data
        """
        self.hsi_returns = hsi_returns
        self.mainland_returns = mainland_returns
        self.southbound_flows = southbound_flows
        self.hsi_volatility = hsi_volatility
        self.results = {}
        
    def data_preparation(self):
        """
        Prepare data for VAR analysis
        """
        # Merge all datasets
        self.analysis_data = self.hsi_returns.merge(
            self.mainland_returns, on='date', suffixes=('_hsi', '_mainland')
        ).merge(
            self.southbound_flows, on='date', how='left'
        ).merge(
            self.hsi_volatility, on='date', how='left'
        ).dropna()
        
        # Create variables for VAR
        self.analysis_data['hsi_returns'] = self.analysis_data['returns_hsi'] * 100
        self.analysis_data['mainland_returns'] = self.analysis_data['returns_mainland'] * 100
        self.analysis_data['southbound_flows'] = self.analysis_data['southbound_flow']
        self.analysis_data['hsi_volatility'] = self.analysis_data['volatility']
        
        # Create lagged variables
        for lag in range(1, 6):
            self.analysis_data[f'southbound_lag{lag}'] = self.analysis_data['southbound_flows'].shift(lag)
            self.analysis_data[f'volatility_lag{lag}'] = self.analysis_data['hsi_volatility'].shift(lag)
        
        # Remove missing values
        self.analysis_data = self.analysis_data.dropna()
        
        print(f"Data prepared: {len(self.analysis_data)} observations")
        return self.analysis_data
    
    def stationarity_tests(self):
        """
        Test for stationarity of all variables
        """
        print("\nStationarity Tests")
        print("=" * 50)
        
        variables = ['hsi_returns', 'mainland_returns', 'southbound_flows', 'hsi_volatility']
        
        for var in variables:
            # ADF test
            adf_stat, adf_pvalue, _, _, _, _ = adfuller(self.analysis_data[var])
            
            print(f"\n{var.upper()} ADF Test:")
            print(f"ADF Statistic: {adf_stat:.4f}")
            print(f"P-value: {adf_pvalue:.4f}")
            print(f"Stationary: {'Yes' if adf_pvalue < 0.05 else 'No'}")
    
    def var_model_selection(self):
        """
        Select optimal lag order for VAR model
        """
        print("\nVAR Model Selection")
        print("=" * 50)
        
        # Prepare variables for VAR
        var_vars = ['hsi_returns', 'mainland_returns', 'southbound_flows', 'hsi_volatility']
        var_data = self.analysis_data[var_vars]
        
        # Fit VAR model with different lag orders
        max_lags = 12
        aic_values = []
        bic_values = []
        hqic_values = []
        
        for lag in range(1, max_lags + 1):
            try:
                model = VAR(var_data)
                results = model.fit(lag)
                
                aic_values.append(results.aic)
                bic_values.append(results.bic)
                hqic_values.append(results.hqic)
                
                print(f"Lag {lag}: AIC = {results.aic:.4f}, BIC = {results.bic:.4f}, HQIC = {results.hqic:.4f}")
                
            except Exception as e:
                print(f"Error fitting VAR({lag}): {e}")
                aic_values.append(np.inf)
                bic_values.append(np.inf)
                hqic_values.append(np.inf)
        
        # Find optimal lag order
        optimal_aic = np.argmin(aic_values) + 1
        optimal_bic = np.argmin(bic_values) + 1
        optimal_hqic = np.argmin(hqic_values) + 1
        
        print(f"\nOptimal lag order:")
        print(f"AIC: {optimal_aic}")
        print(f"BIC: {optimal_bic}")
        print(f"HQIC: {optimal_hqic}")
        
        # Use BIC for model selection (more conservative)
        self.optimal_lag = optimal_bic
        
        return self.optimal_lag
    
    def fit_var_model(self):
        """
        Fit VAR model with optimal lag order
        """
        print(f"\nFitting VAR({self.optimal_lag}) Model")
        print("=" * 50)
        
        # Prepare variables for VAR
        var_vars = ['hsi_returns', 'mainland_returns', 'southbound_flows', 'hsi_volatility']
        var_data = self.analysis_data[var_vars]
        
        # Fit VAR model
        model = VAR(var_data)
        var_results = model.fit(self.optimal_lag)
        
        print("VAR Model Summary:")
        print(var_results.summary())
        
        # Store results
        self.results['var_model'] = var_results
        
        return var_results
    
    def granger_causality_tests(self):
        """
        Perform Granger causality tests
        """
        print("\nGranger Causality Tests")
        print("=" * 50)
        
        # Define variable pairs for causality testing
        causality_pairs = [
            ('southbound_flows', 'hsi_returns'),
            ('hsi_returns', 'southbound_flows'),
            ('southbound_flows', 'hsi_volatility'),
            ('hsi_volatility', 'southbound_flows'),
            ('mainland_returns', 'hsi_returns'),
            ('hsi_returns', 'mainland_returns'),
            ('mainland_returns', 'southbound_flows'),
            ('southbound_flows', 'mainland_returns')
        ]
        
        causality_results = {}
        
        for cause_var, effect_var in causality_pairs:
            print(f"\nGranger Causality: {cause_var} → {effect_var}")
            
            # Prepare data for causality test
            test_data = self.analysis_data[[cause_var, effect_var]].dropna()
            
            if len(test_data) > 50:  # Minimum observations required
                try:
                    # Perform Granger causality test
                    gc_result = grangercausalitytests(test_data, maxlag=5, verbose=False)
                    
                    # Extract p-values for different lag orders
                    p_values = [gc_result[lag][0]['ssr_chi2test'][1] for lag in range(1, 6)]
                    
                    print(f"P-values for lags 1-5: {[f'{p:.4f}' for p in p_values]}")
                    
                    # Test if any lag shows significant causality
                    min_p_value = min(p_values)
                    significant = min_p_value < 0.05
                    
                    print(f"Minimum p-value: {min_p_value:.4f}")
                    print(f"Significant causality: {'Yes' if significant else 'No'}")
                    
                    causality_results[f"{cause_var}_to_{effect_var}"] = {
                        'p_values': p_values,
                        'min_p_value': min_p_value,
                        'significant': significant
                    }
                    
                except Exception as e:
                    print(f"Error in causality test: {e}")
        
        self.results['granger_causality'] = causality_results
        return causality_results
    
    def impulse_response_analysis(self, periods=20):
        """
        Generate and analyze impulse response functions
        """
        print(f"\nImpulse Response Analysis (Periods: {periods})")
        print("=" * 50)
        
        if 'var_model' not in self.results:
            print("VAR model not fitted yet. Please run fit_var_model() first.")
            return None
        
        var_results = self.results['var_model']
        
        # Generate impulse response functions
        irf = var_results.irf(periods=periods)
        
        # Plot impulse response functions
        self.plot_impulse_responses(irf)
        
        # Store results
        self.results['impulse_response'] = irf
        
        return irf
    
    def plot_impulse_responses(self, irf):
        """
        Plot impulse response functions
        """
        # Get variable names
        var_names = irf.model.names
        
        # Create subplots for each shock
        n_vars = len(var_names)
        fig, axes = plt.subplots(n_vars, n_vars, figsize=(15, 12))
        
        for i, shock_var in enumerate(var_names):
            for j, response_var in enumerate(var_names):
                ax = axes[i, j]
                
                # Plot impulse response
                response = irf.irfs[i, j, :]
                periods = range(len(response))
                
                ax.plot(periods, response, 'b-', linewidth=2)
                ax.axhline(y=0, color='red', linestyle='--', alpha=0.7)
                ax.set_title(f'{shock_var} → {response_var}')
                ax.grid(True, alpha=0.3)
                
                # Add confidence intervals if available
                if hasattr(irf, 'conf_int'):
                    conf_int = irf.conf_int[i, j, :, :]
                    ax.fill_between(periods, conf_int[:, 0], conf_int[:, 1], 
                                  alpha=0.3, color='blue')
        
        plt.tight_layout()
        plt.show()
    
    def variance_decomposition(self):
        """
        Perform variance decomposition analysis
        """
        print("\nVariance Decomposition Analysis")
        print("=" * 50)
        
        if 'var_model' not in self.results:
            print("VAR model not fitted yet. Please run fit_var_model() first.")
            return None
        
        var_results = self.results['var_model']
        
        # Generate variance decomposition
        vd = var_results.fevd()
        
        # Plot variance decomposition
        self.plot_variance_decomposition(vd)
        
        # Store results
        self.results['variance_decomposition'] = vd
        
        return vd
    
    def plot_variance_decomposition(self, vd):
        """
        Plot variance decomposition
        """
        var_names = vd.model.names
        n_vars = len(var_names)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for i, var in enumerate(var_names):
            ax = axes[i]
            
            # Get variance decomposition for this variable
            var_decomp = vd.decomp[i, :, :]
            periods = range(var_decomp.shape[0])
            
            # Plot stacked area chart
            for j, shock_var in enumerate(var_names):
                ax.plot(periods, var_decomp[:, j], label=shock_var, linewidth=2)
            
            ax.set_title(f'Variance Decomposition: {var}')
            ax.set_xlabel('Periods')
            ax.set_ylabel('Proportion of Variance')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def forecast_error_variance_decomposition(self, periods=20):
        """
        Calculate forecast error variance decomposition
        """
        print(f"\nForecast Error Variance Decomposition (Periods: {periods})")
        print("=" * 50)
        
        if 'var_model' not in self.results:
            print("VAR model not fitted yet. Please run fit_var_model() first.")
            return None
        
        var_results = self.results['var_model']
        
        # Calculate FEVD
        fevd = var_results.fevd(periods=periods)
        
        # Print results
        var_names = fevd.model.names
        print("\nForecast Error Variance Decomposition:")
        print("=" * 50)
        
        for i, var in enumerate(var_names):
            print(f"\n{var}:")
            var_decomp = fevd.decomp[i, :, :]
            
            for j, shock_var in enumerate(var_names):
                final_contribution = var_decomp[-1, j]
                print(f"  {shock_var}: {final_contribution:.4f}")
        
        # Store results
        self.results['fevd'] = fevd
        
        return fevd
    
    def structural_break_analysis(self):
        """
        Test for structural breaks in VAR relationships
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
        
        var_vars = ['hsi_returns', 'mainland_returns', 'southbound_flows', 'hsi_volatility']
        
        for break_date in break_dates:
            print(f"\nTesting structural break at {break_date.strftime('%Y-%m-%d')}")
            
            # Split data
            pre_break = self.analysis_data[self.analysis_data['date'] < break_date]
            post_break = self.analysis_data[self.analysis_data['date'] >= break_date]
            
            if len(pre_break) > 100 and len(post_break) > 100:
                # Fit VAR models for each period
                try:
                    # Pre-break VAR
                    pre_var_data = pre_break[var_vars]
                    pre_model = VAR(pre_var_data)
                    pre_results = pre_model.fit(self.optimal_lag)
                    
                    # Post-break VAR
                    post_var_data = post_break[var_vars]
                    post_model = VAR(post_var_data)
                    post_results = post_model.fit(self.optimal_lag)
                    
                    # Compare model fit
                    print(f"Pre-break AIC: {pre_results.aic:.4f}")
                    print(f"Post-break AIC: {post_results.aic:.4f}")
                    
                    # Store results
                    self.results[f'pre_break_{break_date.strftime("%Y%m%d")}'] = pre_results
                    self.results[f'post_break_{break_date.strftime("%Y%m%d")}'] = post_results
                    
                except Exception as e:
                    print(f"Error in structural break analysis: {e}")
    
    def run_complete_analysis(self):
        """
        Run complete VAR analysis
        """
        print("Phase 4: VAR Analysis")
        print("=" * 50)
        
        # Prepare data
        self.data_preparation()
        
        # Stationarity tests
        self.stationarity_tests()
        
        # Model selection
        self.var_model_selection()
        
        # Fit VAR model
        var_results = self.fit_var_model()
        
        # Granger causality tests
        causality_results = self.granger_causality_tests()
        
        # Impulse response analysis
        irf_results = self.impulse_response_analysis()
        
        # Variance decomposition
        vd_results = self.variance_decomposition()
        
        # Forecast error variance decomposition
        fevd_results = self.forecast_error_variance_decomposition()
        
        # Structural break analysis
        self.structural_break_analysis()
        
        print("\nVAR analysis completed!")
        return self.results

def create_sample_data():
    """
    Create sample data for demonstration
    """
    np.random.seed(42)
    
    # Create sample data
    dates = pd.date_range('2014-01-01', '2024-01-01', freq='D')
    
    # Generate correlated returns
    n_obs = len(dates)
    
    # Generate correlated time series
    correlation_matrix = np.array([
        [1.0, 0.6, 0.3, 0.4],  # HSI returns
        [0.6, 1.0, 0.2, 0.3],  # Mainland returns
        [0.3, 0.2, 1.0, 0.5],  # Southbound flows
        [0.4, 0.3, 0.5, 1.0]   # HSI volatility
    ])
    
    # Generate correlated random variables
    random_data = np.random.multivariate_normal(
        mean=[0, 0, 0, 0],
        cov=correlation_matrix,
        size=n_obs
    )
    
    # Add trends and volatility clustering
    trend = np.arange(n_obs) / n_obs
    
    hsi_returns = 0.0005 + 0.1 * random_data[:, 0] + 0.05 * trend
    mainland_returns = 0.0003 + 0.1 * random_data[:, 1] + 0.03 * trend
    southbound_flows = 1000000 * (1 + 0.2 * trend) + 200000 * random_data[:, 2]
    hsi_volatility = 0.02 + 0.01 * random_data[:, 3] + 0.005 * trend
    
    # Create DataFrames
    hsi_returns_data = pd.DataFrame({
        'date': dates,
        'returns': hsi_returns
    })
    
    mainland_returns_data = pd.DataFrame({
        'date': dates,
        'returns': mainland_returns
    })
    
    southbound_flows_data = pd.DataFrame({
        'date': dates,
        'southbound_flow': southbound_flows
    })
    
    hsi_volatility_data = pd.DataFrame({
        'date': dates,
        'volatility': hsi_volatility
    })
    
    return (hsi_returns_data, mainland_returns_data, 
            southbound_flows_data, hsi_volatility_data)

def main():
    """
    Main execution function
    """
    # Create sample data
    hsi_returns, mainland_returns, southbound_flows, hsi_volatility = create_sample_data()
    
    # Initialize analysis
    var_analysis = VARAnalysis(hsi_returns, mainland_returns, southbound_flows, hsi_volatility)
    
    # Run complete analysis
    results = var_analysis.run_complete_analysis()
    
    return var_analysis

if __name__ == "__main__":
    var_analysis = main()