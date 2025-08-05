"""
VAR Analysis - Phase 4
Vector Autoregression models for analyzing cross-market spillovers and Southbound capital flow impact
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests, adfuller, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen
import warnings
warnings.filterwarnings('ignore')

class VARAnalysis:
    """
    Comprehensive VAR Analysis for cross-market spillovers and capital flow impact
    """
    
    def __init__(self, max_lags=10, ic='aic', trend='ct'):
        """
        Initialize VAR Analysis
        
        Parameters:
        -----------
        max_lags : int
            Maximum number of lags to consider
        ic : str
            Information criterion for lag selection ('aic', 'bic', 'fpe', 'hqic')
        trend : str
            Trend specification ('c', 'ct', 'ctt', 'nc')
        """
        self.max_lags = max_lags
        self.ic = ic
        self.trend = trend
        self.var_models = {}
        self.var_results = {}
        self.granger_results = {}
        self.irf_results = {}
        
    def prepare_var_data(self, hsi_returns, mainland_returns, southbound_flows, control_vars=None):
        """
        Prepare data for VAR analysis
        
        Parameters:
        -----------
        hsi_returns : pandas.Series
            HSI daily returns
        mainland_returns : pandas.Series
            Mainland market returns (Shanghai/Shenzhen)
        southbound_flows : pandas.DataFrame
            Southbound capital flow data
        control_vars : pandas.DataFrame, optional
            Control variables (VIX, exchange rates, etc.)
            
        Returns:
        --------
        pandas.DataFrame
            Prepared VAR dataset
        """
        # Create base dataset
        var_data = pd.DataFrame({
            'hsi_returns': hsi_returns,
            'mainland_returns': mainland_returns
        })
        
        # Add Southbound flows
        if 'Net_Flow' in southbound_flows.columns:
            # Convert to returns/changes
            var_data['southbound_flow'] = southbound_flows['Net_Flow']
            var_data['southbound_flow_change'] = var_data['southbound_flow'].pct_change()
            
            # Use standardized flow changes
            flow_std = var_data['southbound_flow_change'].std()
            var_data['southbound_flow_std'] = var_data['southbound_flow_change'] / flow_std
        
        # Add control variables
        if control_vars is not None:
            if 'vix' in control_vars.columns:
                var_data['vix_change'] = control_vars['vix'].pct_change()
            if 'usd_hkd' in control_vars.columns:
                var_data['exchange_rate_change'] = control_vars['usd_hkd'].pct_change()
        
        # Remove missing values
        var_data = var_data.dropna()
        
        print(f"VAR dataset prepared:")
        print(f"  Shape: {var_data.shape}")
        print(f"  Date range: {var_data.index.min()} to {var_data.index.max()}")
        print(f"  Variables: {list(var_data.columns)}")
        
        return var_data
    
    def test_stationarity(self, data):
        """
        Test stationarity of all variables using ADF and KPSS tests
        
        Parameters:
        -----------
        data : pandas.DataFrame
            VAR dataset
            
        Returns:
        --------
        dict
            Stationarity test results
        """
        print("\nTesting Stationarity of Variables...")
        print("="*50)
        
        stationarity_results = {}
        
        for column in data.columns:
            series = data[column].dropna()
            
            # ADF test
            adf_result = adfuller(series, autolag='AIC')
            
            # KPSS test
            kpss_result = kpss(series, regression='c')
            
            stationarity_results[column] = {
                'adf_statistic': adf_result[0],
                'adf_pvalue': adf_result[1],
                'adf_critical_values': adf_result[4],
                'kpss_statistic': kpss_result[0],
                'kpss_pvalue': kpss_result[1],
                'kpss_critical_values': kpss_result[3],
                'is_stationary_adf': adf_result[1] < 0.05,
                'is_stationary_kpss': kpss_result[1] > 0.05
            }
            
            # Combined interpretation
            adf_stationary = adf_result[1] < 0.05
            kpss_stationary = kpss_result[1] > 0.05
            
            if adf_stationary and kpss_stationary:
                conclusion = "✓ Stationary"
            elif not adf_stationary and not kpss_stationary:
                conclusion = "✗ Non-stationary"
            else:
                conclusion = "? Inconclusive"
            
            stationarity_results[column]['conclusion'] = conclusion
            
            print(f"{column}:")
            print(f"  ADF: {adf_result[0]:.4f} (p={adf_result[1]:.4f}) - {'Stationary' if adf_stationary else 'Non-stationary'}")
            print(f"  KPSS: {kpss_result[0]:.4f} (p={kpss_result[1]:.4f}) - {'Stationary' if kpss_stationary else 'Non-stationary'}")
            print(f"  Conclusion: {conclusion}")
            print()
        
        return stationarity_results
    
    def select_optimal_lags(self, data):
        """
        Select optimal lag length using information criteria
        
        Parameters:
        -----------
        data : pandas.DataFrame
            VAR dataset
            
        Returns:
        --------
        dict
            Lag selection results
        """
        print(f"Selecting optimal lag length (max_lags={self.max_lags})...")
        
        # Fit VAR with different lag lengths
        model = VAR(data)
        lag_order_results = model.select_order(maxlags=self.max_lags, trend=self.trend)
        
        selected_lags = {
            'aic': lag_order_results.selected_orders['aic'],
            'bic': lag_order_results.selected_orders['bic'],
            'fpe': lag_order_results.selected_orders['fpe'],
            'hqic': lag_order_results.selected_orders['hqic']
        }
        
        optimal_lag = selected_lags[self.ic]
        
        print(f"Lag selection results:")
        for criterion, lag in selected_lags.items():
            print(f"  {criterion.upper()}: {lag}")
        
        print(f"Selected lag order ({self.ic.upper()}): {optimal_lag}")
        
        return {
            'selected_lags': selected_lags,
            'optimal_lag': optimal_lag,
            'lag_order_results': lag_order_results
        }
    
    def fit_var_model(self, data, lags=None, model_name='base_var'):
        """
        Fit VAR model
        
        Parameters:
        -----------
        data : pandas.DataFrame
            VAR dataset
        lags : int, optional
            Number of lags (if None, will be selected automatically)
        model_name : str
            Name for the model
            
        Returns:
        --------
        statsmodels VAR results
        """
        print(f"\nFitting VAR model: {model_name}")
        
        # Select lags if not provided
        if lags is None:
            lag_selection = self.select_optimal_lags(data)
            lags = lag_selection['optimal_lag']
        
        # Fit VAR model
        model = VAR(data)
        var_result = model.fit(lags, trend=self.trend)
        
        # Store results
        self.var_models[model_name] = model
        self.var_results[model_name] = var_result
        
        print(f"  ✓ VAR({lags}) model fitted successfully")
        print(f"  Log-likelihood: {var_result.llf:.4f}")
        print(f"  AIC: {var_result.aic:.4f}")
        print(f"  BIC: {var_result.bic:.4f}")
        
        # Model diagnostics
        print(f"  Residual autocorrelation test (Portmanteau):")
        portmanteau_test = var_result.test_whiteness(nlags=10)
        print(f"    Test statistic: {portmanteau_test.test_statistic:.4f}")
        print(f"    P-value: {portmanteau_test.pvalue:.4f}")
        
        return var_result
    
    def test_granger_causality(self, data, max_lag=8):
        """
        Test Granger causality between variables
        
        Parameters:
        -----------
        data : pandas.DataFrame
            VAR dataset
        max_lag : int
            Maximum lag for Granger causality test
            
        Returns:
        --------
        dict
            Granger causality test results
        """
        print(f"\nTesting Granger Causality (max_lag={max_lag})...")
        print("="*50)
        
        granger_results = {}
        variables = data.columns.tolist()
        
        for i, var1 in enumerate(variables):
            for j, var2 in enumerate(variables):
                if i != j:  # Don't test variable against itself
                    test_data = data[[var2, var1]]  # var2 is dependent, var1 is independent
                    
                    try:
                        gc_test = grangercausalitytests(test_data, maxlag=max_lag, verbose=False)
                        
                        # Extract results for different lags
                        lag_results = {}
                        for lag in range(1, max_lag + 1):
                            if lag in gc_test:
                                test_stats = gc_test[lag][0]  # F-test, chi2 test, likelihood ratio, params F-test
                                f_stat = test_stats['ssr_ftest'][0]
                                f_pvalue = test_stats['ssr_ftest'][1]
                                
                                lag_results[lag] = {
                                    'f_statistic': f_stat,
                                    'f_pvalue': f_pvalue,
                                    'significant': f_pvalue < 0.05
                                }
                        
                        # Find the lag with minimum p-value
                        if lag_results:
                            best_lag = min(lag_results.keys(), key=lambda x: lag_results[x]['f_pvalue'])
                            granger_results[f"{var1}_causes_{var2}"] = {
                                'lag_results': lag_results,
                                'best_lag': best_lag,
                                'best_f_stat': lag_results[best_lag]['f_statistic'],
                                'best_pvalue': lag_results[best_lag]['f_pvalue'],
                                'significant': lag_results[best_lag]['significant']
                            }
                            
                            # Print results
                            significance = "✓" if lag_results[best_lag]['significant'] else "✗"
                            print(f"{var1} → {var2}: F={lag_results[best_lag]['f_statistic']:.4f} "
                                  f"(p={lag_results[best_lag]['f_pvalue']:.4f}, lag={best_lag}) {significance}")
                    
                    except Exception as e:
                        print(f"Error testing {var1} → {var2}: {str(e)}")
        
        self.granger_results = granger_results
        return granger_results
    
    def compute_impulse_responses(self, var_result, periods=20, model_name='base_var'):
        """
        Compute impulse response functions
        
        Parameters:
        -----------
        var_result : statsmodels VAR results
            Fitted VAR model results
        periods : int
            Number of periods for IRF
        model_name : str
            Name of the model
            
        Returns:
        --------
        dict
            Impulse response results
        """
        print(f"\nComputing Impulse Response Functions ({periods} periods)...")
        
        # Compute IRFs
        irf = var_result.irf(periods)
        
        # Store results
        irf_results = {
            'irf': irf,
            'periods': periods,
            'variable_names': var_result.names,
            'irf_array': irf.irfs,  # periods x nvars x nvars array
            'lower_bounds': irf.cum_effect_cov(),  # Cumulative effects
            'upper_bounds': irf.cum_effect_cov()
        }
        
        self.irf_results[model_name] = irf_results
        
        print(f"  ✓ IRFs computed for {len(var_result.names)} variables")
        
        return irf_results
    
    def forecast_var(self, var_result, steps=30):
        """
        Generate VAR forecasts
        
        Parameters:
        -----------
        var_result : statsmodels VAR results
            Fitted VAR model results
        steps : int
            Number of steps to forecast
            
        Returns:
        --------
        pandas.DataFrame
            VAR forecasts
        """
        print(f"\nGenerating {steps}-step VAR forecasts...")
        
        # Generate forecasts
        forecast = var_result.forecast(var_result.y, steps)
        
        # Create forecast DataFrame
        forecast_df = pd.DataFrame(
            forecast,
            columns=var_result.names,
            index=pd.date_range(
                start=var_result.data.dates[-1] + pd.Timedelta(days=1),
                periods=steps,
                freq='D'
            )
        )
        
        print(f"  ✓ Forecasts generated for {len(var_result.names)} variables")
        print(f"  Forecast period: {forecast_df.index[0]} to {forecast_df.index[-1]}")
        
        return forecast_df
    
    def run_comprehensive_var_analysis(self, data):
        """
        Run comprehensive VAR analysis
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared VAR dataset
            
        Returns:
        --------
        dict
            Complete VAR analysis results
        """
        print("Running Comprehensive VAR Analysis...")
        print("="*50)
        
        # Step 1: Test stationarity
        stationarity_results = self.test_stationarity(data)
        
        # Step 2: Select optimal lags and fit base model
        var_result = self.fit_var_model(data, model_name='comprehensive_var')
        
        # Step 3: Test Granger causality
        granger_results = self.test_granger_causality(data)
        
        # Step 4: Compute impulse responses
        irf_results = self.compute_impulse_responses(var_result, model_name='comprehensive_var')
        
        # Step 5: Generate forecasts
        forecasts = self.forecast_var(var_result)
        
        # Compile comprehensive results
        comprehensive_results = {
            'stationarity': stationarity_results,
            'var_model': var_result,
            'granger_causality': granger_results,
            'impulse_responses': irf_results,
            'forecasts': forecasts,
            'model_diagnostics': {
                'aic': var_result.aic,
                'bic': var_result.bic,
                'log_likelihood': var_result.llf,
                'lags': var_result.k_ar
            }
        }
        
        return comprehensive_results
    
    def plot_var_analysis(self, var_result, data, save_path=None):
        """
        Create comprehensive VAR analysis plots
        
        Parameters:
        -----------
        var_result : statsmodels VAR results
            Fitted VAR model results
        data : pandas.DataFrame
            Original data
        save_path : str, optional
            Path to save the plots
        """
        print("\nCreating VAR analysis plots...")
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('VAR Analysis: Cross-Market Spillovers and Capital Flows', 
                     fontsize=16, fontweight='bold')
        
        # Plot 1: Original Time Series
        for i, var in enumerate(data.columns):
            axes[0, 0].plot(data.index, data[var], label=var, linewidth=1, alpha=0.8)
        axes[0, 0].set_title('Original Time Series')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Residuals
        residuals = var_result.resid
        for i, var in enumerate(residuals.columns):
            axes[0, 1].plot(residuals.index, residuals[var], label=f'{var} residuals', 
                           linewidth=0.8, alpha=0.7)
        axes[0, 1].set_title('VAR Model Residuals')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Granger Causality Heatmap
        if self.granger_results:
            # Create causality matrix
            variables = data.columns.tolist()
            causality_matrix = np.zeros((len(variables), len(variables)))
            
            for i, var1 in enumerate(variables):
                for j, var2 in enumerate(variables):
                    key = f"{var1}_causes_{var2}"
                    if key in self.granger_results:
                        causality_matrix[i, j] = -np.log10(self.granger_results[key]['best_pvalue'] + 1e-10)
            
            im = axes[0, 2].imshow(causality_matrix, cmap='Reds', aspect='auto')
            axes[0, 2].set_xticks(range(len(variables)))
            axes[0, 2].set_yticks(range(len(variables)))
            axes[0, 2].set_xticklabels(variables, rotation=45)
            axes[0, 2].set_yticklabels(variables)
            axes[0, 2].set_title('Granger Causality (-log10 p-values)')
            plt.colorbar(im, ax=axes[0, 2])
        
        # Plot 4: Impulse Response Functions
        if 'comprehensive_var' in self.irf_results:
            irf = self.irf_results['comprehensive_var']['irf']
            
            # Plot IRF of first variable to shock in southbound flows (if available)
            if 'southbound_flow_std' in data.columns and 'hsi_returns' in data.columns:
                shock_var = 'southbound_flow_std'
                response_var = 'hsi_returns'
                
                try:
                    shock_idx = data.columns.get_loc(shock_var)
                    response_idx = data.columns.get_loc(response_var)
                    
                    irf_values = irf.irfs[:, response_idx, shock_idx]
                    periods = range(len(irf_values))
                    
                    axes[1, 0].plot(periods, irf_values, 'b-', linewidth=2)
                    axes[1, 0].axhline(y=0, color='red', linestyle='--', alpha=0.5)
                    axes[1, 0].set_title(f'IRF: {response_var} → {shock_var}')
                    axes[1, 0].set_xlabel('Periods')
                    axes[1, 0].set_ylabel('Response')
                    axes[1, 0].grid(True, alpha=0.3)
                except:
                    axes[1, 0].text(0.5, 0.5, 'IRF plot not available', 
                                   ha='center', va='center', transform=axes[1, 0].transAxes)
        
        # Plot 5: Forecast Error Variance Decomposition
        if 'comprehensive_var' in self.irf_results:
            try:
                fevd = var_result.fevd(20)  # 20-period FEVD
                
                # Plot FEVD for first variable
                if len(data.columns) > 0:
                    fevd_data = fevd.decomp[0]  # First variable's decomposition
                    bottom = np.zeros(fevd_data.shape[0])
                    
                    for i, var in enumerate(data.columns):
                        axes[1, 1].bar(range(fevd_data.shape[0]), fevd_data[:, i], 
                                      bottom=bottom, label=var, alpha=0.8)
                        bottom += fevd_data[:, i]
                    
                    axes[1, 1].set_title(f'FEVD: {data.columns[0]}')
                    axes[1, 1].set_xlabel('Periods')
                    axes[1, 1].set_ylabel('Proportion')
                    axes[1, 1].legend()
            except:
                axes[1, 1].text(0.5, 0.5, 'FEVD plot not available', 
                               ha='center', va='center', transform=axes[1, 1].transAxes)
        
        # Plot 6: Model Diagnostics (Residual ACF)
        try:
            # Plot ACF of residuals for first variable
            if len(residuals.columns) > 0:
                first_var_residuals = residuals.iloc[:, 0]
                
                # Simple autocorrelation calculation
                max_lag = min(20, len(first_var_residuals) // 4)
                autocorrs = [first_var_residuals.autocorr(lag) for lag in range(1, max_lag + 1)]
                
                axes[1, 2].bar(range(1, max_lag + 1), autocorrs, alpha=0.7)
                axes[1, 2].axhline(y=0, color='black', linestyle='-', alpha=0.3)
                axes[1, 2].axhline(y=0.05, color='red', linestyle='--', alpha=0.5)
                axes[1, 2].axhline(y=-0.05, color='red', linestyle='--', alpha=0.5)
                axes[1, 2].set_title(f'Residual ACF: {residuals.columns[0]}')
                axes[1, 2].set_xlabel('Lag')
                axes[1, 2].set_ylabel('Autocorrelation')
                axes[1, 2].grid(True, alpha=0.3)
        except:
            axes[1, 2].text(0.5, 0.5, 'ACF plot not available', 
                           ha='center', va='center', transform=axes[1, 2].transAxes)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"VAR analysis plots saved to {save_path}")
        
        plt.show()
    
    def generate_var_summary_report(self, comprehensive_results):
        """
        Generate comprehensive VAR analysis summary report
        
        Parameters:
        -----------
        comprehensive_results : dict
            Results from comprehensive VAR analysis
            
        Returns:
        --------
        dict
            Summary report
        """
        print("\n" + "="*60)
        print("VAR ANALYSIS - SUMMARY REPORT")
        print("="*60)
        
        var_result = comprehensive_results['var_model']
        
        # Model summary
        print(f"Model Specification:")
        print(f"  VAR({var_result.k_ar}) with {len(var_result.names)} variables")
        print(f"  Sample size: {var_result.nobs}")
        print(f"  Variables: {', '.join(var_result.names)}")
        
        # Model fit
        print(f"\nModel Fit:")
        print(f"  Log-likelihood: {var_result.llf:.4f}")
        print(f"  AIC: {var_result.aic:.4f}")
        print(f"  BIC: {var_result.bic:.4f}")
        
        # Stationarity results
        print(f"\nStationarity Tests:")
        stationarity = comprehensive_results['stationarity']
        for var, results in stationarity.items():
            print(f"  {var}: {results['conclusion']}")
        
        # Granger causality summary
        print(f"\nGranger Causality Results:")
        granger = comprehensive_results['granger_causality']
        significant_relationships = []
        
        for relationship, results in granger.items():
            if results['significant']:
                significant_relationships.append(relationship)
                print(f"  ✓ {relationship}: F={results['best_f_stat']:.3f} "
                      f"(p={results['best_pvalue']:.4f})")
        
        if not significant_relationships:
            print("  No significant Granger causal relationships detected")
        
        # Key findings
        print(f"\nKey Findings:")
        
        # Check for Southbound flow impact
        southbound_impact = any('southbound' in rel for rel in significant_relationships)
        if southbound_impact:
            print(f"  ✓ Southbound capital flows show significant Granger causal relationships")
        else:
            print(f"  ✗ No significant Granger causal impact from Southbound flows detected")
        
        # Check for cross-market spillovers
        cross_market_spillovers = any(('hsi' in rel and 'mainland' in rel) or 
                                    ('mainland' in rel and 'hsi' in rel) 
                                    for rel in significant_relationships)
        if cross_market_spillovers:
            print(f"  ✓ Cross-market spillovers between Hong Kong and Mainland markets detected")
        else:
            print(f"  ✗ No significant cross-market spillovers detected")
        
        summary_report = {
            'model_specification': {
                'lags': var_result.k_ar,
                'variables': var_result.names,
                'sample_size': var_result.nobs
            },
            'model_fit': {
                'log_likelihood': var_result.llf,
                'aic': var_result.aic,
                'bic': var_result.bic
            },
            'stationarity_summary': stationarity,
            'granger_causality_summary': {
                'total_relationships_tested': len(granger),
                'significant_relationships': significant_relationships,
                'southbound_impact': southbound_impact,
                'cross_market_spillovers': cross_market_spillovers
            },
            'forecasts': comprehensive_results['forecasts']
        }
        
        return summary_report