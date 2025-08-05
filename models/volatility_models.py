"""
Volatility Models - Phase 3
GARCH, GJR-GARCH, and Hybrid Models for analyzing Southbound capital flow impact on volatility
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from arch import arch_model
from arch.univariate import GARCH, GJR, EGARCH, ConstantMean, ZeroMean
import warnings
warnings.filterwarnings('ignore')

class VolatilityModels:
    """
    Comprehensive volatility modeling class for analyzing impact of Southbound capital flows
    """
    
    def __init__(self):
        """
        Initialize Volatility Models
        """
        self.models = {}
        self.results = {}
        self.forecasts = {}
        
    def prepare_volatility_data(self, returns_data, southbound_flows, control_vars=None):
        """
        Prepare data for volatility modeling
        
        Parameters:
        -----------
        returns_data : pandas.Series
            Daily returns data
        southbound_flows : pandas.DataFrame
            Southbound capital flow data
        control_vars : pandas.DataFrame, optional
            Control variables
            
        Returns:
        --------
        pandas.DataFrame
            Prepared dataset for volatility modeling
        """
        # Align all data on common dates
        data = pd.DataFrame({
            'returns': returns_data,
            'returns_pct': returns_data * 100  # Convert to percentage for GARCH
        })
        
        # Add Southbound flow variables
        if 'Net_Flow' in southbound_flows.columns:
            data['southbound_flow'] = southbound_flows['Net_Flow']
            data['southbound_flow_lag1'] = southbound_flows['Net_Flow'].shift(1)
            data['southbound_flow_lag2'] = southbound_flows['Net_Flow'].shift(2)
            
            # Standardize flows
            data['southbound_flow_std'] = (data['southbound_flow'] - data['southbound_flow'].mean()) / data['southbound_flow'].std()
            data['southbound_flow_lag1_std'] = (data['southbound_flow_lag1'] - data['southbound_flow_lag1'].mean()) / data['southbound_flow_lag1'].std()
        
        # Add Turnover if available
        if 'Turnover' in southbound_flows.columns:
            data['turnover'] = southbound_flows['Turnover']
            data['turnover_std'] = (data['turnover'] - data['turnover'].mean()) / data['turnover'].std()
        
        # Add control variables
        if control_vars is not None:
            for col in control_vars.columns:
                if col in ['vix', 'vix_change']:
                    data[col] = control_vars[col]
                    data[f'{col}_std'] = (data[col] - data[col].mean()) / data[col].std()
        
        # Calculate realized volatility
        data['realized_vol'] = data['returns'].rolling(window=5).std() * np.sqrt(252)
        
        # Remove missing values
        data = data.dropna()
        
        print(f"Volatility modeling dataset prepared:")
        print(f"  Shape: {data.shape}")
        print(f"  Date range: {data.index.min()} to {data.index.max()}")
        print(f"  Mean return: {data['returns'].mean():.6f}")
        print(f"  Return volatility: {data['returns'].std():.6f}")
        
        return data
    
    def fit_basic_garch(self, data, p=1, q=1, external_regressors=None):
        """
        Fit basic GARCH(p,q) model
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared volatility data
        p : int
            GARCH lag order
        q : int
            ARCH lag order
        external_regressors : list, optional
            List of external regressor column names
            
        Returns:
        --------
        arch.univariate.base.ARCHModelResult
            Fitted GARCH model results
        """
        print(f"\nFitting GARCH({p},{q}) model...")
        
        # Prepare external regressors
        X = None
        if external_regressors:
            X = data[external_regressors].values
            print(f"  External regressors: {external_regressors}")
        
        # Define and fit model
        model = arch_model(
            data['returns_pct'], 
            vol='GARCH', 
            p=p, 
            q=q,
            x=X,
            rescale=False
        )
        
        results = model.fit(disp='off', show_warning=False)
        
        # Store results
        model_name = f'GARCH_{p}_{q}'
        if external_regressors:
            model_name += '_with_flows'
            
        self.models[model_name] = model
        self.results[model_name] = results
        
        print(f"  ✓ {model_name} fitted successfully")
        print(f"  AIC: {results.aic:.4f}")
        print(f"  BIC: {results.bic:.4f}")
        print(f"  Log-likelihood: {results.loglikelihood:.4f}")
        
        return results
    
    def fit_gjr_garch(self, data, p=1, o=1, q=1, external_regressors=None):
        """
        Fit GJR-GARCH model (asymmetric GARCH)
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared volatility data
        p : int
            GARCH lag order
        o : int
            Asymmetric lag order
        q : int
            ARCH lag order
        external_regressors : list, optional
            List of external regressor column names
            
        Returns:
        --------
        arch.univariate.base.ARCHModelResult
            Fitted GJR-GARCH model results
        """
        print(f"\nFitting GJR-GARCH({p},{o},{q}) model...")
        
        # Prepare external regressors
        X = None
        if external_regressors:
            X = data[external_regressors].values
            print(f"  External regressors: {external_regressors}")
        
        # Define and fit model
        model = arch_model(
            data['returns_pct'], 
            vol='GARCH', 
            p=p, 
            o=o,
            q=q,
            x=X,
            rescale=False
        )
        
        results = model.fit(disp='off', show_warning=False)
        
        # Store results
        model_name = f'GJR_GARCH_{p}_{o}_{q}'
        if external_regressors:
            model_name += '_with_flows'
            
        self.models[model_name] = model
        self.results[model_name] = results
        
        print(f"  ✓ {model_name} fitted successfully")
        print(f"  AIC: {results.aic:.4f}")
        print(f"  BIC: {results.bic:.4f}")
        print(f"  Log-likelihood: {results.loglikelihood:.4f}")
        
        return results
    
    def fit_egarch(self, data, p=1, o=1, q=1, external_regressors=None):
        """
        Fit EGARCH model (exponential GARCH)
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared volatility data
        p : int
            GARCH lag order
        o : int
            Asymmetric lag order
        q : int
            ARCH lag order
        external_regressors : list, optional
            List of external regressor column names
            
        Returns:
        --------
        arch.univariate.base.ARCHModelResult
            Fitted EGARCH model results
        """
        print(f"\nFitting EGARCH({p},{o},{q}) model...")
        
        # Prepare external regressors
        X = None
        if external_regressors:
            X = data[external_regressors].values
            print(f"  External regressors: {external_regressors}")
        
        # Define and fit model
        model = arch_model(
            data['returns_pct'], 
            vol='EGARCH', 
            p=p, 
            o=o,
            q=q,
            x=X,
            rescale=False
        )
        
        results = model.fit(disp='off', show_warning=False)
        
        # Store results
        model_name = f'EGARCH_{p}_{o}_{q}'
        if external_regressors:
            model_name += '_with_flows'
            
        self.models[model_name] = model
        self.results[model_name] = results
        
        print(f"  ✓ {model_name} fitted successfully")
        print(f"  AIC: {results.aic:.4f}")
        print(f"  BIC: {results.bic:.4f}")
        print(f"  Log-likelihood: {results.loglikelihood:.4f}")
        
        return results
    
    def run_comprehensive_volatility_analysis(self, data):
        """
        Run comprehensive volatility analysis with multiple model specifications
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared volatility data
            
        Returns:
        --------
        dict
            Dictionary containing all model results
        """
        print("Running Comprehensive Volatility Analysis...")
        print("="*50)
        
        # Define external regressors (Southbound flows)
        external_regressors = []
        if 'southbound_flow_std' in data.columns:
            external_regressors.append('southbound_flow_std')
        if 'southbound_flow_lag1_std' in data.columns:
            external_regressors.append('southbound_flow_lag1_std')
        if 'vix_std' in data.columns:
            external_regressors.append('vix_std')
        
        # Model 1: Basic GARCH(1,1) without external regressors
        self.fit_basic_garch(data, p=1, q=1)
        
        # Model 2: GARCH(1,1) with Southbound flows
        if external_regressors:
            self.fit_basic_garch(data, p=1, q=1, external_regressors=external_regressors)
        
        # Model 3: GJR-GARCH(1,1,1) without external regressors
        self.fit_gjr_garch(data, p=1, o=1, q=1)
        
        # Model 4: GJR-GARCH(1,1,1) with Southbound flows
        if external_regressors:
            self.fit_gjr_garch(data, p=1, o=1, q=1, external_regressors=external_regressors)
        
        # Model 5: EGARCH(1,1,1) without external regressors
        self.fit_egarch(data, p=1, o=1, q=1)
        
        # Model 6: EGARCH(1,1,1) with Southbound flows
        if external_regressors:
            self.fit_egarch(data, p=1, o=1, q=1, external_regressors=external_regressors)
        
        return self.results
    
    def generate_volatility_forecasts(self, data, horizon=30):
        """
        Generate volatility forecasts for all fitted models
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared volatility data
        horizon : int
            Forecast horizon in days
            
        Returns:
        --------
        dict
            Dictionary containing forecasts for all models
        """
        print(f"\nGenerating {horizon}-day volatility forecasts...")
        
        forecasts = {}
        
        for model_name, results in self.results.items():
            try:
                # Generate forecast
                forecast = results.forecast(horizon=horizon, x=None)
                
                # Extract variance forecast and convert to volatility
                variance_forecast = forecast.variance.iloc[-1, :]
                volatility_forecast = np.sqrt(variance_forecast) / 100  # Convert from percentage
                
                forecasts[model_name] = {
                    'variance': variance_forecast,
                    'volatility': volatility_forecast,
                    'annualized_volatility': volatility_forecast * np.sqrt(252)
                }
                
                print(f"  ✓ {model_name}: {horizon}-day avg volatility = {volatility_forecast.mean()*np.sqrt(252):.4f}")
                
            except Exception as e:
                print(f"  ✗ Error forecasting {model_name}: {str(e)}")
        
        self.forecasts = forecasts
        return forecasts
    
    def compare_model_performance(self):
        """
        Compare performance of all fitted volatility models
        
        Returns:
        --------
        pandas.DataFrame
            Model comparison table
        """
        if not self.results:
            print("No models fitted yet. Run volatility analysis first.")
            return pd.DataFrame()
        
        comparison_data = []
        
        for model_name, results in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Log-Likelihood': results.loglikelihood,
                'AIC': results.aic,
                'BIC': results.bic,
                'Parameters': results.num_params,
                'Sample_Size': results.nobs
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('AIC')  # Sort by AIC (lower is better)
        
        print("\n" + "="*60)
        print("VOLATILITY MODEL COMPARISON")
        print("="*60)
        print(comparison_df.to_string(index=False, float_format='%.4f'))
        
        # Best model by AIC
        best_model = comparison_df.iloc[0]['Model']
        print(f"\nBest model by AIC: {best_model}")
        
        return comparison_df
    
    def test_arch_effects(self, data, lags=10):
        """
        Test for ARCH effects in the data
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared volatility data
        lags : int
            Number of lags for ARCH test
            
        Returns:
        --------
        dict
            ARCH test results
        """
        from arch.unitroot import ARCH
        
        print(f"\nTesting for ARCH effects (lags={lags})...")
        
        returns = data['returns_pct'].dropna()
        
        # ARCH test
        arch_test = ARCH(returns, lags=lags)
        
        results = {
            'test_statistic': arch_test.stat,
            'p_value': arch_test.pvalue,
            'critical_values': arch_test.critical_values,
            'lags': lags,
            'null_hypothesis': 'No ARCH effects',
            'alternative_hypothesis': 'ARCH effects present'
        }
        
        print(f"  ARCH Test Results:")
        print(f"    Test Statistic: {results['test_statistic']:.4f}")
        print(f"    P-value: {results['p_value']:.4f}")
        
        if results['p_value'] < 0.05:
            print(f"    ✓ Reject null hypothesis: ARCH effects detected")
        else:
            print(f"    ✗ Fail to reject null hypothesis: No ARCH effects")
        
        return results
    
    def plot_volatility_analysis(self, data, save_path=None):
        """
        Create comprehensive volatility analysis plots
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared volatility data
        save_path : str, optional
            Path to save the plots
        """
        if not self.results:
            print("No results to plot. Run volatility analysis first.")
            return
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Volatility Analysis: Southbound Capital Flow Impact', fontsize=16, fontweight='bold')
        
        # Plot 1: Returns and Realized Volatility
        axes[0, 0].plot(data.index, data['returns'] * 100, alpha=0.7, color='blue', linewidth=0.5)
        axes[0, 0].set_title('Daily Returns (%)')
        axes[0, 0].set_ylabel('Returns (%)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Realized Volatility
        axes[0, 1].plot(data.index, data['realized_vol'] * 100, color='red', linewidth=1)
        axes[0, 1].set_title('Realized Volatility (30-day rolling)')
        axes[0, 1].set_ylabel('Volatility (%)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Southbound Flows
        if 'southbound_flow' in data.columns:
            axes[0, 2].plot(data.index, data['southbound_flow'], color='green', linewidth=1)
            axes[0, 2].set_title('Southbound Capital Flows')
            axes[0, 2].set_ylabel('Net Flow (Million HKD)')
            axes[0, 2].grid(True, alpha=0.3)
        
        # Plot 4: Conditional Volatility from best model
        if self.results:
            best_model_name = min(self.results.keys(), key=lambda x: self.results[x].aic)
            best_results = self.results[best_model_name]
            
            conditional_vol = best_results.conditional_volatility / 100  # Convert from percentage
            axes[1, 0].plot(data.index, conditional_vol, color='purple', linewidth=1)
            axes[1, 0].set_title(f'Conditional Volatility ({best_model_name})')
            axes[1, 0].set_ylabel('Conditional Volatility')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 5: Standardized Residuals
        if self.results:
            std_residuals = best_results.std_resid
            axes[1, 1].plot(data.index, std_residuals, alpha=0.7, color='orange', linewidth=0.5)
            axes[1, 1].set_title('Standardized Residuals')
            axes[1, 1].set_ylabel('Std. Residuals')
            axes[1, 1].grid(True, alpha=0.3)
        
        # Plot 6: QQ Plot of Standardized Residuals
        if self.results:
            from scipy import stats
            stats.probplot(std_residuals, dist="norm", plot=axes[1, 2])
            axes[1, 2].set_title('Q-Q Plot: Standardized Residuals')
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Volatility analysis plots saved to {save_path}")
        
        plt.show()
    
    def analyze_flow_impact_on_volatility(self, data):
        """
        Analyze the specific impact of Southbound flows on volatility
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared volatility data
            
        Returns:
        --------
        dict
            Analysis results
        """
        print("\nAnalyzing Southbound Flow Impact on Volatility...")
        print("="*50)
        
        analysis_results = {}
        
        if 'southbound_flow' not in data.columns:
            print("No Southbound flow data available for analysis.")
            return analysis_results
        
        # Compare models with and without flows
        models_without_flows = {k: v for k, v in self.results.items() if 'with_flows' not in k}
        models_with_flows = {k: v for k, v in self.results.items() if 'with_flows' in k}
        
        for base_model in models_without_flows:
            flow_model = base_model + '_with_flows'
            if flow_model in models_with_flows:
                
                base_results = models_without_flows[base_model]
                flow_results = models_with_flows[flow_model]
                
                # Likelihood ratio test
                lr_stat = 2 * (flow_results.loglikelihood - base_results.loglikelihood)
                df = flow_results.num_params - base_results.num_params
                
                from scipy.stats import chi2
                p_value = 1 - chi2.cdf(lr_stat, df)
                
                analysis_results[base_model] = {
                    'base_aic': base_results.aic,
                    'flow_aic': flow_results.aic,
                    'aic_improvement': base_results.aic - flow_results.aic,
                    'lr_statistic': lr_stat,
                    'lr_p_value': p_value,
                    'degrees_freedom': df
                }
                
                print(f"\n{base_model.replace('_', '-')} Analysis:")
                print(f"  Base model AIC: {base_results.aic:.4f}")
                print(f"  Flow model AIC: {flow_results.aic:.4f}")
                print(f"  AIC improvement: {analysis_results[base_model]['aic_improvement']:.4f}")
                print(f"  LR test statistic: {lr_stat:.4f}")
                print(f"  LR test p-value: {p_value:.4f}")
                
                if p_value < 0.05:
                    print(f"  ✓ Southbound flows significantly improve model fit")
                else:
                    print(f"  ✗ Southbound flows do not significantly improve model fit")
        
        return analysis_results
    
    def generate_volatility_summary_report(self, data):
        """
        Generate comprehensive summary report of volatility analysis
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared volatility data
            
        Returns:
        --------
        dict
            Summary report
        """
        print("\n" + "="*60)
        print("VOLATILITY ANALYSIS - SUMMARY REPORT")
        print("="*60)
        
        report = {
            'data_summary': {},
            'model_comparison': {},
            'flow_impact': {},
            'forecasts': {}
        }
        
        # Data summary
        report['data_summary'] = {
            'observations': len(data),
            'date_range': f"{data.index.min().strftime('%Y-%m-%d')} to {data.index.max().strftime('%Y-%m-%d')}",
            'mean_return': data['returns'].mean(),
            'return_volatility': data['returns'].std(),
            'mean_realized_vol': data['realized_vol'].mean() if 'realized_vol' in data.columns else None
        }
        
        print(f"Data Summary:")
        print(f"  Observations: {report['data_summary']['observations']}")
        print(f"  Date range: {report['data_summary']['date_range']}")
        print(f"  Mean daily return: {report['data_summary']['mean_return']:.6f}")
        print(f"  Return volatility: {report['data_summary']['return_volatility']:.6f}")
        
        # Model comparison
        if self.results:
            comparison_df = self.compare_model_performance()
            best_model = comparison_df.iloc[0]['Model']
            
            report['model_comparison'] = {
                'best_model': best_model,
                'models_fitted': len(self.results),
                'comparison_table': comparison_df.to_dict('records')
            }
        
        # Flow impact analysis
        flow_impact = self.analyze_flow_impact_on_volatility(data)
        report['flow_impact'] = flow_impact
        
        # Forecast summary
        if self.forecasts:
            forecast_summary = {}
            for model_name, forecast in self.forecasts.items():
                forecast_summary[model_name] = {
                    'mean_volatility': forecast['volatility'].mean(),
                    'mean_annualized_volatility': forecast['annualized_volatility'].mean()
                }
            report['forecasts'] = forecast_summary
        
        return report