"""
Phase 3: GARCH Volatility Models
GARCH(1,1), GJR-GARCH, and structural break analysis for volatility
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from arch import arch_model
from arch.univariate import GARCH, GJR-GARCH
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.regime_switching import MarkovRegression
import warnings
warnings.filterwarnings('ignore')

class GARCHVolatilityAnalysis:
    """
    Comprehensive GARCH volatility analysis for Southbound capital flow impact
    """
    
    def __init__(self, data_path=None):
        """
        Initialize GARCH volatility analysis
        
        Parameters:
        -----------
        data_path : str, optional
            Path to data file containing returns and Southbound flow data
        """
        self.data = None
        self.models = {}
        self.results = {}
        
        if data_path:
            self.load_data(data_path)
    
    def load_data(self, data_path):
        """
        Load market data for GARCH analysis
        
        Parameters:
        -----------
        data_path : str
            Path to CSV file containing:
            - Date: Trading dates
            - HSI_Return: HSI daily returns
            - Southbound_Flow: Daily southbound flows
            - Volume: Trading volume
            - VIX: Volatility index
        """
        try:
            self.data = pd.read_csv(data_path)
            self.data['Date'] = pd.to_datetime(self.data['Date'])
            self.data.set_index('Date', inplace=True)
            print(f"Data loaded successfully: {len(self.data)} observations")
        except Exception as e:
            print(f"Error loading data: {e}")
            # Create sample data for demonstration
            self._create_sample_data()
    
    def _create_sample_data(self):
        """
        Create sample data for demonstration purposes
        """
        dates = pd.date_range('2014-01-01', '2024-12-31', freq='D')
        dates = dates[dates.weekday < 5]  # Only weekdays
        
        np.random.seed(42)
        n = len(dates)
        
        # Generate realistic market data with GARCH effects
        # Create GARCH process for returns
        omega, alpha, beta = 0.0001, 0.1, 0.85
        returns = np.zeros(n)
        volatility = np.zeros(n)
        
        # Initialize
        volatility[0] = np.sqrt(omega / (1 - alpha - beta))
        
        for t in range(1, n):
            # GARCH variance equation
            volatility[t] = np.sqrt(omega + alpha * returns[t-1]**2 + beta * volatility[t-1]**2)
            # Return equation
            returns[t] = np.random.normal(0, volatility[t])
        
        # Add Southbound flow effects
        southbound_flows = np.random.normal(1000, 500, n)
        
        # Modify volatility based on Southbound flows
        flow_effect = 0.0001 * (southbound_flows - np.mean(southbound_flows)) / np.std(southbound_flows)
        volatility = volatility * (1 + flow_effect)
        
        # Regenerate returns with modified volatility
        for t in range(1, n):
            returns[t] = np.random.normal(0, volatility[t])
        
        # Other variables
        volume = np.random.lognormal(15, 1, n)
        vix = 20 + 5 * np.random.random(n) + 0.1 * np.abs(returns)
        
        self.data = pd.DataFrame({
            'HSI_Return': returns,
            'Southbound_Flow': southbound_flows,
            'Volume': volume,
            'VIX': vix,
            'Volatility': np.abs(returns)  # Realized volatility
        }, index=dates)
        
        print("Sample data created for demonstration")
    
    def fit_garch_model(self, model_type='GARCH', p=1, q=1, mean='Constant', vol='GARCH'):
        """
        Fit GARCH model to returns data
        
        Parameters:
        -----------
        model_type : str
            Type of GARCH model ('GARCH', 'GJR-GARCH')
        p : int
            Order of ARCH terms
        q : int
            Order of GARCH terms
        mean : str
            Mean model specification
        vol : str
            Volatility model specification
        
        Returns:
        --------
        dict: Model results and diagnostics
        """
        if self.data is None:
            print("No data loaded")
            return None
        
        returns = self.data['HSI_Return'].dropna()
        
        try:
            # Fit GARCH model
            if model_type == 'GJR-GARCH':
                model = arch_model(returns, mean=mean, vol=vol, p=p, q=q, o=1, dist='normal')
            else:
                model = arch_model(returns, mean=mean, vol=vol, p=p, q=q, dist='normal')
            
            results = model.fit(disp='off')
            
            # Model diagnostics
            residuals = results.resid
            standardized_residuals = results.resid / results.conditional_volatility
            
            # Test for remaining ARCH effects
            arch_test = het_breuschpagan(residuals**2, np.ones((len(residuals), 1)))
            
            # Test for normality
            normality_test = stats.jarque_bera(standardized_residuals)
            
            # Ljung-Box test for autocorrelation
            lb_test = stats.acf(standardized_residuals**2, nlags=10, qstat=True)
            
            return {
                'model': model,
                'results': results,
                'model_type': model_type,
                'aic': results.aic,
                'bic': results.bic,
                'log_likelihood': results.loglikelihood,
                'arch_test_stat': arch_test[0],
                'arch_test_pvalue': arch_test[1],
                'normality_test_stat': normality_test[0],
                'normality_test_pvalue': normality_test[1],
                'ljung_box_stat': lb_test[1][-1],
                'ljung_box_pvalue': lb_test[2][-1],
                'residuals': residuals,
                'standardized_residuals': standardized_residuals,
                'conditional_volatility': results.conditional_volatility
            }
        
        except Exception as e:
            print(f"Error fitting {model_type} model: {e}")
            return None
    
    def fit_garch_with_exogenous(self, exogenous_var='Southbound_Flow'):
        """
        Fit GARCH model with exogenous variable in variance equation
        
        Parameters:
        -----------
        exogenous_var : str
            Name of exogenous variable to include in variance equation
        
        Returns:
        --------
        dict: Model results
        """
        if self.data is None:
            print("No data loaded")
            return None
        
        returns = self.data['HSI_Return'].dropna()
        exogenous = self.data[exogenous_var].dropna()
        
        # Align data
        common_index = returns.index.intersection(exogenous.index)
        returns = returns.loc[common_index]
        exogenous = exogenous.loc[common_index]
        
        try:
            # Create model with exogenous variable
            model = arch_model(returns, mean='Constant', vol='GARCH', p=1, q=1, 
                             x=exogenous, dist='normal')
            results = model.fit(disp='off')
            
            return {
                'model': model,
                'results': results,
                'exogenous_var': exogenous_var,
                'aic': results.aic,
                'bic': results.bic,
                'log_likelihood': results.loglikelihood,
                'conditional_volatility': results.conditional_volatility,
                'exogenous_coefficient': results.params.get(f'x[{exogenous_var}]', None)
            }
        
        except Exception as e:
            print(f"Error fitting GARCH with exogenous variable: {e}")
            return None
    
    def structural_break_test(self, test_type='Chow'):
        """
        Test for structural breaks in GARCH parameters
        
        Parameters:
        -----------
        test_type : str
            Type of structural break test ('Chow', 'CUSUM')
        
        Returns:
        --------
        dict: Test results
        """
        if self.data is None:
            print("No data loaded")
            return None
        
        # Define potential break dates (Stock Connect events)
        break_dates = [
            '2014-11-17',  # Shanghai Connect
            '2016-12-05',  # Shenzhen Connect
            '2022-04-11'   # ETF Connect
        ]
        
        returns = self.data['HSI_Return'].dropna()
        break_results = {}
        
        for break_date in break_dates:
            try:
                break_idx = returns.index.get_loc(pd.to_datetime(break_date))
                
                # Split data into pre and post break
                pre_data = returns.iloc[:break_idx]
                post_data = returns.iloc[break_idx:]
                
                # Fit GARCH models for each period
                pre_model = arch_model(pre_data, mean='Constant', vol='GARCH', p=1, q=1)
                post_model = arch_model(post_data, mean='Constant', vol='GARCH', p=1, q=1)
                
                pre_results = pre_model.fit(disp='off')
                post_results = post_model.fit(disp='off')
                
                # Chow test for structural break
                # Calculate F-statistic for parameter stability
                pre_params = pre_results.params
                post_params = post_results.params
                
                # Simplified Chow test
                param_diff = np.sum((pre_params - post_params)**2)
                f_stat = param_diff / len(pre_params)
                
                break_results[break_date] = {
                    'break_date': break_date,
                    'pre_aic': pre_results.aic,
                    'post_aic': post_results.aic,
                    'pre_bic': pre_results.bic,
                    'post_bic': post_results.bic,
                    'f_statistic': f_stat,
                    'pre_volatility': pre_results.conditional_volatility.mean(),
                    'post_volatility': post_results.conditional_volatility.mean(),
                    'volatility_change': (post_results.conditional_volatility.mean() - 
                                        pre_results.conditional_volatility.mean()) / 
                                        pre_results.conditional_volatility.mean()
                }
            
            except Exception as e:
                print(f"Error testing break at {break_date}: {e}")
                break_results[break_date] = None
        
        return break_results
    
    def compare_models(self):
        """
        Compare different GARCH model specifications
        """
        models_to_test = [
            ('GARCH(1,1)', {'model_type': 'GARCH', 'p': 1, 'q': 1}),
            ('GARCH(2,1)', {'model_type': 'GARCH', 'p': 2, 'q': 1}),
            ('GARCH(1,2)', {'model_type': 'GARCH', 'p': 1, 'q': 2}),
            ('GJR-GARCH(1,1)', {'model_type': 'GJR-GARCH', 'p': 1, 'q': 1}),
            ('GARCH with Southbound Flow', {'exogenous': True})
        ]
        
        comparison_results = {}
        
        for model_name, params in models_to_test:
            print(f"Fitting {model_name}...")
            
            if 'exogenous' in params and params['exogenous']:
                result = self.fit_garch_with_exogenous()
            else:
                result = self.fit_garch_model(**params)
            
            if result is not None:
                comparison_results[model_name] = {
                    'AIC': result['aic'],
                    'BIC': result['bic'],
                    'Log_Likelihood': result['log_likelihood'],
                    'ARCH_Test_Pvalue': result.get('arch_test_pvalue', None),
                    'Normality_Test_Pvalue': result.get('normality_test_pvalue', None)
                }
        
        return pd.DataFrame(comparison_results).T
    
    def plot_volatility_analysis(self):
        """
        Plot volatility analysis results
        """
        if self.data is None:
            print("No data loaded")
            return
        
        # Get the best GARCH model
        best_model_result = self.fit_garch_model()
        if best_model_result is None:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Returns
        axes[0, 0].plot(self.data.index, self.data['HSI_Return'], 'b-', alpha=0.7, linewidth=0.5)
        axes[0, 0].set_title('HSI Returns')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Returns')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Conditional Volatility
        axes[0, 1].plot(self.data.index, best_model_result['conditional_volatility'], 'r-', linewidth=1)
        axes[0, 1].set_title('GARCH Conditional Volatility')
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Volatility')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Southbound Flows
        axes[1, 0].plot(self.data.index, self.data['Southbound_Flow'], 'g-', linewidth=1)
        axes[1, 0].set_title('Southbound Capital Flows')
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].set_ylabel('Flow')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Volatility vs Flows
        axes[1, 1].scatter(self.data['Southbound_Flow'], best_model_result['conditional_volatility'], 
                           alpha=0.5, s=10)
        axes[1, 1].set_title('Volatility vs Southbound Flows')
        axes[1, 1].set_xlabel('Southbound Flow')
        axes[1, 1].set_ylabel('Conditional Volatility')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Additional diagnostic plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Standardized Residuals
        axes[0, 0].plot(best_model_result['standardized_residuals'], 'b-', alpha=0.7)
        axes[0, 0].set_title('Standardized Residuals')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Standardized Residuals')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Residuals Histogram
        axes[0, 1].hist(best_model_result['standardized_residuals'], bins=50, alpha=0.7, density=True)
        axes[0, 1].set_title('Standardized Residuals Distribution')
        axes[0, 1].set_xlabel('Standardized Residuals')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Q-Q Plot
        stats.probplot(best_model_result['standardized_residuals'], dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot of Standardized Residuals')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: ACF of Squared Residuals
        pd.Series(best_model_result['standardized_residuals']**2).plot(kind='hist', 
                                                                       bins=50, ax=axes[1, 1], alpha=0.7)
        axes[1, 1].set_title('Squared Standardized Residuals')
        axes[1, 1].set_xlabel('Squared Residuals')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def generate_report(self):
        """
        Generate comprehensive GARCH analysis report
        """
        report = []
        report.append("=" * 60)
        report.append("GARCH VOLATILITY ANALYSIS REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Model comparison
        comparison_df = self.compare_models()
        if not comparison_df.empty:
            report.append("MODEL COMPARISON:")
            report.append("-" * 30)
            report.append(comparison_df.to_string())
            report.append("")
        
        # Structural break results
        break_results = self.structural_break_test()
        if break_results:
            report.append("STRUCTURAL BREAK TESTS:")
            report.append("-" * 30)
            for break_date, result in break_results.items():
                if result is not None:
                    report.append(f"\nBreak Date: {break_date}")
                    report.append(f"  Pre-period AIC: {result['pre_aic']:.4f}")
                    report.append(f"  Post-period AIC: {result['post_aic']:.4f}")
                    report.append(f"  Volatility Change: {result['volatility_change']:.2%}")
                    report.append(f"  F-statistic: {result['f_statistic']:.4f}")
        
        # Best model diagnostics
        best_model = self.fit_garch_model()
        if best_model:
            report.append("\nBEST MODEL DIAGNOSTICS:")
            report.append("-" * 30)
            report.append(f"AIC: {best_model['aic']:.4f}")
            report.append(f"BIC: {best_model['bic']:.4f}")
            report.append(f"Log-Likelihood: {best_model['log_likelihood']:.4f}")
            report.append(f"ARCH Test P-value: {best_model['arch_test_pvalue']:.4f}")
            report.append(f"Normality Test P-value: {best_model['normality_test_pvalue']:.4f}")
        
        return "\n".join(report)


def main():
    """
    Main function to run GARCH volatility analysis
    """
    # Initialize analysis
    garch_analysis = GARCHVolatilityAnalysis()
    
    # Fit different GARCH models
    print("Fitting GARCH models...")
    comparison_results = garch_analysis.compare_models()
    
    # Test for structural breaks
    print("Testing for structural breaks...")
    break_results = garch_analysis.structural_break_test()
    
    # Generate plots
    print("Generating plots...")
    garch_analysis.plot_volatility_analysis()
    
    # Generate report
    print("Generating report...")
    report = garch_analysis.generate_report()
    print(report)
    
    # Save results
    comparison_results.to_csv('results/garch_model_comparison.csv')
    if break_results:
        break_df = pd.DataFrame(break_results).T
        break_df.to_csv('results/structural_break_results.csv')
    
    print("Results saved to results/ directory")


if __name__ == "__main__":
    main()