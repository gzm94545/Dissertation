"""
Phase 4: VAR Analysis
Vector Autoregression analysis with impulse response functions and Granger causality
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.tsa.vector_ar.irf import IRAnalysis
from statsmodels.tsa.vector_ar.forecasting import var_forecast
import warnings
warnings.filterwarnings('ignore')

class VARAnalysis:
    """
    Comprehensive VAR analysis for Southbound capital flow impact
    """
    
    def __init__(self, data_path=None):
        """
        Initialize VAR analysis
        
        Parameters:
        -----------
        data_path : str, optional
            Path to data file containing VAR variables
        """
        self.data = None
        self.var_model = None
        self.results = {}
        
        if data_path:
            self.load_data(data_path)
    
    def load_data(self, data_path):
        """
        Load market data for VAR analysis
        
        Parameters:
        -----------
        data_path : str
            Path to CSV file containing:
            - Date: Trading dates
            - HSI_Return: HSI daily returns
            - Mainland_Return: Mainland index returns
            - Southbound_Flow: Daily southbound flows
            - HSI_Volatility: HSI volatility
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
        
        # Generate VAR process
        # Define VAR coefficients
        A1 = np.array([[0.1, 0.05, 0.02, 0.01],
                       [0.03, 0.15, 0.01, 0.02],
                       [0.02, 0.01, 0.2, 0.05],
                       [0.01, 0.02, 0.03, 0.1]])
        
        # Generate VAR process
        Y = np.zeros((n, 4))
        errors = np.random.multivariate_normal([0, 0, 0, 0], 
                                            [[1, 0.3, 0.2, 0.1],
                                             [0.3, 1, 0.2, 0.15],
                                             [0.2, 0.2, 1, 0.3],
                                             [0.1, 0.15, 0.3, 1]], n)
        
        # Initialize with random values
        Y[0] = np.random.multivariate_normal([0, 0, 0, 0], np.eye(4))
        
        for t in range(1, n):
            Y[t] = A1 @ Y[t-1] + errors[t]
        
        # Add some Southbound flow effects
        southbound_flows = Y[:, 2] * 1000 + np.random.normal(1000, 200, n)
        
        # Create DataFrame
        self.data = pd.DataFrame({
            'HSI_Return': Y[:, 0],
            'Mainland_Return': Y[:, 1],
            'Southbound_Flow': southbound_flows,
            'HSI_Volatility': np.abs(Y[:, 0]) + 0.01 * np.abs(Y[:, 2])
        }, index=dates)
        
        print("Sample VAR data created for demonstration")
    
    def prepare_var_data(self, variables=None, max_lag=None):
        """
        Prepare data for VAR analysis
        
        Parameters:
        -----------
        variables : list, optional
            List of variables to include in VAR
        max_lag : int, optional
            Maximum lag order to test
        
        Returns:
        --------
        pd.DataFrame: Prepared VAR data
        """
        if variables is None:
            variables = ['HSI_Return', 'Mainland_Return', 'Southbound_Flow', 'HSI_Volatility']
        
        # Select variables
        var_data = self.data[variables].dropna()
        
        # Test for stationarity
        stationarity_results = {}
        for var in variables:
            adf_result = adfuller(var_data[var])
            stationarity_results[var] = {
                'ADF_statistic': adf_result[0],
                'ADF_pvalue': adf_result[1],
                'is_stationary': adf_result[1] < 0.05
            }
        
        print("Stationarity Test Results:")
        for var, result in stationarity_results.items():
            print(f"  {var}: ADF p-value = {result['ADF_pvalue']:.4f}, "
                  f"Stationary = {result['is_stationary']}")
        
        return var_data, stationarity_results
    
    def select_optimal_lag(self, var_data, max_lag=10):
        """
        Select optimal lag order for VAR model
        
        Parameters:
        -----------
        var_data : pd.DataFrame
            VAR data
        max_lag : int
            Maximum lag order to test
        
        Returns:
        --------
        int: Optimal lag order
        """
        # Fit VAR models with different lag orders
        lag_results = {}
        
        for lag in range(1, max_lag + 1):
            try:
                model = VAR(var_data)
                results = model.select_order(maxlags=lag)
                lag_results[lag] = {
                    'aic': results.aic,
                    'bic': results.bic,
                    'hqic': results.hqic,
                    'fpe': results.fpe
                }
            except Exception as e:
                print(f"Error fitting VAR with lag {lag}: {e}")
                continue
        
        # Find optimal lag based on different criteria
        lag_df = pd.DataFrame(lag_results).T
        
        optimal_lag_aic = lag_df['aic'].idxmin()
        optimal_lag_bic = lag_df['bic'].idxmin()
        optimal_lag_hqic = lag_df['hqic'].idxmin()
        
        print(f"Optimal lag order:")
        print(f"  AIC: {optimal_lag_aic}")
        print(f"  BIC: {optimal_lag_bic}")
        print(f"  HQIC: {optimal_lag_hqic}")
        
        # Use BIC as it's more conservative
        return optimal_lag_bic
    
    def fit_var_model(self, var_data, lag_order):
        """
        Fit VAR model
        
        Parameters:
        -----------
        var_data : pd.DataFrame
            VAR data
        lag_order : int
            Lag order for VAR model
        
        Returns:
        --------
        dict: VAR model results
        """
        try:
            # Fit VAR model
            model = VAR(var_data)
            results = model.fit(lag_order)
            
            # Model diagnostics
            residuals = results.resid
            
            # Test for autocorrelation in residuals
            autocorr_tests = {}
            for i, var in enumerate(var_data.columns):
                lb_test = stats.acf(residuals.iloc[:, i], nlags=10, qstat=True)
                autocorr_tests[var] = {
                    'ljung_box_stat': lb_test[1][-1],
                    'ljung_box_pvalue': lb_test[2][-1]
                }
            
            return {
                'model': model,
                'results': results,
                'lag_order': lag_order,
                'aic': results.aic,
                'bic': results.bic,
                'log_likelihood': results.llf,
                'residuals': residuals,
                'autocorr_tests': autocorr_tests
            }
        
        except Exception as e:
            print(f"Error fitting VAR model: {e}")
            return None
    
    def granger_causality_test(self, var_data, max_lag=5):
        """
        Perform Granger causality tests
        
        Parameters:
        -----------
        var_data : pd.DataFrame
            VAR data
        max_lag : int
            Maximum lag for causality tests
        
        Returns:
        --------
        dict: Granger causality test results
        """
        variables = var_data.columns
        causality_results = {}
        
        for cause_var in variables:
            for effect_var in variables:
                if cause_var != effect_var:
                    test_name = f"{cause_var} -> {effect_var}"
                    
                    try:
                        # Perform Granger causality test
                        test_result = grangercausalitytests(var_data[[effect_var, cause_var]], 
                                                          maxlag=max_lag, verbose=False)
                        
                        # Extract test statistics for each lag
                        test_stats = {}
                        for lag in range(1, max_lag + 1):
                            if lag in test_result:
                                test_stats[f'lag_{lag}'] = {
                                    'f_statistic': test_result[lag][0]['ssr_ftest'][0],
                                    'p_value': test_result[lag][0]['ssr_ftest'][1]
                                }
                        
                        causality_results[test_name] = test_stats
                    
                    except Exception as e:
                        print(f"Error in Granger causality test {test_name}: {e}")
                        causality_results[test_name] = None
        
        return causality_results
    
    def impulse_response_analysis(self, var_results, periods=20):
        """
        Perform impulse response analysis
        
        Parameters:
        -----------
        var_results : dict
            VAR model results
        periods : int
            Number of periods for impulse response
        
        Returns:
        --------
        dict: Impulse response results
        """
        try:
            # Create IRAnalysis object
            irf = IRAnalysis(var_results['results'])
            
            # Generate impulse responses
            irf_results = irf.irf(periods=periods)
            
            # Calculate cumulative impulse responses
            cumulative_irf = irf_results.cumsum(axis=0)
            
            return {
                'irf': irf_results,
                'cumulative_irf': cumulative_irf,
                'periods': periods
            }
        
        except Exception as e:
            print(f"Error in impulse response analysis: {e}")
            return None
    
    def forecast_analysis(self, var_results, steps=10):
        """
        Perform VAR forecasting
        
        Parameters:
        -----------
        var_results : dict
            VAR model results
        steps : int
            Number of steps to forecast
        
        Returns:
        --------
        dict: Forecast results
        """
        try:
            # Generate forecasts
            forecast = var_results['results'].forecast(var_results['results'].y, steps=steps)
            
            # Calculate forecast confidence intervals
            # This is a simplified version - in practice you'd use proper VAR forecasting
            
            return {
                'forecast': forecast,
                'steps': steps
            }
        
        except Exception as e:
            print(f"Error in forecast analysis: {e}")
            return None
    
    def plot_var_results(self, var_results, irf_results=None):
        """
        Plot VAR analysis results
        
        Parameters:
        -----------
        var_results : dict
            VAR model results
        irf_results : dict, optional
            Impulse response results
        """
        if var_results is None:
            print("No VAR results to plot")
            return
        
        # Plot 1: Original time series
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        for i, var in enumerate(var_results['results'].names):
            row, col = i // 2, i % 2
            axes[row, col].plot(var_results['results'].y[var], linewidth=1)
            axes[row, col].set_title(f'{var} Time Series')
            axes[row, col].set_xlabel('Time')
            axes[row, col].set_ylabel(var)
            axes[row, col].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Plot 2: Residuals
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        residuals = var_results['residuals']
        for i, var in enumerate(residuals.columns):
            row, col = i // 2, i % 2
            axes[row, col].plot(residuals[var], linewidth=0.5)
            axes[row, col].set_title(f'{var} Residuals')
            axes[row, col].set_xlabel('Time')
            axes[row, col].set_ylabel('Residuals')
            axes[row, col].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Plot 3: Impulse Response Functions
        if irf_results is not None:
            n_vars = len(var_results['results'].names)
            fig, axes = plt.subplots(n_vars, n_vars, figsize=(15, 12))
            
            irf_data = irf_results['irf']
            
            for i, shock_var in enumerate(var_results['results'].names):
                for j, response_var in enumerate(var_results['results'].names):
                    axes[i, j].plot(irf_data[:, i, j], 'b-', linewidth=2)
                    axes[i, j].axhline(y=0, color='r', linestyle='--', alpha=0.5)
                    axes[i, j].set_title(f'{shock_var} → {response_var}')
                    axes[i, j].set_xlabel('Periods')
                    axes[i, j].set_ylabel('Response')
                    axes[i, j].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
    
    def generate_report(self):
        """
        Generate comprehensive VAR analysis report
        """
        report = []
        report.append("=" * 60)
        report.append("VAR ANALYSIS REPORT")
        report.append("=" * 60)
        report.append("")
        
        # VAR model results
        if 'var_results' in self.results:
            var_results = self.results['var_results']
            report.append("VAR MODEL RESULTS:")
            report.append("-" * 30)
            report.append(f"Lag Order: {var_results['lag_order']}")
            report.append(f"AIC: {var_results['aic']:.4f}")
            report.append(f"BIC: {var_results['bic']:.4f}")
            report.append(f"Log-Likelihood: {var_results['log_likelihood']:.4f}")
            report.append("")
        
        # Granger causality results
        if 'causality_results' in self.results:
            report.append("GRANGER CAUSALITY TESTS:")
            report.append("-" * 30)
            
            causality_results = self.results['causality_results']
            for test_name, test_stats in causality_results.items():
                if test_stats is not None:
                    report.append(f"\n{test_name}:")
                    for lag, stats in test_stats.items():
                        report.append(f"  {lag}: F-stat = {stats['f_statistic']:.4f}, "
                                   f"p-value = {stats['p_value']:.4f}")
        
        # Stationarity results
        if 'stationarity_results' in self.results:
            report.append("\nSTATIONARITY TESTS:")
            report.append("-" * 30)
            for var, result in self.results['stationarity_results'].items():
                report.append(f"{var}: ADF p-value = {result['ADF_pvalue']:.4f}, "
                            f"Stationary = {result['is_stationary']}")
        
        return "\n".join(report)


def main():
    """
    Main function to run VAR analysis
    """
    # Initialize analysis
    var_analysis = VARAnalysis()
    
    # Prepare VAR data
    print("Preparing VAR data...")
    var_data, stationarity_results = var_analysis.prepare_var_data()
    var_analysis.results['stationarity_results'] = stationarity_results
    
    # Select optimal lag order
    print("Selecting optimal lag order...")
    optimal_lag = var_analysis.select_optimal_lag(var_data)
    
    # Fit VAR model
    print("Fitting VAR model...")
    var_results = var_analysis.fit_var_model(var_data, optimal_lag)
    var_analysis.results['var_results'] = var_results
    
    # Granger causality tests
    print("Performing Granger causality tests...")
    causality_results = var_analysis.granger_causality_test(var_data)
    var_analysis.results['causality_results'] = causality_results
    
    # Impulse response analysis
    print("Performing impulse response analysis...")
    irf_results = var_analysis.impulse_response_analysis(var_results)
    var_analysis.results['irf_results'] = irf_results
    
    # Generate plots
    print("Generating plots...")
    var_analysis.plot_var_results(var_results, irf_results)
    
    # Generate report
    print("Generating report...")
    report = var_analysis.generate_report()
    print(report)
    
    # Save results
    if causality_results:
        causality_df = pd.DataFrame()
        for test_name, test_stats in causality_results.items():
            if test_stats is not None:
                for lag, stats in test_stats.items():
                    causality_df.loc[test_name, f'{lag}_f_stat'] = stats['f_statistic']
                    causality_df.loc[test_name, f'{lag}_p_value'] = stats['p_value']
        
        causality_df.to_csv('results/granger_causality_results.csv')
    
    print("Results saved to results/granger_causality_results.csv")


if __name__ == "__main__":
    main()