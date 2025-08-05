"""
Statistical Testing Utilities for Southbound Capital Flow Analysis
"""

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.stattools import jarque_bera
from arch.unitroot import ADF, KPSS, PhillipsPerron
import warnings
warnings.filterwarnings('ignore')

class StatisticalTests:
    """
    Comprehensive statistical testing suite for financial time series analysis
    """
    
    def __init__(self):
        self.test_results = {}
    
    def unit_root_tests(self, series, name="Series"):
        """
        Comprehensive unit root testing suite
        
        Parameters:
        -----------
        series : pd.Series
            Time series to test
        name : str
            Name of the series for reporting
            
        Returns:
        --------
        dict : Test results
        """
        results = {}
        
        # Remove NaN values
        clean_series = series.dropna()
        
        try:
            # Augmented Dickey-Fuller Test
            adf_result = ADF(clean_series)
            results['ADF'] = {
                'statistic': adf_result.stat,
                'p_value': adf_result.pvalue,
                'critical_values': adf_result.critical_values,
                'null_hypothesis': 'Series has unit root (non-stationary)',
                'conclusion': 'Stationary' if adf_result.pvalue < 0.05 else 'Non-stationary'
            }
            
            # KPSS Test
            kpss_result = KPSS(clean_series)
            results['KPSS'] = {
                'statistic': kpss_result.stat,
                'p_value': kpss_result.pvalue,
                'critical_values': kpss_result.critical_values,
                'null_hypothesis': 'Series is stationary',
                'conclusion': 'Non-stationary' if kpss_result.pvalue < 0.05 else 'Stationary'
            }
            
            # Phillips-Perron Test
            pp_result = PhillipsPerron(clean_series)
            results['Phillips_Perron'] = {
                'statistic': pp_result.stat,
                'p_value': pp_result.pvalue,
                'critical_values': pp_result.critical_values,
                'null_hypothesis': 'Series has unit root (non-stationary)',
                'conclusion': 'Stationary' if pp_result.pvalue < 0.05 else 'Non-stationary'
            }
            
        except Exception as e:
            print(f"Error in unit root tests for {name}: {str(e)}")
            
        self.test_results[f'{name}_unit_root'] = results
        return results
    
    def normality_tests(self, series, name="Series"):
        """
        Test for normality of returns
        
        Parameters:
        -----------
        series : pd.Series
            Time series to test
        name : str
            Name of the series for reporting
            
        Returns:
        --------
        dict : Test results
        """
        results = {}
        
        # Remove NaN values
        clean_series = series.dropna()
        
        try:
            # Jarque-Bera Test
            jb_stat, jb_pvalue = jarque_bera(clean_series)
            results['Jarque_Bera'] = {
                'statistic': jb_stat,
                'p_value': jb_pvalue,
                'null_hypothesis': 'Series is normally distributed',
                'conclusion': 'Not normal' if jb_pvalue < 0.05 else 'Normal'
            }
            
            # Shapiro-Wilk Test (for smaller samples)
            if len(clean_series) <= 5000:
                sw_stat, sw_pvalue = stats.shapiro(clean_series)
                results['Shapiro_Wilk'] = {
                    'statistic': sw_stat,
                    'p_value': sw_pvalue,
                    'null_hypothesis': 'Series is normally distributed',
                    'conclusion': 'Not normal' if sw_pvalue < 0.05 else 'Normal'
                }
            
            # Anderson-Darling Test
            ad_result = stats.anderson(clean_series, dist='norm')
            results['Anderson_Darling'] = {
                'statistic': ad_result.statistic,
                'critical_values': ad_result.critical_values,
                'significance_levels': ad_result.significance_level,
                'null_hypothesis': 'Series is normally distributed'
            }
            
            # Basic descriptive statistics
            results['descriptive_stats'] = {
                'mean': clean_series.mean(),
                'std': clean_series.std(),
                'skewness': stats.skew(clean_series),
                'kurtosis': stats.kurtosis(clean_series),
                'min': clean_series.min(),
                'max': clean_series.max()
            }
            
        except Exception as e:
            print(f"Error in normality tests for {name}: {str(e)}")
            
        self.test_results[f'{name}_normality'] = results
        return results
    
    def heteroskedasticity_tests(self, residuals, exog, name="Model"):
        """
        Test for heteroskedasticity in model residuals
        
        Parameters:
        -----------
        residuals : array-like
            Model residuals
        exog : array-like
            Exogenous variables
        name : str
            Name of the model for reporting
            
        Returns:
        --------
        dict : Test results
        """
        results = {}
        
        try:
            # Breusch-Pagan Test
            bp_stat, bp_pvalue, bp_fstat, bp_fpvalue = het_breuschpagan(residuals, exog)
            results['Breusch_Pagan'] = {
                'lm_statistic': bp_stat,
                'lm_p_value': bp_pvalue,
                'f_statistic': bp_fstat,
                'f_p_value': bp_fpvalue,
                'null_hypothesis': 'Homoskedasticity (constant variance)',
                'conclusion': 'Heteroskedasticity' if bp_pvalue < 0.05 else 'Homoskedasticity'
            }
            
            # White Test
            white_stat, white_pvalue, white_fstat, white_fpvalue = het_white(residuals, exog)
            results['White'] = {
                'lm_statistic': white_stat,
                'lm_p_value': white_pvalue,
                'f_statistic': white_fstat,
                'f_p_value': white_fpvalue,
                'null_hypothesis': 'Homoskedasticity (constant variance)',
                'conclusion': 'Heteroskedasticity' if white_pvalue < 0.05 else 'Homoskedasticity'
            }
            
        except Exception as e:
            print(f"Error in heteroskedasticity tests for {name}: {str(e)}")
            
        self.test_results[f'{name}_heteroskedasticity'] = results
        return results
    
    def granger_causality_test(self, x, y, maxlag=5, name="Variables"):
        """
        Test for Granger causality between two time series
        
        Parameters:
        -----------
        x : pd.Series
            First time series (potential cause)
        y : pd.Series
            Second time series (potential effect)
        maxlag : int
            Maximum number of lags to test
        name : str
            Name for reporting
            
        Returns:
        --------
        dict : Test results
        """
        results = {}
        
        try:
            # Combine series for Granger causality test
            data = pd.concat([y, x], axis=1).dropna()
            
            # Run Granger causality test
            gc_result = grangercausalitytests(data, maxlag=maxlag, verbose=False)
            
            # Extract results for each lag
            for lag in range(1, maxlag + 1):
                if lag in gc_result:
                    f_test = gc_result[lag][0]['ssr_ftest']
                    results[f'lag_{lag}'] = {
                        'f_statistic': f_test[0],
                        'p_value': f_test[1],
                        'null_hypothesis': f'{x.name} does not Granger-cause {y.name}',
                        'conclusion': 'Granger causality' if f_test[1] < 0.05 else 'No Granger causality'
                    }
            
        except Exception as e:
            print(f"Error in Granger causality test for {name}: {str(e)}")
            
        self.test_results[f'{name}_granger_causality'] = results
        return results
    
    def cointegration_test(self, y, x, name="Variables"):
        """
        Test for cointegration between two time series using Engle-Granger method
        
        Parameters:
        -----------
        y : pd.Series
            Dependent variable
        x : pd.Series
            Independent variable
        name : str
            Name for reporting
            
        Returns:
        --------
        dict : Test results
        """
        results = {}
        
        try:
            # Align series
            data = pd.concat([y, x], axis=1).dropna()
            y_clean = data.iloc[:, 0]
            x_clean = data.iloc[:, 1]
            
            # Step 1: Run cointegrating regression
            from statsmodels.api import OLS, add_constant
            x_with_const = add_constant(x_clean)
            coint_reg = OLS(y_clean, x_with_const).fit()
            
            # Step 2: Test residuals for unit root
            residuals = coint_reg.resid
            adf_result = adfuller(residuals, autolag='AIC')
            
            results['cointegration'] = {
                'adf_statistic': adf_result[0],
                'adf_p_value': adf_result[1],
                'critical_values': adf_result[4],
                'regression_coeff': coint_reg.params[1],
                'regression_tstat': coint_reg.tvalues[1],
                'null_hypothesis': 'No cointegration',
                'conclusion': 'Cointegrated' if adf_result[1] < 0.05 else 'Not cointegrated'
            }
            
        except Exception as e:
            print(f"Error in cointegration test for {name}: {str(e)}")
            
        self.test_results[f'{name}_cointegration'] = results
        return results
    
    def autocorrelation_test(self, series, lags=10, name="Series"):
        """
        Test for autocorrelation in time series
        
        Parameters:
        -----------
        series : pd.Series
            Time series to test
        lags : int
            Number of lags to test
        name : str
            Name for reporting
            
        Returns:
        --------
        dict : Test results
        """
        results = {}
        
        try:
            # Ljung-Box test for autocorrelation
            from statsmodels.stats.diagnostic import acorr_ljungbox
            
            clean_series = series.dropna()
            lb_result = acorr_ljungbox(clean_series, lags=lags, return_df=True)
            
            results['Ljung_Box'] = {
                'statistics': lb_result['lb_stat'].to_dict(),
                'p_values': lb_result['lb_pvalue'].to_dict(),
                'null_hypothesis': 'No autocorrelation',
                'significant_lags': lb_result[lb_result['lb_pvalue'] < 0.05].index.tolist()
            }
            
        except Exception as e:
            print(f"Error in autocorrelation test for {name}: {str(e)}")
            
        self.test_results[f'{name}_autocorrelation'] = results
        return results
    
    def structural_break_test(self, series, break_date, name="Series"):
        """
        Test for structural break at specified date
        
        Parameters:
        -----------
        series : pd.Series
            Time series to test
        break_date : str or datetime
            Date of potential structural break
        name : str
            Name for reporting
            
        Returns:
        --------
        dict : Test results
        """
        results = {}
        
        try:
            # Create dummy variable for structural break
            break_dummy = (series.index >= pd.to_datetime(break_date)).astype(int)
            
            # Split series into pre and post periods
            pre_break = series[series.index < pd.to_datetime(break_date)]
            post_break = series[series.index >= pd.to_datetime(break_date)]
            
            # Test for difference in means
            if len(pre_break) > 0 and len(post_break) > 0:
                t_stat, t_pvalue = stats.ttest_ind(pre_break.dropna(), post_break.dropna())
                
                results['mean_difference'] = {
                    'pre_break_mean': pre_break.mean(),
                    'post_break_mean': post_break.mean(),
                    't_statistic': t_stat,
                    'p_value': t_pvalue,
                    'null_hypothesis': 'No difference in means',
                    'conclusion': 'Structural break' if t_pvalue < 0.05 else 'No structural break'
                }
            
            # Test for difference in variances
            if len(pre_break) > 1 and len(post_break) > 1:
                f_stat = np.var(post_break.dropna()) / np.var(pre_break.dropna())
                f_pvalue = 2 * min(stats.f.cdf(f_stat, len(post_break)-1, len(pre_break)-1),
                                 1 - stats.f.cdf(f_stat, len(post_break)-1, len(pre_break)-1))
                
                results['variance_difference'] = {
                    'pre_break_var': np.var(pre_break.dropna()),
                    'post_break_var': np.var(post_break.dropna()),
                    'f_statistic': f_stat,
                    'p_value': f_pvalue,
                    'null_hypothesis': 'Equal variances',
                    'conclusion': 'Variance break' if f_pvalue < 0.05 else 'No variance break'
                }
            
        except Exception as e:
            print(f"Error in structural break test for {name}: {str(e)}")
            
        self.test_results[f'{name}_structural_break'] = results
        return results
    
    def get_all_test_results(self):
        """
        Return all test results
        
        Returns:
        --------
        dict : All test results
        """
        return self.test_results
    
    def print_test_summary(self, test_name=None):
        """
        Print summary of test results
        
        Parameters:
        -----------
        test_name : str, optional
            Specific test to summarize. If None, summarizes all tests
        """
        if test_name and test_name in self.test_results:
            results = {test_name: self.test_results[test_name]}
        else:
            results = self.test_results
        
        for test_group, tests in results.items():
            print(f"\n{'='*50}")
            print(f"TEST RESULTS: {test_group.upper()}")
            print(f"{'='*50}")
            
            for test_name, test_result in tests.items():
                print(f"\n{test_name}:")
                if isinstance(test_result, dict):
                    for key, value in test_result.items():
                        if key in ['conclusion', 'null_hypothesis']:
                            print(f"  {key}: {value}")
                        elif key in ['p_value', 'statistic']:
                            print(f"  {key}: {value:.6f}")
                        else:
                            print(f"  {key}: {value}")
                else:
                    print(f"  Result: {test_result}")
        
        print(f"\n{'='*50}")
        print("END OF TEST RESULTS")
        print(f"{'='*50}\n")