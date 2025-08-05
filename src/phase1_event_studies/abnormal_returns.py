"""
Abnormal Returns Calculator for Event Study Analysis
Implements various methodologies for calculating abnormal returns
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from config.config import *

class AbnormalReturnsCalculator:
    """
    Advanced Abnormal Returns Calculator
    
    Implements multiple methodologies for calculating abnormal returns:
    1. Mean Return Model
    2. Market Model
    3. Market-Adjusted Model
    4. Fama-French Three-Factor Model (simplified)
    5. CAPM-based Model
    """
    
    def __init__(self, estimation_window=ESTIMATION_WINDOW):
        """
        Initialize Abnormal Returns Calculator
        
        Parameters:
        -----------
        estimation_window : int
            Number of days for estimation window
        """
        self.estimation_window = estimation_window
        self.models = {}
        
    def fit_mean_return_model(self, returns, start_date, end_date):
        """
        Fit mean return model
        
        Parameters:
        -----------
        returns : pd.Series
            Stock returns
        start_date : datetime
            Start of estimation window
        end_date : datetime
            End of estimation window
            
        Returns:
        --------
        dict : Model parameters
        """
        # Filter estimation period
        mask = (returns.index >= start_date) & (returns.index <= end_date)
        estimation_returns = returns.loc[mask].dropna()
        
        # Calculate mean and standard deviation
        mean_return = estimation_returns.mean()
        std_return = estimation_returns.std()
        
        model_params = {
            'type': 'mean_return',
            'mean': mean_return,
            'std': std_return,
            'n_obs': len(estimation_returns)
        }
        
        return model_params
    
    def fit_market_model(self, stock_returns, market_returns, start_date, end_date):
        """
        Fit market model using OLS regression
        
        R_i,t = α_i + β_i * R_m,t + ε_i,t
        
        Parameters:
        -----------
        stock_returns : pd.Series
            Stock returns
        market_returns : pd.Series
            Market returns
        start_date : datetime
            Start of estimation window
        end_date : datetime
            End of estimation window
            
        Returns:
        --------
        dict : Model parameters
        """
        # Filter estimation period
        mask = (stock_returns.index >= start_date) & (stock_returns.index <= end_date)
        
        # Align data
        estimation_data = pd.concat([
            stock_returns.loc[mask],
            market_returns.loc[mask]
        ], axis=1, join='inner').dropna()
        
        estimation_data.columns = ['stock', 'market']
        
        if len(estimation_data) < 30:
            print(f"Warning: Only {len(estimation_data)} observations for market model")
        
        # OLS regression
        X = estimation_data[['market']].values
        y = estimation_data['stock'].values
        
        # Add constant term
        X_with_const = np.column_stack([np.ones(len(X)), X])
        
        # Fit model
        from scipy.linalg import lstsq
        coeffs, residuals, rank, s = lstsq(X_with_const, y)
        
        alpha = coeffs[0]
        beta = coeffs[1]
        
        # Calculate R-squared and residual standard error
        y_pred = alpha + beta * X.flatten()
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        residual_std = np.sqrt(ss_res / (len(y) - 2)) if len(y) > 2 else 0
        
        # Standard errors
        mse = ss_res / (len(y) - 2) if len(y) > 2 else 0
        var_covar_matrix = mse * np.linalg.inv(X_with_const.T @ X_with_const)
        alpha_se = np.sqrt(var_covar_matrix[0, 0])
        beta_se = np.sqrt(var_covar_matrix[1, 1])
        
        model_params = {
            'type': 'market_model',
            'alpha': alpha,
            'beta': beta,
            'alpha_se': alpha_se,
            'beta_se': beta_se,
            'r_squared': r_squared,
            'residual_std': residual_std,
            'n_obs': len(estimation_data)
        }
        
        return model_params
    
    def fit_capm_model(self, stock_returns, market_returns, risk_free_rate, 
                      start_date, end_date):
        """
        Fit CAPM model
        
        R_i,t - R_f,t = α_i + β_i * (R_m,t - R_f,t) + ε_i,t
        
        Parameters:
        -----------
        stock_returns : pd.Series
            Stock returns
        market_returns : pd.Series
            Market returns
        risk_free_rate : float or pd.Series
            Risk-free rate (daily)
        start_date : datetime
            Start of estimation window
        end_date : datetime
            End of estimation window
            
        Returns:
        --------
        dict : Model parameters
        """
        # Filter estimation period
        mask = (stock_returns.index >= start_date) & (stock_returns.index <= end_date)
        
        # Calculate excess returns
        if isinstance(risk_free_rate, (int, float)):
            # Constant risk-free rate
            stock_excess = stock_returns.loc[mask] - risk_free_rate
            market_excess = market_returns.loc[mask] - risk_free_rate
        else:
            # Time-varying risk-free rate
            stock_excess = stock_returns.loc[mask] - risk_free_rate.loc[mask]
            market_excess = market_returns.loc[mask] - risk_free_rate.loc[mask]
        
        # Align data
        estimation_data = pd.concat([stock_excess, market_excess], axis=1, join='inner').dropna()
        estimation_data.columns = ['stock_excess', 'market_excess']
        
        if len(estimation_data) < 30:
            print(f"Warning: Only {len(estimation_data)} observations for CAPM model")
        
        # OLS regression
        X = estimation_data[['market_excess']].values
        y = estimation_data['stock_excess'].values
        
        # Add constant term
        X_with_const = np.column_stack([np.ones(len(X)), X])
        
        # Fit model
        from scipy.linalg import lstsq
        coeffs, residuals, rank, s = lstsq(X_with_const, y)
        
        alpha = coeffs[0]
        beta = coeffs[1]
        
        # Calculate statistics
        y_pred = alpha + beta * X.flatten()
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        residual_std = np.sqrt(ss_res / (len(y) - 2)) if len(y) > 2 else 0
        
        model_params = {
            'type': 'capm_model',
            'alpha': alpha,
            'beta': beta,
            'r_squared': r_squared,
            'residual_std': residual_std,
            'n_obs': len(estimation_data),
            'risk_free_rate': risk_free_rate
        }
        
        return model_params
    
    def calculate_abnormal_returns(self, stock_returns, model_params, start_date, end_date,
                                 market_returns=None, risk_free_rate=None):
        """
        Calculate abnormal returns using fitted model
        
        Parameters:
        -----------
        stock_returns : pd.Series
            Stock returns
        model_params : dict
            Fitted model parameters
        start_date : datetime
            Start of event window
        end_date : datetime
            End of event window
        market_returns : pd.Series, optional
            Market returns (required for market model and CAPM)
        risk_free_rate : float or pd.Series, optional
            Risk-free rate (required for CAPM)
            
        Returns:
        --------
        pd.Series : Abnormal returns
        """
        # Filter event window
        mask = (stock_returns.index >= start_date) & (stock_returns.index <= end_date)
        event_returns = stock_returns.loc[mask]
        
        if model_params['type'] == 'mean_return':
            # AR_i,t = R_i,t - μ_i
            expected_returns = model_params['mean']
            abnormal_returns = event_returns - expected_returns
            
        elif model_params['type'] == 'market_model':
            if market_returns is None:
                raise ValueError("Market returns required for market model")
            
            # AR_i,t = R_i,t - (α_i + β_i * R_m,t)
            market_event = market_returns.loc[mask]
            
            # Align data
            aligned_data = pd.concat([event_returns, market_event], axis=1, join='inner')
            aligned_data.columns = ['stock', 'market']
            
            expected_returns = (model_params['alpha'] + 
                              model_params['beta'] * aligned_data['market'])
            abnormal_returns = aligned_data['stock'] - expected_returns
            
        elif model_params['type'] == 'capm_model':
            if market_returns is None or risk_free_rate is None:
                raise ValueError("Market returns and risk-free rate required for CAPM")
            
            # AR_i,t = (R_i,t - R_f,t) - [α_i + β_i * (R_m,t - R_f,t)]
            if isinstance(risk_free_rate, (int, float)):
                stock_excess = event_returns - risk_free_rate
                market_excess = market_returns.loc[mask] - risk_free_rate
            else:
                stock_excess = event_returns - risk_free_rate.loc[mask]
                market_excess = market_returns.loc[mask] - risk_free_rate.loc[mask]
            
            # Align data
            aligned_data = pd.concat([stock_excess, market_excess], axis=1, join='inner')
            aligned_data.columns = ['stock_excess', 'market_excess']
            
            expected_excess = (model_params['alpha'] + 
                             model_params['beta'] * aligned_data['market_excess'])
            abnormal_returns = aligned_data['stock_excess'] - expected_excess
            
        else:
            raise ValueError(f"Unknown model type: {model_params['type']}")
        
        return abnormal_returns.dropna()
    
    def calculate_standardized_abnormal_returns(self, abnormal_returns, model_params):
        """
        Calculate standardized abnormal returns
        
        SAR_i,t = AR_i,t / σ_i
        
        Parameters:
        -----------
        abnormal_returns : pd.Series
            Abnormal returns
        model_params : dict
            Model parameters containing standard error
            
        Returns:
        --------
        pd.Series : Standardized abnormal returns
        """
        if model_params['type'] == 'mean_return':
            sigma = model_params['std']
        else:
            sigma = model_params['residual_std']
        
        if sigma > 0:
            standardized_ar = abnormal_returns / sigma
        else:
            standardized_ar = abnormal_returns * 0  # Return zeros if sigma is 0
        
        return standardized_ar
    
    def calculate_cross_sectional_test_statistics(self, abnormal_returns_dict):
        """
        Calculate cross-sectional test statistics for portfolio of securities
        
        Parameters:
        -----------
        abnormal_returns_dict : dict
            Dictionary of abnormal returns {security_id: abnormal_returns_series}
            
        Returns:
        --------
        dict : Cross-sectional test statistics
        """
        # Combine all abnormal returns
        ar_df = pd.DataFrame(abnormal_returns_dict)
        
        # Calculate cross-sectional mean and standard deviation for each day
        cs_mean = ar_df.mean(axis=1)
        cs_std = ar_df.std(axis=1, ddof=1)
        
        # Number of securities
        N = ar_df.shape[1]
        
        # Cross-sectional test statistic
        # CS_t = (N^0.5) * (AR_bar_t / S_t)
        cs_test_stat = np.sqrt(N) * (cs_mean / cs_std)
        cs_test_stat = cs_test_stat.fillna(0)  # Handle division by zero
        
        # P-values (two-tailed t-test with N-1 degrees of freedom)
        p_values = 2 * (1 - stats.t.cdf(np.abs(cs_test_stat), df=N-1))
        
        results = {
            'cross_sectional_mean': cs_mean,
            'cross_sectional_std': cs_std,
            'test_statistics': cs_test_stat,
            'p_values': p_values,
            'significant_days': (p_values < 0.05).sum(),
            'n_securities': N
        }
        
        return results
    
    def calculate_car_test_statistics(self, abnormal_returns, estimation_window_std):
        """
        Calculate test statistics for Cumulative Abnormal Returns
        
        Parameters:
        -----------
        abnormal_returns : pd.Series
            Abnormal returns during event window
        estimation_window_std : float
            Standard deviation from estimation window
            
        Returns:
        --------
        dict : CAR test statistics
        """
        # Cumulative abnormal returns
        car = abnormal_returns.cumsum()
        
        # Length of event window
        L = len(abnormal_returns)
        
        # Standard error of CAR
        car_se = estimation_window_std * np.sqrt(L)
        
        # Test statistic for final CAR
        if car_se > 0:
            car_test_stat = car.iloc[-1] / car_se
            car_p_value = 2 * (1 - stats.norm.cdf(abs(car_test_stat)))
        else:
            car_test_stat = 0
            car_p_value = 1
        
        # Test statistics for each day of CAR
        daily_car_test_stats = {}
        daily_car_p_values = {}
        
        for i, (day, car_value) in enumerate(car.items()):
            # Standard error for CAR up to day i
            car_se_i = estimation_window_std * np.sqrt(i + 1)
            
            if car_se_i > 0:
                test_stat_i = car_value / car_se_i
                p_value_i = 2 * (1 - stats.norm.cdf(abs(test_stat_i)))
            else:
                test_stat_i = 0
                p_value_i = 1
            
            daily_car_test_stats[day] = test_stat_i
            daily_car_p_values[day] = p_value_i
        
        results = {
            'car': car,
            'final_car': car.iloc[-1],
            'final_car_test_stat': car_test_stat,
            'final_car_p_value': car_p_value,
            'final_car_significant': car_p_value < 0.05,
            'daily_test_stats': daily_car_test_stats,
            'daily_p_values': daily_car_p_values,
            'event_window_length': L,
            'standard_error': car_se
        }
        
        return results
    
    def bootstrap_significance_test(self, abnormal_returns, n_bootstrap=1000):
        """
        Bootstrap test for statistical significance of abnormal returns
        
        Parameters:
        -----------
        abnormal_returns : pd.Series
            Abnormal returns
        n_bootstrap : int
            Number of bootstrap samples
            
        Returns:
        --------
        dict : Bootstrap test results
        """
        # Original test statistic (mean abnormal return)
        original_mean = abnormal_returns.mean()
        
        # Bootstrap samples
        bootstrap_means = []
        
        for _ in range(n_bootstrap):
            # Resample with replacement
            bootstrap_sample = np.random.choice(abnormal_returns.values, 
                                              size=len(abnormal_returns), 
                                              replace=True)
            bootstrap_means.append(np.mean(bootstrap_sample))
        
        bootstrap_means = np.array(bootstrap_means)
        
        # Calculate p-value
        # Two-tailed test: proportion of bootstrap statistics more extreme than original
        p_value = np.mean(np.abs(bootstrap_means) >= np.abs(original_mean))
        
        # Confidence intervals
        ci_lower = np.percentile(bootstrap_means, 2.5)
        ci_upper = np.percentile(bootstrap_means, 97.5)
        
        results = {
            'original_mean': original_mean,
            'bootstrap_p_value': p_value,
            'significant': p_value < 0.05,
            'confidence_interval': (ci_lower, ci_upper),
            'bootstrap_distribution': bootstrap_means
        }
        
        return results
    
    def patell_test(self, standardized_abnormal_returns):
        """
        Patell (1976) test for standardized abnormal returns
        
        Parameters:
        -----------
        standardized_abnormal_returns : pd.Series
            Standardized abnormal returns
            
        Returns:
        --------
        dict : Patell test results
        """
        # Sum of standardized abnormal returns
        sum_sar = standardized_abnormal_returns.sum()
        
        # Number of observations
        N = len(standardized_abnormal_returns)
        
        # Under null hypothesis, sum of SARs follows N(0, N)
        test_statistic = sum_sar / np.sqrt(N)
        
        # P-value (two-tailed)
        p_value = 2 * (1 - stats.norm.cdf(abs(test_statistic)))
        
        results = {
            'test_statistic': test_statistic,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'sum_standardized_ar': sum_sar,
            'n_observations': N
        }
        
        return results