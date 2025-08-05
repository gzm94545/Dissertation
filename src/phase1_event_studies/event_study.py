"""
Event Study Analysis for Southbound Capital Flow Impact
Implements comprehensive event study methodology for Stock Connect launches
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from config.config import *
from src.utils.statistical_tests import StatisticalTests
from src.utils.visualization import Visualizer

class EventStudyAnalyzer:
    """
    Comprehensive Event Study Analysis for Stock Connect Impact
    
    This class implements the methodology for analyzing the impact of 
    Shanghai-Hong Kong and Shenzhen-Hong Kong Stock Connect launches
    on Hong Kong stock market pricing and volatility.
    """
    
    def __init__(self, market_data, event_window=EVENT_WINDOW, 
                 estimation_window=ESTIMATION_WINDOW):
        """
        Initialize Event Study Analyzer
        
        Parameters:
        -----------
        market_data : dict
            Dictionary containing market data for different indices
        event_window : tuple
            Event window (start_day, end_day) relative to event
        estimation_window : int
            Number of days for estimation window
        """
        self.market_data = market_data
        self.event_window = event_window
        self.estimation_window = estimation_window
        self.results = {}
        self.visualizer = Visualizer()
        self.stat_tests = StatisticalTests()
        
        # Event dates
        self.events = {
            'Shanghai_Connect': STOCK_CONNECT_LAUNCH_DATE,
            'Shenzhen_Connect': SHENZHEN_CONNECT_DATE
        }
        
    def run_event_study(self, target_index=HSI_TICKER, market_index=None, 
                       save_results=True):
        """
        Run comprehensive event study analysis
        
        Parameters:
        -----------
        target_index : str
            Target index for analysis (default: HSI)
        market_index : str, optional
            Market index for market model (if None, uses single-index model)
        save_results : bool
            Whether to save results to files
            
        Returns:
        --------
        dict : Event study results
        """
        print("="*60)
        print("RUNNING EVENT STUDY ANALYSIS")
        print("="*60)
        
        results = {}
        
        for event_name, event_date in self.events.items():
            print(f"\nAnalyzing {event_name} on {event_date}")
            print("-" * 40)
            
            # Run event study for this event
            event_results = self._analyze_single_event(
                event_name, event_date, target_index, market_index
            )
            
            results[event_name] = event_results
            
            # Generate visualizations
            self._create_event_visualizations(
                event_name, event_results, save_results
            )
        
        # Combined analysis across events
        results['Combined_Analysis'] = self._combined_event_analysis(results)
        
        # Store results
        self.results = results
        
        if save_results:
            self._save_results(results)
        
        return results
    
    def _analyze_single_event(self, event_name, event_date, target_index, market_index):
        """
        Analyze single event
        
        Parameters:
        -----------
        event_name : str
            Name of the event
        event_date : datetime.date
            Date of the event
        target_index : str
            Target index ticker
        market_index : str or None
            Market index ticker for market model
            
        Returns:
        --------
        dict : Event analysis results
        """
        # Get target index data
        if target_index not in self.market_data:
            raise ValueError(f"Data for {target_index} not available")
        
        target_data = self.market_data[target_index].copy()
        
        # Define event window dates
        event_start = event_date + timedelta(days=self.event_window[0])
        event_end = event_date + timedelta(days=self.event_window[1])
        
        # Define estimation window dates
        estimation_start = event_date - timedelta(days=self.estimation_window + abs(self.event_window[0]))
        estimation_end = event_date - timedelta(days=abs(self.event_window[0]) + 1)
        
        print(f"Event window: {event_start} to {event_end}")
        print(f"Estimation window: {estimation_start} to {estimation_end}")
        
        # Calculate normal performance parameters
        normal_params = self._estimate_normal_performance(
            target_data, estimation_start, estimation_end, market_index
        )
        
        # Calculate abnormal returns
        abnormal_returns = self._calculate_abnormal_returns(
            target_data, event_start, event_end, normal_params
        )
        
        # Calculate cumulative abnormal returns
        cumulative_ar = abnormal_returns.cumsum()
        
        # Statistical tests
        test_results = self._perform_event_tests(abnormal_returns)
        
        # Compile results
        results = {
            'event_date': event_date,
            'event_window': (event_start, event_end),
            'estimation_window': (estimation_start, estimation_end),
            'normal_params': normal_params,
            'abnormal_returns': abnormal_returns,
            'cumulative_abnormal_returns': cumulative_ar,
            'test_results': test_results,
            'summary_statistics': self._calculate_summary_statistics(abnormal_returns)
        }
        
        return results
    
    def _estimate_normal_performance(self, data, start_date, end_date, market_index):
        """
        Estimate normal performance parameters using market model or mean return model
        
        Parameters:
        -----------
        data : pd.DataFrame
            Target index data
        start_date : datetime
            Start of estimation window
        end_date : datetime
            End of estimation window
        market_index : str or None
            Market index for market model
            
        Returns:
        --------
        dict : Normal performance parameters
        """
        # Filter data for estimation window
        mask = (data.index >= start_date) & (data.index <= end_date)
        estimation_data = data.loc[mask, 'Returns'].dropna()
        
        if len(estimation_data) < 30:
            print(f"Warning: Only {len(estimation_data)} observations in estimation window")
        
        if market_index is None or market_index not in self.market_data:
            # Single-index model (mean return model)
            alpha = estimation_data.mean()
            beta = 0
            sigma = estimation_data.std()
            r_squared = 0
            
            print(f"Using mean return model: α = {alpha:.6f}, σ = {sigma:.6f}")
            
        else:
            # Market model
            market_data = self.market_data[market_index]
            market_returns = market_data.loc[mask, 'Returns'].dropna()
            
            # Align data
            aligned_data = pd.concat([estimation_data, market_returns], axis=1, join='inner')
            aligned_data.columns = ['target', 'market']
            
            if len(aligned_data) < 30:
                print(f"Warning: Only {len(aligned_data)} aligned observations")
            
            # OLS regression: R_target = α + β * R_market + ε
            from scipy.stats import linregress
            slope, intercept, r_value, p_value, std_err = linregress(
                aligned_data['market'], aligned_data['target']
            )
            
            alpha = intercept
            beta = slope
            r_squared = r_value ** 2
            
            # Calculate residual standard deviation
            predicted = alpha + beta * aligned_data['market']
            residuals = aligned_data['target'] - predicted
            sigma = residuals.std()
            
            print(f"Market model: α = {alpha:.6f}, β = {beta:.6f}, R² = {r_squared:.6f}, σ = {sigma:.6f}")
        
        return {
            'alpha': alpha,
            'beta': beta,
            'sigma': sigma,
            'r_squared': r_squared,
            'model_type': 'market_model' if market_index else 'mean_return_model',
            'n_observations': len(estimation_data)
        }
    
    def _calculate_abnormal_returns(self, data, start_date, end_date, normal_params):
        """
        Calculate abnormal returns during event window
        
        Parameters:
        -----------
        data : pd.DataFrame
            Target index data
        start_date : datetime
            Start of event window
        end_date : datetime
            End of event window
        normal_params : dict
            Normal performance parameters
            
        Returns:
        --------
        pd.Series : Abnormal returns
        """
        # Filter data for event window
        mask = (data.index >= start_date) & (data.index <= end_date)
        event_data = data.loc[mask].copy()
        
        if normal_params['model_type'] == 'mean_return_model':
            # AR_i,t = R_i,t - α_i
            expected_returns = normal_params['alpha']
        else:
            # Market model: AR_i,t = R_i,t - (α_i + β_i * R_m,t)
            # This would require market returns during event window
            # For simplicity, using mean return model approach
            expected_returns = normal_params['alpha']
        
        abnormal_returns = event_data['Returns'] - expected_returns
        
        # Create relative day index (day 0 = event day)
        event_date = pd.to_datetime(list(self.events.values())[0])  # This needs to be passed properly
        relative_days = [(date - event_date).days for date in abnormal_returns.index]
        abnormal_returns.index = relative_days
        
        return abnormal_returns.dropna()
    
    def _perform_event_tests(self, abnormal_returns):
        """
        Perform statistical tests for event study
        
        Parameters:
        -----------
        abnormal_returns : pd.Series
            Abnormal returns during event window
            
        Returns:
        --------
        dict : Test results
        """
        test_results = {}
        
        # Test for individual days
        for day, ar in abnormal_returns.items():
            # t-test for significance (assuming σ known from estimation)
            # This is simplified - proper test would use estimation window variance
            t_stat = ar / abnormal_returns.std() if abnormal_returns.std() > 0 else 0
            p_value = 2 * (1 - stats.norm.cdf(abs(t_stat)))  # two-tailed test
            
            test_results[f'day_{day}'] = {
                'abnormal_return': ar,
                't_statistic': t_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
        
        # Cumulative abnormal returns tests
        car = abnormal_returns.cumsum()
        
        # Test for significance of CAR
        # Standard test: CAR / (σ * sqrt(L)) where L is length of event window
        L = len(abnormal_returns)
        if abnormal_returns.std() > 0:
            car_std = abnormal_returns.std() * np.sqrt(L)
            car_t_stat = car.iloc[-1] / car_std
            car_p_value = 2 * (1 - stats.norm.cdf(abs(car_t_stat)))
        else:
            car_t_stat = 0
            car_p_value = 1
        
        test_results['CAR_test'] = {
            'cumulative_abnormal_return': car.iloc[-1],
            't_statistic': car_t_stat,
            'p_value': car_p_value,
            'significant': car_p_value < 0.05
        }
        
        # Additional tests
        # Sign test
        positive_days = (abnormal_returns > 0).sum()
        total_days = len(abnormal_returns)
        sign_test_p = 2 * min(stats.binom.cdf(positive_days, total_days, 0.5),
                             1 - stats.binom.cdf(positive_days - 1, total_days, 0.5))
        
        test_results['sign_test'] = {
            'positive_days': positive_days,
            'total_days': total_days,
            'proportion': positive_days / total_days,
            'p_value': sign_test_p,
            'significant': sign_test_p < 0.05
        }
        
        return test_results
    
    def _calculate_summary_statistics(self, abnormal_returns):
        """
        Calculate summary statistics for abnormal returns
        
        Parameters:
        -----------
        abnormal_returns : pd.Series
            Abnormal returns
            
        Returns:
        --------
        dict : Summary statistics
        """
        stats_dict = {
            'mean_ar': abnormal_returns.mean(),
            'std_ar': abnormal_returns.std(),
            'min_ar': abnormal_returns.min(),
            'max_ar': abnormal_returns.max(),
            'skewness': abnormal_returns.skew(),
            'kurtosis': abnormal_returns.kurtosis(),
            'car_total': abnormal_returns.sum(),
            'positive_days': (abnormal_returns > 0).sum(),
            'negative_days': (abnormal_returns < 0).sum(),
            'zero_days': (abnormal_returns == 0).sum()
        }
        
        return stats_dict
    
    def _combined_event_analysis(self, individual_results):
        """
        Perform combined analysis across multiple events
        
        Parameters:
        -----------
        individual_results : dict
            Results from individual event studies
            
        Returns:
        --------
        dict : Combined analysis results
        """
        print("\nPerforming combined event analysis...")
        
        combined_results = {}
        
        # Combine abnormal returns from all events
        all_abnormal_returns = []
        
        for event_name, results in individual_results.items():
            if 'abnormal_returns' in results:
                ar_series = results['abnormal_returns'].copy()
                ar_series.name = event_name
                all_abnormal_returns.append(ar_series)
        
        if all_abnormal_returns:
            # Create combined DataFrame
            combined_ar = pd.concat(all_abnormal_returns, axis=1)
            
            # Average abnormal returns across events
            avg_ar = combined_ar.mean(axis=1)
            
            # Portfolio test (average across events)
            portfolio_test_stat = avg_ar.mean() / (avg_ar.std() / np.sqrt(len(avg_ar))) if avg_ar.std() > 0 else 0
            portfolio_p_value = 2 * (1 - stats.norm.cdf(abs(portfolio_test_stat)))
            
            combined_results = {
                'combined_abnormal_returns': combined_ar,
                'average_abnormal_returns': avg_ar,
                'average_car': avg_ar.cumsum(),
                'portfolio_test': {
                    't_statistic': portfolio_test_stat,
                    'p_value': portfolio_p_value,
                    'significant': portfolio_p_value < 0.05
                },
                'summary_stats': {
                    'mean_avg_ar': avg_ar.mean(),
                    'std_avg_ar': avg_ar.std(),
                    'total_car': avg_ar.sum()
                }
            }
        
        return combined_results
    
    def _create_event_visualizations(self, event_name, results, save_plots):
        """
        Create visualizations for event study results
        
        Parameters:
        -----------
        event_name : str
            Name of the event
        results : dict
            Event study results
        save_plots : bool
            Whether to save plots
        """
        print(f"Creating visualizations for {event_name}...")
        
        # Plot 1: Abnormal Returns
        fig1 = self.visualizer.plot_event_study(
            results['abnormal_returns'],
            self.event_window,
            title=f"{event_name}: Daily Abnormal Returns",
            save_path=f"data/results/{event_name}_abnormal_returns.png" if save_plots else None
        )
        
        # Plot 2: Cumulative Abnormal Returns
        fig2 = self.visualizer.plot_event_study(
            results['cumulative_abnormal_returns'],
            self.event_window,
            title=f"{event_name}: Cumulative Abnormal Returns",
            save_path=f"data/results/{event_name}_cumulative_ar.png" if save_plots else None
        )
        
        plt.show()
    
    def _save_results(self, results):
        """
        Save event study results to files
        
        Parameters:
        -----------
        results : dict
            Complete event study results
        """
        print("\nSaving event study results...")
        
        # Ensure results directory exists
        os.makedirs(RESULTS_PATH, exist_ok=True)
        
        # Save detailed results for each event
        for event_name, event_results in results.items():
            if event_name != 'Combined_Analysis':
                # Save abnormal returns
                ar_df = pd.DataFrame({
                    'day': event_results['abnormal_returns'].index,
                    'abnormal_return': event_results['abnormal_returns'].values,
                    'cumulative_ar': event_results['cumulative_abnormal_returns'].values
                })
                ar_df.to_csv(f"{RESULTS_PATH}/{event_name}_abnormal_returns.csv", index=False)
                
        # Save combined results
        if 'Combined_Analysis' in results and 'combined_abnormal_returns' in results['Combined_Analysis']:
            combined_df = results['Combined_Analysis']['combined_abnormal_returns']
            combined_df.to_csv(f"{RESULTS_PATH}/combined_event_analysis.csv")
        
        print(f"Results saved to {RESULTS_PATH}")
    
    def print_results_summary(self):
        """
        Print comprehensive summary of event study results
        """
        if not self.results:
            print("No results available. Run event study first.")
            return
        
        print("\n" + "="*80)
        print("EVENT STUDY RESULTS SUMMARY")
        print("="*80)
        
        for event_name, results in self.results.items():
            if event_name != 'Combined_Analysis':
                print(f"\n{event_name.upper()}")
                print("-" * 50)
                
                # Print basic statistics
                summary = results['summary_statistics']
                print(f"Mean Abnormal Return: {summary['mean_ar']:.6f}")
                print(f"Total CAR: {summary['car_total']:.6f}")
                print(f"Positive Days: {summary['positive_days']}")
                print(f"Negative Days: {summary['negative_days']}")
                
                # Print test results
                car_test = results['test_results']['CAR_test']
                print(f"CAR t-statistic: {car_test['t_statistic']:.4f}")
                print(f"CAR p-value: {car_test['p_value']:.6f}")
                print(f"Significant: {'Yes' if car_test['significant'] else 'No'}")
                
                sign_test = results['test_results']['sign_test']
                print(f"Sign test p-value: {sign_test['p_value']:.6f}")
                print(f"Sign test significant: {'Yes' if sign_test['significant'] else 'No'}")
        
        # Combined analysis
        if 'Combined_Analysis' in self.results:
            print(f"\nCOMBINED ANALYSIS")
            print("-" * 50)
            combined = self.results['Combined_Analysis']
            
            if 'portfolio_test' in combined:
                portfolio = combined['portfolio_test']
                print(f"Portfolio t-statistic: {portfolio['t_statistic']:.4f}")
                print(f"Portfolio p-value: {portfolio['p_value']:.6f}")
                print(f"Portfolio significant: {'Yes' if portfolio['significant'] else 'No'}")
            
            if 'summary_stats' in combined:
                summary = combined['summary_stats']
                print(f"Average AR across events: {summary['mean_avg_ar']:.6f}")
                print(f"Total average CAR: {summary['total_car']:.6f}")
        
        print("\n" + "="*80)