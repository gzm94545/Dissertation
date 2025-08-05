"""
Event Study Analysis - Phase 1
Analysis of Stock Connect launch dates impact on Hong Kong Stock Market
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class EventStudyAnalysis:
    """
    Comprehensive Event Study Analysis for Stock Connect Launch Events
    """
    
    def __init__(self, event_dates, estimation_window=120, event_window=(-30, 30)):
        """
        Initialize Event Study Analysis
        
        Parameters:
        -----------
        event_dates : dict
            Dictionary with event names and dates
        estimation_window : int
            Number of days for market model estimation (default: 120)
        event_window : tuple
            Event window as (start_day, end_day) relative to event (default: (-30, 30))
        """
        self.event_dates = event_dates
        self.estimation_window = estimation_window
        self.event_window = event_window
        self.results = {}
        
    def prepare_event_data(self, stock_data, market_data, event_name, event_date):
        """
        Prepare data for event study analysis
        
        Parameters:
        -----------
        stock_data : pandas.Series
            Daily stock price data
        market_data : pandas.Series  
            Daily market index data
        event_name : str
            Name of the event
        event_date : datetime
            Date of the event
            
        Returns:
        --------
        dict
            Prepared data for event study
        """
        # Ensure data is aligned
        combined_data = pd.DataFrame({
            'stock': stock_data,
            'market': market_data
        }).dropna()
        
        # Calculate returns
        combined_data['stock_return'] = combined_data['stock'].pct_change()
        combined_data['market_return'] = combined_data['market'].pct_change()
        
        # Remove first row with NaN returns
        combined_data = combined_data.dropna()
        
        # Define estimation period (ends 31 days before event)
        estimation_end = event_date - timedelta(days=31)
        estimation_start = estimation_end - timedelta(days=self.estimation_window)
        
        # Define event period
        event_start = event_date + timedelta(days=self.event_window[0])
        event_end = event_date + timedelta(days=self.event_window[1])
        
        # Filter data
        estimation_data = combined_data[
            (combined_data.index >= estimation_start) & 
            (combined_data.index <= estimation_end)
        ]
        
        event_data = combined_data[
            (combined_data.index >= event_start) & 
            (combined_data.index <= event_end)
        ]
        
        return {
            'estimation_data': estimation_data,
            'event_data': event_data,
            'event_date': event_date,
            'event_name': event_name
        }
    
    def estimate_market_model(self, estimation_data):
        """
        Estimate market model parameters using OLS
        
        Parameters:
        -----------
        estimation_data : pandas.DataFrame
            Data for estimation period
            
        Returns:
        --------
        dict
            Market model parameters and statistics
        """
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score
        
        # Prepare data
        X = estimation_data['market_return'].values.reshape(-1, 1)
        y = estimation_data['stock_return'].values
        
        # Estimate model
        model = LinearRegression()
        model.fit(X, y)
        
        # Calculate statistics
        y_pred = model.predict(X)
        residuals = y - y_pred
        
        alpha = model.intercept_
        beta = model.coef_[0]
        r_squared = r2_score(y, y_pred)
        residual_std = np.std(residuals, ddof=2)
        
        # t-statistics
        n = len(y)
        mse = np.sum(residuals**2) / (n - 2)
        var_beta = mse / np.sum((X.flatten() - np.mean(X))**2)
        t_stat_beta = beta / np.sqrt(var_beta)
        
        return {
            'alpha': alpha,
            'beta': beta,
            'r_squared': r_squared,
            'residual_std': residual_std,
            't_stat_beta': t_stat_beta,
            'n_observations': n
        }
    
    def calculate_abnormal_returns(self, event_data, market_model):
        """
        Calculate abnormal returns during event window
        
        Parameters:
        -----------
        event_data : pandas.DataFrame
            Event period data
        market_model : dict
            Market model parameters
            
        Returns:
        --------
        pandas.DataFrame
            Abnormal returns and statistics
        """
        # Calculate expected returns using market model
        expected_returns = (market_model['alpha'] + 
                          market_model['beta'] * event_data['market_return'])
        
        # Calculate abnormal returns
        abnormal_returns = event_data['stock_return'] - expected_returns
        
        # Create results DataFrame
        ar_data = pd.DataFrame({
            'date': event_data.index,
            'stock_return': event_data['stock_return'],
            'market_return': event_data['market_return'],
            'expected_return': expected_returns,
            'abnormal_return': abnormal_returns
        })
        
        # Calculate event time (days relative to event)
        event_date = self.event_dates[list(self.event_dates.keys())[0]]  # Get first event date
        ar_data['event_time'] = (ar_data['date'] - event_date).dt.days
        
        # Calculate t-statistics for abnormal returns
        ar_std = market_model['residual_std']
        ar_data['t_stat'] = ar_data['abnormal_return'] / ar_std
        ar_data['p_value'] = 2 * (1 - stats.t.cdf(np.abs(ar_data['t_stat']), 
                                                   market_model['n_observations'] - 2))
        
        # Calculate cumulative abnormal returns
        ar_data['cumulative_ar'] = ar_data['abnormal_return'].cumsum()
        
        return ar_data
    
    def test_significance(self, abnormal_returns):
        """
        Test statistical significance of abnormal returns
        
        Parameters:
        -----------
        abnormal_returns : pandas.DataFrame
            Abnormal returns data
            
        Returns:
        --------
        dict
            Statistical test results
        """
        # Individual day tests
        significant_days = abnormal_returns[abnormal_returns['p_value'] < 0.05]
        
        # Cumulative abnormal return test
        car_total = abnormal_returns['abnormal_return'].sum()
        car_variance = len(abnormal_returns) * (abnormal_returns['abnormal_return'].std())**2
        car_t_stat = car_total / np.sqrt(car_variance)
        car_p_value = 2 * (1 - stats.t.cdf(np.abs(car_t_stat), len(abnormal_returns) - 1))
        
        # Sign test
        positive_ar = (abnormal_returns['abnormal_return'] > 0).sum()
        total_ar = len(abnormal_returns)
        sign_test_stat = (positive_ar - 0.5 * total_ar) / np.sqrt(0.25 * total_ar)
        sign_p_value = 2 * (1 - stats.norm.cdf(np.abs(sign_test_stat)))
        
        # Rank test
        ranks = stats.rankdata(abnormal_returns['abnormal_return'])
        rank_sum = ranks.sum()
        expected_rank_sum = total_ar * (total_ar + 1) / 2
        rank_variance = total_ar * (total_ar + 1) * (2 * total_ar + 1) / 6
        rank_test_stat = (rank_sum - expected_rank_sum) / np.sqrt(rank_variance)
        rank_p_value = 2 * (1 - stats.norm.cdf(np.abs(rank_test_stat)))
        
        return {
            'significant_days': len(significant_days),
            'total_days': total_ar,
            'car_total': car_total,
            'car_t_stat': car_t_stat,
            'car_p_value': car_p_value,
            'sign_test_stat': sign_test_stat,
            'sign_p_value': sign_p_value,
            'rank_test_stat': rank_test_stat,
            'rank_p_value': rank_p_value,
            'positive_ar_days': positive_ar
        }
    
    def run_event_study(self, stock_data, market_data):
        """
        Run complete event study analysis for all events
        
        Parameters:
        -----------
        stock_data : pandas.Series or pandas.DataFrame
            Stock price data (HSI)
        market_data : pandas.Series or pandas.DataFrame
            Market benchmark data
            
        Returns:
        --------
        dict
            Complete event study results
        """
        print("Running Event Study Analysis...")
        print("="*50)
        
        # Convert to Series if DataFrame
        if isinstance(stock_data, pd.DataFrame):
            stock_data = stock_data.iloc[:, 0] if len(stock_data.columns) == 1 else stock_data['Adj Close']
        if isinstance(market_data, pd.DataFrame):
            market_data = market_data.iloc[:, 0] if len(market_data.columns) == 1 else market_data['Adj Close']
        
        all_results = {}
        
        for event_name, event_date in self.event_dates.items():
            print(f"\nAnalyzing {event_name} (Date: {event_date.strftime('%Y-%m-%d')})")
            
            # Prepare event data
            event_study_data = self.prepare_event_data(
                stock_data, market_data, event_name, event_date
            )
            
            if len(event_study_data['estimation_data']) < 50:
                print(f"  ✗ Insufficient estimation data for {event_name}")
                continue
                
            if len(event_study_data['event_data']) < 10:
                print(f"  ✗ Insufficient event data for {event_name}")
                continue
            
            # Estimate market model
            market_model = self.estimate_market_model(
                event_study_data['estimation_data']
            )
            
            print(f"  Market Model: α={market_model['alpha']:.6f}, β={market_model['beta']:.4f}, R²={market_model['r_squared']:.4f}")
            
            # Calculate abnormal returns
            abnormal_returns = self.calculate_abnormal_returns(
                event_study_data['event_data'], market_model
            )
            
            # Test significance
            significance_tests = self.test_significance(abnormal_returns)
            
            # Store results
            all_results[event_name] = {
                'market_model': market_model,
                'abnormal_returns': abnormal_returns,
                'significance_tests': significance_tests,
                'event_date': event_date
            }
            
            print(f"  ✓ CAR: {significance_tests['car_total']:.4f} (p={significance_tests['car_p_value']:.4f})")
            print(f"  ✓ Significant days: {significance_tests['significant_days']}/{significance_tests['total_days']}")
        
        self.results = all_results
        return all_results
    
    def plot_event_study_results(self, save_path=None):
        """
        Create comprehensive plots for event study results
        
        Parameters:
        -----------
        save_path : str, optional
            Path to save the plots
        """
        if not self.results:
            print("No results to plot. Run event study first.")
            return
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Event Study Analysis: Stock Connect Launch Impact', fontsize=16, fontweight='bold')
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        for i, (event_name, results) in enumerate(self.results.items()):
            color = colors[i % len(colors)]
            ar_data = results['abnormal_returns']
            
            # Plot 1: Abnormal Returns
            axes[0, 0].plot(ar_data['event_time'], ar_data['abnormal_return'], 
                           marker='o', markersize=3, label=event_name, color=color, alpha=0.7)
            axes[0, 0].axvline(x=0, color='red', linestyle='--', alpha=0.7)
            axes[0, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
            axes[0, 0].set_title('Daily Abnormal Returns')
            axes[0, 0].set_xlabel('Event Time (days)')
            axes[0, 0].set_ylabel('Abnormal Return')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Plot 2: Cumulative Abnormal Returns
            axes[0, 1].plot(ar_data['event_time'], ar_data['cumulative_ar'], 
                           marker='s', markersize=3, label=event_name, color=color, linewidth=2)
            axes[0, 1].axvline(x=0, color='red', linestyle='--', alpha=0.7)
            axes[0, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
            axes[0, 1].set_title('Cumulative Abnormal Returns (CAR)')
            axes[0, 1].set_xlabel('Event Time (days)')
            axes[0, 1].set_ylabel('Cumulative Abnormal Return')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Statistical Significance Distribution
        sig_data = []
        for event_name, results in self.results.items():
            sig_tests = results['significance_tests']
            sig_data.append({
                'Event': event_name,
                'CAR': sig_tests['car_total'],
                'CAR_p_value': sig_tests['car_p_value'],
                'Significant_Days': sig_tests['significant_days'],
                'Total_Days': sig_tests['total_days']
            })
        
        sig_df = pd.DataFrame(sig_data)
        
        # Bar plot of CAR values
        bars = axes[1, 0].bar(sig_df['Event'], sig_df['CAR'], 
                             color=['green' if p < 0.05 else 'orange' for p in sig_df['CAR_p_value']])
        axes[1, 0].set_title('Cumulative Abnormal Returns by Event')
        axes[1, 0].set_ylabel('CAR')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Add p-value annotations
        for i, (bar, p_val) in enumerate(zip(bars, sig_df['CAR_p_value'])):
            height = bar.get_height()
            axes[1, 0].annotate(f'p={p_val:.3f}',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3),  # 3 points vertical offset
                               textcoords="offset points",
                               ha='center', va='bottom', fontsize=8)
        
        # Plot 4: Significance Ratio
        sig_ratio = sig_df['Significant_Days'] / sig_df['Total_Days']
        bars2 = axes[1, 1].bar(sig_df['Event'], sig_ratio, color='skyblue')
        axes[1, 1].set_title('Proportion of Statistically Significant Days')
        axes[1, 1].set_ylabel('Proportion')
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Add percentage annotations
        for bar, ratio in zip(bars2, sig_ratio):
            height = bar.get_height()
            axes[1, 1].annotate(f'{ratio*100:.1f}%',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3),
                               textcoords="offset points",
                               ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Event study plots saved to {save_path}")
        
        plt.show()
    
    def generate_summary_report(self):
        """
        Generate comprehensive summary report of event study results
        
        Returns:
        --------
        dict
            Summary statistics and interpretation
        """
        if not self.results:
            print("No results available. Run event study first.")
            return {}
        
        print("\n" + "="*60)
        print("EVENT STUDY ANALYSIS - SUMMARY REPORT")
        print("="*60)
        
        summary = {
            'overall_statistics': {},
            'individual_events': {},
            'interpretation': []
        }
        
        # Overall statistics
        all_cars = [results['significance_tests']['car_total'] for results in self.results.values()]
        all_p_values = [results['significance_tests']['car_p_value'] for results in self.results.values()]
        significant_events = sum(1 for p in all_p_values if p < 0.05)
        
        summary['overall_statistics'] = {
            'total_events_analyzed': len(self.results),
            'significant_events': significant_events,
            'average_car': np.mean(all_cars),
            'median_car': np.median(all_cars),
            'car_std': np.std(all_cars)
        }
        
        print(f"Total Events Analyzed: {len(self.results)}")
        print(f"Statistically Significant Events: {significant_events}/{len(self.results)}")
        print(f"Average CAR: {np.mean(all_cars):.4f}")
        print(f"CAR Standard Deviation: {np.std(all_cars):.4f}")
        
        # Individual event details
        print("\nINDIVIDUAL EVENT RESULTS:")
        print("-" * 40)
        
        for event_name, results in self.results.items():
            sig_tests = results['significance_tests']
            market_model = results['market_model']
            
            summary['individual_events'][event_name] = {
                'event_date': results['event_date'].strftime('%Y-%m-%d'),
                'car': sig_tests['car_total'],
                'car_p_value': sig_tests['car_p_value'],
                'beta': market_model['beta'],
                'r_squared': market_model['r_squared'],
                'significant_days': sig_tests['significant_days'],
                'total_days': sig_tests['total_days']
            }
            
            print(f"\n{event_name} ({results['event_date'].strftime('%Y-%m-%d')}):")
            print(f"  CAR: {sig_tests['car_total']:.4f} (p-value: {sig_tests['car_p_value']:.4f})")
            print(f"  Market Beta: {market_model['beta']:.4f}")
            print(f"  Model R²: {market_model['r_squared']:.4f}")
            print(f"  Significant Days: {sig_tests['significant_days']}/{sig_tests['total_days']}")
            
            # Interpretation
            if sig_tests['car_p_value'] < 0.05:
                direction = "positive" if sig_tests['car_total'] > 0 else "negative"
                print(f"  → Statistically significant {direction} impact detected")
                summary['interpretation'].append(f"{event_name}: Significant {direction} impact")
            else:
                print(f"  → No statistically significant impact detected")
                summary['interpretation'].append(f"{event_name}: No significant impact")
        
        # Economic interpretation
        print("\nECONOMIC INTERPRETATION:")
        print("-" * 25)
        
        if significant_events > 0:
            avg_significant_car = np.mean([results['significance_tests']['car_total'] 
                                         for results in self.results.values() 
                                         if results['significance_tests']['car_p_value'] < 0.05])
            
            print(f"• Stock Connect launches show measurable market impact")
            print(f"• Average significant CAR: {avg_significant_car:.4f}")
            
            if avg_significant_car > 0:
                print(f"• Overall positive market reaction suggests improved market integration")
            else:
                print(f"• Overall negative market reaction may indicate initial uncertainty")
        else:
            print(f"• No statistically significant market reactions detected")
            print(f"• This could indicate efficient market expectations or limited impact")
        
        return summary