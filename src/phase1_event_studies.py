"""
Phase 1: Event Studies Analysis
Analyzes immediate market reactions to Stock Connect policy changes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
import warnings
warnings.filterwarnings('ignore')

class EventStudy:
    """
    Comprehensive event study analysis for Stock Connect policy changes
    """
    
    def __init__(self, data, event_dates, estimation_window=120, event_window=10):
        """
        Initialize event study
        
        Parameters:
        -----------
        data : pd.DataFrame
            Panel data with columns: ['date', 'stock_id', 'returns', 'market_returns']
        event_dates : dict
            Dictionary of event dates with descriptions
        estimation_window : int
            Number of days for estimation window (default: 120)
        event_window : int
            Number of days for event window (default: 10)
        """
        self.data = data
        self.event_dates = event_dates
        self.estimation_window = estimation_window
        self.event_window = event_window
        self.results = {}
        
    def calculate_abnormal_returns(self, stock_data, event_date):
        """
        Calculate abnormal returns for a single stock
        
        Parameters:
        -----------
        stock_data : pd.DataFrame
            Stock-specific data with returns and market returns
        event_date : pd.Timestamp
            Event date
            
        Returns:
        --------
        pd.Series : Abnormal returns for event window
        """
        # Define windows
        event_start = event_date - pd.Timedelta(days=self.event_window)
        event_end = event_date + pd.Timedelta(days=self.event_window)
        est_start = event_date - pd.Timedelta(days=self.estimation_window + self.event_window)
        est_end = event_date - pd.Timedelta(days=self.event_window + 1)
        
        # Estimation period data
        est_data = stock_data[(stock_data['date'] >= est_start) & 
                             (stock_data['date'] <= est_end)].copy()
        
        # Market model estimation
        if len(est_data) > 30:  # Minimum observations required
            X = sm.add_constant(est_data['market_returns'])
            model = OLS(est_data['returns'], X).fit()
            alpha, beta = model.params
            
            # Event period data
            event_data = stock_data[(stock_data['date'] >= event_start) & 
                                   (stock_data['date'] <= event_end)].copy()
            
            # Calculate abnormal returns
            event_data['expected_returns'] = alpha + beta * event_data['market_returns']
            event_data['abnormal_returns'] = event_data['returns'] - event_data['expected_returns']
            
            return event_data[['date', 'abnormal_returns']]
        
        return pd.DataFrame()
    
    def run_event_study(self):
        """
        Run complete event study analysis
        """
        all_ar = []
        
        for event_name, event_date in self.event_dates.items():
            print(f"Processing event: {event_name}")
            
            # Calculate abnormal returns for all stocks
            for stock_id in self.data['stock_id'].unique():
                stock_data = self.data[self.data['stock_id'] == stock_id].copy()
                ar_data = self.calculate_abnormal_returns(stock_data, event_date)
                
                if not ar_data.empty:
                    ar_data['event_name'] = event_name
                    ar_data['stock_id'] = stock_id
                    all_ar.append(ar_data)
            
            # Aggregate results
            if all_ar:
                event_results = pd.concat(all_ar, ignore_index=True)
                self._analyze_event_results(event_results, event_name)
    
    def _analyze_event_results(self, event_results, event_name):
        """
        Analyze results for a specific event
        """
        # Calculate cumulative abnormal returns
        event_results['days_from_event'] = (event_results['date'] - 
                                          pd.to_datetime(self.event_dates[event_name])).dt.days
        
        # Aggregate across stocks
        car_by_day = event_results.groupby('days_from_event')['abnormal_returns'].agg([
            'mean', 'std', 'count'
        ]).reset_index()
        
        car_by_day['t_stat'] = car_by_day['mean'] / (car_by_day['std'] / np.sqrt(car_by_day['count']))
        car_by_day['p_value'] = 2 * (1 - stats.t.cdf(abs(car_by_day['t_stat']), car_by_day['count'] - 1))
        
        # Store results
        self.results[event_name] = {
            'daily_car': car_by_day,
            'event_results': event_results
        }
    
    def plot_event_study_results(self, event_name):
        """
        Plot event study results
        """
        if event_name not in self.results:
            print(f"No results found for event: {event_name}")
            return
        
        results = self.results[event_name]['daily_car']
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot cumulative abnormal returns
        ax1.plot(results['days_from_event'], results['mean'], 'b-', linewidth=2)
        ax1.fill_between(results['days_from_event'], 
                        results['mean'] - 1.96 * results['std'] / np.sqrt(results['count']),
                        results['mean'] + 1.96 * results['std'] / np.sqrt(results['count']),
                        alpha=0.3, color='blue')
        ax1.axhline(y=0, color='red', linestyle='--', alpha=0.7)
        ax1.axvline(x=0, color='red', linestyle='--', alpha=0.7)
        ax1.set_title(f'Cumulative Abnormal Returns: {event_name}')
        ax1.set_xlabel('Days from Event')
        ax1.set_ylabel('Cumulative Abnormal Returns')
        ax1.grid(True, alpha=0.3)
        
        # Plot t-statistics
        ax2.bar(results['days_from_event'], results['t_stat'], 
                color=['red' if p < 0.05 else 'blue' for p in results['p_value']])
        ax2.axhline(y=1.96, color='red', linestyle='--', alpha=0.7)
        ax2.axhline(y=-1.96, color='red', linestyle='--', alpha=0.7)
        ax2.set_title(f'T-Statistics: {event_name}')
        ax2.set_xlabel('Days from Event')
        ax2.set_ylabel('T-Statistic')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def cross_sectional_analysis(self, stock_characteristics):
        """
        Cross-sectional analysis of cumulative abnormal returns
        
        Parameters:
        -----------
        stock_characteristics : pd.DataFrame
            Stock characteristics data with columns: ['stock_id', 'market_cap', 'beta', 'liquidity']
        """
        all_car = []
        
        for event_name in self.event_dates.keys():
            if event_name in self.results:
                event_data = self.results[event_name]['event_results']
                
                # Calculate CAR for each stock
                car_by_stock = event_data.groupby('stock_id')['abnormal_returns'].sum().reset_index()
                car_by_stock['event_name'] = event_name
                all_car.append(car_by_stock)
        
        if all_car:
            car_df = pd.concat(all_car, ignore_index=True)
            
            # Merge with stock characteristics
            car_df = car_df.merge(stock_characteristics, on='stock_id', how='left')
            
            # Cross-sectional regression
            for event_name in car_df['event_name'].unique():
                event_car = car_df[car_df['event_name'] == event_name]
                
                # Prepare variables
                X = sm.add_constant(event_car[['market_cap', 'beta', 'liquidity']])
                y = event_car['abnormal_returns']
                
                # Run regression
                model = OLS(y, X).fit()
                
                print(f"\nCross-sectional Analysis for {event_name}:")
                print(model.summary())
                
                # Store results
                self.results[event_name]['cross_sectional'] = model

def create_sample_data():
    """
    Create sample data for demonstration
    """
    # Sample event dates
    event_dates = {
        'Shanghai-Hong Kong Stock Connect': '2014-11-17',
        'Shenzhen-Hong Kong Stock Connect': '2016-12-05',
        'ETF Connect': '2022-04-11'
    }
    
    # Convert to datetime
    event_dates = {k: pd.to_datetime(v) for k, v in event_dates.items()}
    
    # Create sample panel data
    np.random.seed(42)
    dates = pd.date_range('2014-01-01', '2024-01-01', freq='D')
    stocks = [f'STOCK_{i}' for i in range(1, 51)]
    
    data = []
    for stock in stocks:
        for date in dates:
            # Generate returns with some correlation to market
            market_return = np.random.normal(0.0005, 0.02)
            stock_return = market_return + np.random.normal(0.0002, 0.015)
            
            data.append({
                'date': date,
                'stock_id': stock,
                'returns': stock_return,
                'market_returns': market_return
            })
    
    return pd.DataFrame(data), event_dates

def main():
    """
    Main execution function
    """
    print("Phase 1: Event Studies Analysis")
    print("=" * 50)
    
    # Create sample data
    data, event_dates = create_sample_data()
    
    # Initialize event study
    event_study = EventStudy(data, event_dates)
    
    # Run event study
    print("Running event study analysis...")
    event_study.run_event_study()
    
    # Plot results for each event
    for event_name in event_dates.keys():
        event_study.plot_event_study_results(event_name)
    
    # Cross-sectional analysis (with sample characteristics)
    stock_characteristics = pd.DataFrame({
        'stock_id': [f'STOCK_{i}' for i in range(1, 51)],
        'market_cap': np.random.lognormal(10, 1, 50),
        'beta': np.random.normal(1, 0.3, 50),
        'liquidity': np.random.uniform(0.1, 1.0, 50)
    })
    
    event_study.cross_sectional_analysis(stock_characteristics)
    
    print("\nEvent study analysis completed!")
    return event_study

if __name__ == "__main__":
    event_study = main()