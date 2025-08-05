"""
Phase 1: Event Studies Analysis
Analysis of Southbound Capital Flow impact on Hong Kong Stock Market
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import het_breuschpagan
import warnings
warnings.filterwarnings('ignore')

class EventStudyAnalysis:
    """
    Comprehensive event study analysis for Stock Connect policy changes
    """
    
    def __init__(self, data_path=None):
        """
        Initialize event study analysis
        
        Parameters:
        -----------
        data_path : str, optional
            Path to data file containing market returns and event dates
        """
        self.data = None
        self.events = self._define_events()
        self.results = {}
        
        if data_path:
            self.load_data(data_path)
    
    def _define_events(self):
        """
        Define key Stock Connect events for analysis
        """
        events = {
            'shanghai_connect': {
                'date': '2014-11-17',
                'description': 'Shanghai-Hong Kong Stock Connect Launch',
                'event_window': (-10, 10),
                'estimation_window': (-120, -11)
            },
            'shenzhen_connect': {
                'date': '2016-12-05',
                'description': 'Shenzhen-Hong Kong Stock Connect Launch',
                'event_window': (-10, 10),
                'estimation_window': (-120, -11)
            },
            'etf_connect': {
                'date': '2022-04-11',
                'description': 'ETF Connect Launch',
                'event_window': (-10, 10),
                'estimation_window': (-120, -11)
            }
        }
        return events
    
    def load_data(self, data_path):
        """
        Load market data for event study analysis
        
        Parameters:
        -----------
        data_path : str
            Path to CSV file containing:
            - Date: Trading dates
            - HSI_Return: HSI daily returns
            - Market_Return: Market index returns
            - Southbound_Flow: Daily southbound flows
            - Volume: Trading volume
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
        
        # Generate realistic market data
        market_returns = np.random.normal(0.0005, 0.015, n)
        hsi_returns = market_returns + np.random.normal(0, 0.005, n)
        southbound_flows = np.random.normal(1000, 500, n)
        volume = np.random.normal(1000000, 200000, n)
        
        self.data = pd.DataFrame({
            'HSI_Return': hsi_returns,
            'Market_Return': market_returns,
            'Southbound_Flow': southbound_flows,
            'Volume': volume
        }, index=dates)
        
        print("Sample data created for demonstration")
    
    def estimate_market_model(self, stock_returns, market_returns, estimation_window):
        """
        Estimate market model for abnormal return calculation
        
        Parameters:
        -----------
        stock_returns : pd.Series
            Stock returns series
        market_returns : pd.Series
            Market returns series
        estimation_window : tuple
            (start_day, end_day) relative to event
        
        Returns:
        --------
        dict: Estimated parameters and model statistics
        """
        # Extract estimation period data
        est_start, est_end = estimation_window
        est_data = stock_returns.iloc[est_start:est_end]
        est_market = market_returns.iloc[est_start:est_end]
        
        # Fit market model
        model = OLS(est_data, est_market).fit()
        
        return {
            'alpha': model.params[0],
            'beta': model.params[0],
            'r_squared': model.rsquared,
            'residuals': model.resid,
            'model': model
        }
    
    def calculate_abnormal_returns(self, event_name):
        """
        Calculate abnormal returns for a specific event
        
        Parameters:
        -----------
        event_name : str
            Name of the event to analyze
        
        Returns:
        --------
        dict: Abnormal returns and statistics
        """
        event = self.events[event_name]
        event_date = pd.to_datetime(event['date'])
        
        # Find event index
        event_idx = self.data.index.get_loc(event_date)
        
        # Extract windows
        est_start, est_end = event['estimation_window']
        evt_start, evt_end = event['event_window']
        
        # Get data windows
        estimation_data = self.data.iloc[event_idx + est_start:event_idx + est_end]
        event_data = self.data.iloc[event_idx + evt_start:event_idx + evt_end + 1]
        
        # Estimate market model
        market_model = self.estimate_market_model(
            estimation_data['HSI_Return'],
            estimation_data['Market_Return'],
            (0, len(estimation_data))
        )
        
        # Calculate abnormal returns
        predicted_returns = (market_model['alpha'] + 
                           market_model['beta'] * event_data['Market_Return'])
        abnormal_returns = event_data['HSI_Return'] - predicted_returns
        
        # Calculate cumulative abnormal returns
        car = abnormal_returns.cumsum()
        
        # Statistical tests
        t_stat = stats.ttest_1samp(abnormal_returns, 0)
        
        return {
            'abnormal_returns': abnormal_returns,
            'cumulative_abnormal_returns': car,
            't_statistic': t_stat.statistic,
            'p_value': t_stat.pvalue,
            'event_window': event['event_window'],
            'event_date': event_date
        }
    
    def run_all_event_studies(self):
        """
        Run event study analysis for all defined events
        
        Returns:
        --------
        dict: Results for all events
        """
        results = {}
        
        for event_name in self.events.keys():
            print(f"Analyzing event: {self.events[event_name]['description']}")
            try:
                results[event_name] = self.calculate_abnormal_returns(event_name)
            except Exception as e:
                print(f"Error analyzing {event_name}: {e}")
                results[event_name] = None
        
        self.results = results
        return results
    
    def plot_event_study_results(self, event_name=None):
        """
        Plot event study results
        
        Parameters:
        -----------
        event_name : str, optional
            Specific event to plot. If None, plots all events
        """
        if event_name:
            events_to_plot = [event_name]
        else:
            events_to_plot = self.events.keys()
        
        fig, axes = plt.subplots(len(events_to_plot), 2, 
                                figsize=(15, 5*len(events_to_plot)))
        if len(events_to_plot) == 1:
            axes = axes.reshape(1, -1)
        
        for i, event in enumerate(events_to_plot):
            if event not in self.results or self.results[event] is None:
                continue
                
            result = self.results[event]
            event_window = result['event_window']
            days = range(event_window[0], event_window[1] + 1)
            
            # Plot abnormal returns
            axes[i, 0].plot(days, result['abnormal_returns'], 'b-', linewidth=2)
            axes[i, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
            axes[i, 0].axvline(x=0, color='g', linestyle='--', alpha=0.5)
            axes[i, 0].set_title(f'Abnormal Returns: {self.events[event]["description"]}')
            axes[i, 0].set_xlabel('Event Days')
            axes[i, 0].set_ylabel('Abnormal Returns')
            axes[i, 0].grid(True, alpha=0.3)
            
            # Plot cumulative abnormal returns
            axes[i, 1].plot(days, result['cumulative_abnormal_returns'], 'r-', linewidth=2)
            axes[i, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
            axes[i, 1].axvline(x=0, color='g', linestyle='--', alpha=0.5)
            axes[i, 1].set_title(f'Cumulative Abnormal Returns: {self.events[event]["description"]}')
            axes[i, 1].set_xlabel('Event Days')
            axes[i, 1].set_ylabel('Cumulative Abnormal Returns')
            axes[i, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def cross_sectional_analysis(self):
        """
        Perform cross-sectional analysis of abnormal returns
        """
        # This would typically use firm-specific characteristics
        # For demonstration, we'll use market-wide variables
        
        cross_section_results = {}
        
        for event_name, result in self.results.items():
            if result is None:
                continue
            
            # Use cumulative abnormal returns as dependent variable
            car = result['cumulative_abnormal_returns'].iloc[-1]  # Final CAR
            
            # Independent variables (market-wide for demonstration)
            event_date = result['event_date']
            event_idx = self.data.index.get_loc(event_date)
            
            # Pre-event characteristics
            pre_volatility = self.data['HSI_Return'].iloc[event_idx-30:event_idx].std()
            pre_volume = self.data['Volume'].iloc[event_idx-30:event_idx].mean()
            pre_flows = self.data['Southbound_Flow'].iloc[event_idx-30:event_idx].mean()
            
            cross_section_results[event_name] = {
                'CAR': car,
                'Pre_Volatility': pre_volatility,
                'Pre_Volume': pre_volume,
                'Pre_Flows': pre_flows,
                'T_Stat': result['t_statistic'],
                'P_Value': result['p_value']
            }
        
        return pd.DataFrame(cross_section_results).T
    
    def generate_report(self):
        """
        Generate comprehensive event study report
        """
        report = []
        report.append("=" * 60)
        report.append("EVENT STUDY ANALYSIS REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Summary statistics
        report.append("EVENT SUMMARY:")
        report.append("-" * 30)
        for event_name, event_info in self.events.items():
            report.append(f"Event: {event_info['description']}")
            report.append(f"Date: {event_info['date']}")
            report.append(f"Event Window: {event_info['event_window']}")
            report.append("")
        
        # Results summary
        report.append("RESULTS SUMMARY:")
        report.append("-" * 30)
        
        cross_section_df = self.cross_sectional_analysis()
        for event_name in self.events.keys():
            if event_name in cross_section_df.index:
                row = cross_section_df.loc[event_name]
                report.append(f"{self.events[event_name]['description']}:")
                report.append(f"  CAR: {row['CAR']:.4f}")
                report.append(f"  T-Statistic: {row['T_Stat']:.4f}")
                report.append(f"  P-Value: {row['P_Value']:.4f}")
                report.append(f"  Significant: {'Yes' if row['P_Value'] < 0.05 else 'No'}")
                report.append("")
        
        return "\n".join(report)


def main():
    """
    Main function to run event study analysis
    """
    # Initialize analysis
    event_study = EventStudyAnalysis()
    
    # Run all event studies
    print("Running event study analysis...")
    results = event_study.run_all_event_studies()
    
    # Generate plots
    print("Generating plots...")
    event_study.plot_event_study_results()
    
    # Generate report
    print("Generating report...")
    report = event_study.generate_report()
    print(report)
    
    # Save results
    cross_section_df = event_study.cross_sectional_analysis()
    cross_section_df.to_csv('results/event_study_results.csv')
    print("Results saved to results/event_study_results.csv")


if __name__ == "__main__":
    main()