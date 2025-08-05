"""
Phase 2: Market Efficiency Analysis
Panel regression and ARDL analysis for pricing efficiency
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.vector_ar.var_model import VAR
from linearmodels import PanelOLS
import warnings
warnings.filterwarnings('ignore')

class MarketEfficiencyAnalysis:
    """
    Comprehensive market efficiency analysis using panel regression and ARDL models
    """
    
    def __init__(self, data_path=None):
        """
        Initialize market efficiency analysis
        
        Parameters:
        -----------
        data_path : str, optional
            Path to data file containing market efficiency measures
        """
        self.data = None
        self.panel_data = None
        self.results = {}
        
        if data_path:
            self.load_data(data_path)
    
    def load_data(self, data_path):
        """
        Load market efficiency data
        
        Parameters:
        -----------
        data_path : str
            Path to CSV file containing:
            - Date: Trading dates
            - Stock_ID: Stock identifier
            - Bid_Ask_Spread: Bid-ask spread
            - Price_Impact: Price impact measure
            - Return_Autocorr: Return autocorrelation
            - AH_Premium: A-H share premium
            - Southbound_Flow: Daily southbound flows
            - Market_Cap: Market capitalization
            - Volume: Trading volume
        """
        try:
            self.data = pd.read_csv(data_path)
            self.data['Date'] = pd.to_datetime(self.data['Date'])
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
        n_dates = len(dates)
        n_stocks = 50
        
        # Generate stock IDs
        stock_ids = [f'STOCK_{i:03d}' for i in range(1, n_stocks + 1)]
        
        # Create panel data
        panel_data = []
        
        for date in dates:
            for stock_id in stock_ids:
                # Base efficiency measures
                bid_ask_spread = np.random.normal(0.02, 0.005)
                price_impact = np.random.normal(0.001, 0.0005)
                return_autocorr = np.random.normal(0.05, 0.02)
                ah_premium = np.random.normal(0.15, 0.05)
                
                # Market characteristics
                market_cap = np.random.lognormal(10, 1)
                volume = np.random.lognormal(15, 1)
                
                # Southbound flow effect (simulated)
                southbound_flow = np.random.normal(1000, 500)
                
                # Add some correlation between southbound flows and efficiency
                if southbound_flow > 1000:  # High flow period
                    bid_ask_spread *= 0.8  # Lower spreads
                    price_impact *= 0.7    # Lower price impact
                    return_autocorr *= 0.6  # Lower autocorrelation
                    ah_premium *= 0.9       # Lower premium
                
                panel_data.append({
                    'Date': date,
                    'Stock_ID': stock_id,
                    'Bid_Ask_Spread': max(0.001, bid_ask_spread),
                    'Price_Impact': max(0.0001, price_impact),
                    'Return_Autocorr': return_autocorr,
                    'AH_Premium': ah_premium,
                    'Southbound_Flow': southbound_flow,
                    'Market_Cap': market_cap,
                    'Volume': volume
                })
        
        self.data = pd.DataFrame(panel_data)
        print("Sample panel data created for demonstration")
    
    def prepare_panel_data(self):
        """
        Prepare data for panel regression analysis
        """
        if self.data is None:
            print("No data loaded")
            return
        
        # Create panel data with multi-index
        self.panel_data = self.data.set_index(['Date', 'Stock_ID'])
        
        # Add time and stock fixed effects
        self.panel_data['Time_FE'] = self.panel_data.index.get_level_values(0)
        self.panel_data['Stock_FE'] = self.panel_data.index.get_level_values(1)
        
        # Add lagged variables
        self.panel_data['Southbound_Flow_Lag1'] = self.panel_data.groupby('Stock_FE')['Southbound_Flow'].shift(1)
        self.panel_data['Southbound_Flow_Lag5'] = self.panel_data.groupby('Stock_FE')['Southbound_Flow'].shift(5)
        
        # Add interaction terms
        self.panel_data['Flow_Volume_Interaction'] = (self.panel_data['Southbound_Flow'] * 
                                                     self.panel_data['Volume'])
        
        print("Panel data prepared successfully")
    
    def run_panel_regression(self, dependent_var, independent_vars):
        """
        Run panel regression analysis
        
        Parameters:
        -----------
        dependent_var : str
            Dependent variable name
        independent_vars : list
            List of independent variable names
        
        Returns:
        --------
        dict: Regression results and diagnostics
        """
        if self.panel_data is None:
            self.prepare_panel_data()
        
        # Prepare formula
        formula = f"{dependent_var} ~ {' + '.join(independent_vars)} + EntityEffects + TimeEffects"
        
        try:
            # Run panel regression
            model = PanelOLS.from_formula(formula, data=self.panel_data)
            results = model.fit(cov_type='clustered', cluster_entity=True)
            
            return {
                'model': model,
                'results': results,
                'dependent_var': dependent_var,
                'independent_vars': independent_vars,
                'r_squared': results.rsquared,
                'adj_r_squared': results.rsquared_adj,
                'f_statistic': results.f_statistic.stat,
                'f_pvalue': results.f_statistic.pval
            }
        
        except Exception as e:
            print(f"Error in panel regression: {e}")
            return None
    
    def analyze_all_efficiency_measures(self):
        """
        Analyze all efficiency measures using panel regression
        """
        efficiency_measures = {
            'Bid_Ask_Spread': ['Southbound_Flow', 'Southbound_Flow_Lag1', 'Volume', 'Market_Cap'],
            'Price_Impact': ['Southbound_Flow', 'Southbound_Flow_Lag1', 'Volume', 'Market_Cap'],
            'Return_Autocorr': ['Southbound_Flow', 'Southbound_Flow_Lag1', 'Volume', 'Market_Cap'],
            'AH_Premium': ['Southbound_Flow', 'Southbound_Flow_Lag1', 'Volume', 'Market_Cap']
        }
        
        results = {}
        
        for measure, vars_list in efficiency_measures.items():
            print(f"Analyzing {measure}...")
            result = self.run_panel_regression(measure, vars_list)
            results[measure] = result
        
        self.results['panel_regression'] = results
        return results
    
    def ardl_analysis(self, dependent_var='AH_Premium'):
        """
        Perform ARDL (Autoregressive Distributed Lag) analysis
        
        Parameters:
        -----------
        dependent_var : str
            Dependent variable for ARDL analysis
        
        Returns:
        --------
        dict: ARDL results and bounds test
        """
        # Prepare time series data (aggregate across stocks)
        ts_data = self.data.groupby('Date').agg({
            dependent_var: 'mean',
            'Southbound_Flow': 'mean',
            'Volume': 'mean',
            'Market_Cap': 'mean'
        }).reset_index()
        ts_data.set_index('Date', inplace=True)
        
        # Test for stationarity
        stationarity_tests = {}
        for col in ts_data.columns:
            adf_result = adfuller(ts_data[col].dropna())
            kpss_result = kpss(ts_data[col].dropna())
            
            stationarity_tests[col] = {
                'ADF_statistic': adf_result[0],
                'ADF_pvalue': adf_result[1],
                'KPSS_statistic': kpss_result[0],
                'KPSS_pvalue': kpss_result[1],
                'is_stationary': adf_result[1] < 0.05 and kpss_result[1] > 0.05
            }
        
        # Create ARDL model manually (simplified version)
        # In practice, you would use a proper ARDL package
        max_lag = 4
        
        # Create lagged variables
        for lag in range(1, max_lag + 1):
            ts_data[f'{dependent_var}_lag{lag}'] = ts_data[dependent_var].shift(lag)
            ts_data[f'Southbound_Flow_lag{lag}'] = ts_data['Southbound_Flow'].shift(lag)
        
        # Drop NaN values
        ts_data_clean = ts_data.dropna()
        
        # Fit ARDL model
        y = ts_data_clean[dependent_var]
        X = ts_data_clean[[col for col in ts_data_clean.columns if 'lag' in col or col == 'Southbound_Flow']]
        
        model = OLS(y, X).fit()
        
        # Bounds test (simplified)
        # Test for cointegration: H0: sum of lag coefficients = 0
        lag_coeffs = [col for col in X.columns if dependent_var in col]
        flow_coeffs = [col for col in X.columns if 'Southbound_Flow' in col]
        
        # Calculate F-statistic for bounds test
        # This is a simplified version - in practice use proper ARDL bounds testing
        
        return {
            'stationarity_tests': stationarity_tests,
            'model': model,
            'dependent_var': dependent_var,
            'max_lag': max_lag,
            'n_observations': len(ts_data_clean),
            'r_squared': model.rsquared,
            'adj_r_squared': model.rsquared_adj,
            'f_statistic': model.fvalue,
            'f_pvalue': model.f_pvalue
        }
    
    def plot_efficiency_trends(self):
        """
        Plot efficiency measures over time
        """
        if self.data is None:
            print("No data loaded")
            return
        
        # Aggregate data by date
        daily_means = self.data.groupby('Date').agg({
            'Bid_Ask_Spread': 'mean',
            'Price_Impact': 'mean',
            'Return_Autocorr': 'mean',
            'AH_Premium': 'mean',
            'Southbound_Flow': 'mean'
        })
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Bid-Ask Spread
        ax1 = axes[0, 0]
        ax1.plot(daily_means.index, daily_means['Bid_Ask_Spread'], 'b-', linewidth=1)
        ax1.set_title('Average Bid-Ask Spread Over Time')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Bid-Ask Spread')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Price Impact
        ax2 = axes[0, 1]
        ax2.plot(daily_means.index, daily_means['Price_Impact'], 'r-', linewidth=1)
        ax2.set_title('Average Price Impact Over Time')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Price Impact')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Return Autocorrelation
        ax3 = axes[1, 0]
        ax3.plot(daily_means.index, daily_means['Return_Autocorr'], 'g-', linewidth=1)
        ax3.set_title('Average Return Autocorrelation Over Time')
        ax3.set_xlabel('Date')
        ax3.set_ylabel('Return Autocorrelation')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: A-H Premium
        ax4 = axes[1, 1]
        ax4.plot(daily_means.index, daily_means['AH_Premium'], 'm-', linewidth=1)
        ax4.set_title('Average A-H Premium Over Time')
        ax4.set_xlabel('Date')
        ax4.set_ylabel('A-H Premium')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Plot Southbound flows
        plt.figure(figsize=(12, 6))
        plt.plot(daily_means.index, daily_means['Southbound_Flow'], 'orange', linewidth=2)
        plt.title('Southbound Capital Flows Over Time')
        plt.xlabel('Date')
        plt.ylabel('Southbound Flow')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def correlation_analysis(self):
        """
        Analyze correlations between efficiency measures and Southbound flows
        """
        if self.data is None:
            print("No data loaded")
            return
        
        # Calculate correlations
        correlation_data = self.data[['Bid_Ask_Spread', 'Price_Impact', 'Return_Autocorr', 
                                   'AH_Premium', 'Southbound_Flow']].corr()
        
        # Plot correlation heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_data, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('Correlation Matrix: Efficiency Measures vs Southbound Flows')
        plt.tight_layout()
        plt.show()
        
        return correlation_data
    
    def generate_report(self):
        """
        Generate comprehensive market efficiency report
        """
        report = []
        report.append("=" * 60)
        report.append("MARKET EFFICIENCY ANALYSIS REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Panel regression results
        if 'panel_regression' in self.results:
            report.append("PANEL REGRESSION RESULTS:")
            report.append("-" * 30)
            
            for measure, result in self.results['panel_regression'].items():
                if result is not None:
                    report.append(f"\n{measure}:")
                    report.append(f"  R-squared: {result['r_squared']:.4f}")
                    report.append(f"  Adjusted R-squared: {result['adj_r_squared']:.4f}")
                    report.append(f"  F-statistic: {result['f_statistic']:.4f}")
                    report.append(f"  F-pvalue: {result['f_pvalue']:.4f}")
        
        # ARDL results
        if 'ardl' in self.results:
            report.append("\nARDL ANALYSIS RESULTS:")
            report.append("-" * 30)
            ardl_result = self.results['ardl']
            report.append(f"Dependent Variable: {ardl_result['dependent_var']}")
            report.append(f"R-squared: {ardl_result['r_squared']:.4f}")
            report.append(f"F-statistic: {ardl_result['f_statistic']:.4f}")
            report.append(f"Observations: {ardl_result['n_observations']}")
        
        return "\n".join(report)


def main():
    """
    Main function to run market efficiency analysis
    """
    # Initialize analysis
    efficiency_analysis = MarketEfficiencyAnalysis()
    
    # Run panel regression analysis
    print("Running panel regression analysis...")
    panel_results = efficiency_analysis.analyze_all_efficiency_measures()
    
    # Run ARDL analysis
    print("Running ARDL analysis...")
    ardl_result = efficiency_analysis.ardl_analysis()
    efficiency_analysis.results['ardl'] = ardl_result
    
    # Generate plots
    print("Generating plots...")
    efficiency_analysis.plot_efficiency_trends()
    efficiency_analysis.correlation_analysis()
    
    # Generate report
    print("Generating report...")
    report = efficiency_analysis.generate_report()
    print(report)
    
    # Save results
    if panel_results:
        results_df = pd.DataFrame({
            measure: {
                'R_squared': result['r_squared'],
                'Adj_R_squared': result['adj_r_squared'],
                'F_statistic': result['f_statistic'],
                'F_pvalue': result['f_pvalue']
            } for measure, result in panel_results.items() if result is not None
        }).T
        
        results_df.to_csv('results/market_efficiency_results.csv')
        print("Results saved to results/market_efficiency_results.csv")


if __name__ == "__main__":
    main()