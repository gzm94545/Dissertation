"""
Phase 2: Market Efficiency Analysis
Analyzes the impact of Southbound capital flows on market efficiency measures
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
from linearmodels import PanelOLS
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.ardl import ARDL
import warnings
warnings.filterwarnings('ignore')

class MarketEfficiencyAnalysis:
    """
    Comprehensive market efficiency analysis using panel regression and ARDL models
    """
    
    def __init__(self, data, southbound_flows):
        """
        Initialize market efficiency analysis
        
        Parameters:
        -----------
        data : pd.DataFrame
            Panel data with efficiency measures
        southbound_flows : pd.DataFrame
            Southbound capital flow data
        """
        self.data = data
        self.southbound_flows = southbound_flows
        self.results = {}
        
    def calculate_efficiency_measures(self):
        """
        Calculate various market efficiency measures
        """
        efficiency_data = []
        
        for stock_id in self.data['stock_id'].unique():
            stock_data = self.data[self.data['stock_id'] == stock_id].copy()
            stock_data = stock_data.sort_values('date')
            
            # Calculate efficiency measures
            stock_data['bid_ask_spread'] = (stock_data['ask'] - stock_data['bid']) / stock_data['price']
            stock_data['price_impact'] = abs(stock_data['returns']) / stock_data['volume']
            stock_data['return_autocorr'] = stock_data['returns'].rolling(20).apply(
                lambda x: x.autocorr() if len(x) > 1 else np.nan
            )
            
            # Amihud illiquidity measure
            stock_data['amihud_illiquidity'] = abs(stock_data['returns']) / stock_data['volume']
            
            efficiency_data.append(stock_data)
        
        self.efficiency_data = pd.concat(efficiency_data, ignore_index=True)
        return self.efficiency_data
    
    def panel_regression_analysis(self):
        """
        Run panel regression analysis for market efficiency
        """
        # Merge with Southbound flows
        analysis_data = self.efficiency_data.merge(
            self.southbound_flows, on='date', how='left'
        )
        
        # Add time and stock fixed effects
        analysis_data['time_id'] = analysis_data['date'].dt.to_period('M')
        analysis_data['stock_id'] = analysis_data['stock_id'].astype('category')
        
        # Define efficiency measures to analyze
        efficiency_measures = ['bid_ask_spread', 'price_impact', 'amihud_illiquidity']
        
        for measure in efficiency_measures:
            print(f"\nPanel Regression Analysis for {measure}")
            print("=" * 50)
            
            # Prepare data
            model_data = analysis_data.dropna(subset=[measure, 'southbound_flow'])
            
            # Define variables
            y = model_data[measure]
            X = sm.add_constant(model_data[['southbound_flow', 'market_volatility', 'volume']])
            
            # Add fixed effects
            model_data['entity_effects'] = pd.Categorical(model_data['stock_id'])
            model_data['time_effects'] = pd.Categorical(model_data['time_id'])
            
            # Run panel regression
            try:
                model = PanelOLS(
                    dependent=y,
                    exog=X,
                    entity_effects=True,
                    time_effects=True,
                    data=model_data
                ).fit()
                
                print(model.summary)
                
                # Store results
                self.results[f'panel_{measure}'] = model
                
            except Exception as e:
                print(f"Error in panel regression for {measure}: {e}")
    
    def ardl_cointegration_analysis(self, ah_premium_data):
        """
        ARDL model for A-H share premium cointegration analysis
        
        Parameters:
        -----------
        ah_premium_data : pd.DataFrame
            A-H share premium data with columns: ['date', 'premium', 'southbound_flow']
        """
        print("\nARDL Cointegration Analysis")
        print("=" * 50)
        
        # Prepare data
        analysis_data = ah_premium_data.merge(
            self.southbound_flows, on='date', how='left'
        ).dropna()
        
        # Test for cointegration
        premium = analysis_data['premium']
        southbound = analysis_data['southbound_flow']
        
        # Engle-Granger cointegration test
        coint_stat, p_value, critical_values = coint(premium, southbound)
        print(f"Engle-Granger Cointegration Test:")
        print(f"Test Statistic: {coint_stat:.4f}")
        print(f"P-value: {p_value:.4f}")
        print(f"Critical Values: {critical_values}")
        
        # ARDL model
        try:
            # Determine optimal lag order
            max_lags = 12
            best_aic = np.inf
            best_lags = None
            
            for p in range(1, max_lags + 1):
                for q in range(1, max_lags + 1):
                    try:
                        model = ARDL(
                            endog=analysis_data['premium'],
                            exog=analysis_data[['southbound_flow']],
                            order=(p, q)
                        ).fit()
                        
                        if model.aic < best_aic:
                            best_aic = model.aic
                            best_lags = (p, q)
                    except:
                        continue
            
            if best_lags:
                print(f"\nOptimal ARDL order: {best_lags}")
                
                # Fit ARDL model
                ardl_model = ARDL(
                    endog=analysis_data['premium'],
                    exog=analysis_data[['southbound_flow']],
                    order=best_lags
                ).fit()
                
                print("\nARDL Model Results:")
                print(ardl_model.summary())
                
                # Bounds testing for cointegration
                bounds_test = ardl_model.ecm()
                print("\nBounds Testing Results:")
                print(bounds_test.summary())
                
                # Store results
                self.results['ardl_model'] = ardl_model
                self.results['bounds_test'] = bounds_test
                
        except Exception as e:
            print(f"Error in ARDL analysis: {e}")
    
    def efficiency_evolution_analysis(self):
        """
        Analyze the evolution of efficiency measures over time
        """
        print("\nEfficiency Evolution Analysis")
        print("=" * 50)
        
        # Aggregate efficiency measures by time
        monthly_efficiency = self.efficiency_data.groupby(
            self.efficiency_data['date'].dt.to_period('M')
        ).agg({
            'bid_ask_spread': 'mean',
            'price_impact': 'mean',
            'amihud_illiquidity': 'mean',
            'volume': 'mean'
        }).reset_index()
        
        # Merge with Southbound flows
        monthly_efficiency = monthly_efficiency.merge(
            self.southbound_flows.groupby(
                self.southbound_flows['date'].dt.to_period('M')
            )['southbound_flow'].sum().reset_index(),
            left_on='date', right_on='date', how='left'
        )
        
        # Plot evolution
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        measures = ['bid_ask_spread', 'price_impact', 'amihud_illiquidity', 'volume']
        titles = ['Bid-Ask Spread', 'Price Impact', 'Amihud Illiquidity', 'Trading Volume']
        
        for i, (measure, title) in enumerate(zip(measures, titles)):
            ax = axes[i//2, i%2]
            
            # Plot efficiency measure
            ax.plot(monthly_efficiency['date'].astype(str), monthly_efficiency[measure], 
                   'b-', linewidth=2, label=title)
            
            # Add Southbound flow on secondary axis
            ax2 = ax.twinx()
            ax2.plot(monthly_efficiency['date'].astype(str), monthly_efficiency['southbound_flow'], 
                    'r--', linewidth=1, alpha=0.7, label='Southbound Flow')
            
            ax.set_title(f'{title} Evolution')
            ax.set_xlabel('Time')
            ax.set_ylabel(title)
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
            
            # Add legend
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        plt.tight_layout()
        plt.show()
        
        # Correlation analysis
        correlation_data = monthly_efficiency[measures + ['southbound_flow']].corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_data, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('Correlation Matrix: Efficiency Measures vs Southbound Flows')
        plt.tight_layout()
        plt.show()
        
        return monthly_efficiency
    
    def structural_break_analysis(self):
        """
        Test for structural breaks in efficiency measures
        """
        print("\nStructural Break Analysis")
        print("=" * 50)
        
        # Define potential break dates
        break_dates = [
            '2014-11-17',  # Shanghai-Hong Kong Stock Connect
            '2016-12-05',  # Shenzhen-Hong Kong Stock Connect
            '2022-04-11'   # ETF Connect
        ]
        
        monthly_efficiency = self.efficiency_evolution_analysis()
        
        for measure in ['bid_ask_spread', 'price_impact', 'amihud_illiquidity']:
            print(f"\nStructural Break Test for {measure}")
            
            # Prepare data
            y = monthly_efficiency[measure].dropna()
            X = sm.add_constant(np.arange(len(y)))
            
            # Chow test for each break date
            for break_date in break_dates:
                break_idx = monthly_efficiency[monthly_efficiency['date'] >= break_date].index[0] if len(monthly_efficiency[monthly_efficiency['date'] >= break_date]) > 0 else None
                
                if break_idx and break_idx < len(y) - 10:  # Ensure enough observations
                    # Split data
                    y1, y2 = y[:break_idx], y[break_idx:]
                    X1, X2 = X[:break_idx], X[break_idx:]
                    
                    # Fit separate models
                    model1 = OLS(y1, X1).fit()
                    model2 = OLS(y2, X2).fit()
                    model_full = OLS(y, X).fit()
                    
                    # Calculate Chow test statistic
                    rss_full = model_full.ssr
                    rss1 = model1.ssr
                    rss2 = model2.ssr
                    
                    f_stat = ((rss_full - (rss1 + rss2)) / 2) / ((rss1 + rss2) / (len(y) - 4))
                    p_value = 1 - stats.f.cdf(f_stat, 2, len(y) - 4)
                    
                    print(f"Break date {break_date}: F-stat = {f_stat:.4f}, p-value = {p_value:.4f}")

def create_sample_data():
    """
    Create sample data for demonstration
    """
    np.random.seed(42)
    
    # Create sample efficiency data
    dates = pd.date_range('2014-01-01', '2024-01-01', freq='D')
    stocks = [f'STOCK_{i}' for i in range(1, 21)]
    
    efficiency_data = []
    for stock in stocks:
        for date in dates:
            # Generate efficiency measures with some trend
            trend = (date - pd.Timestamp('2014-01-01')).days / 365
            
            # Bid-ask spread (decreasing over time due to efficiency)
            bid_ask = 0.02 * np.exp(-0.1 * trend) + np.random.normal(0, 0.005)
            
            # Price impact (decreasing over time)
            price_impact = 0.001 * np.exp(-0.05 * trend) + np.random.normal(0, 0.0002)
            
            # Volume (increasing over time)
            volume = 1000000 * (1 + 0.1 * trend) + np.random.normal(0, 200000)
            
            efficiency_data.append({
                'date': date,
                'stock_id': stock,
                'bid': 100 * (1 + np.random.normal(0, 0.02)),
                'ask': 100 * (1 + np.random.normal(0, 0.02)) + bid_ask * 100,
                'price': 100 * (1 + np.random.normal(0, 0.02)),
                'returns': np.random.normal(0, 0.02),
                'volume': volume,
                'market_volatility': np.random.normal(0.02, 0.005)
            })
    
    # Create Southbound flows data
    southbound_data = []
    for date in dates:
        # Generate Southbound flows with increasing trend
        trend = (date - pd.Timestamp('2014-01-01')).days / 365
        southbound_flow = 1000000 * (1 + 0.2 * trend) + np.random.normal(0, 200000)
        
        southbound_data.append({
            'date': date,
            'southbound_flow': southbound_flow
        })
    
    # Create A-H premium data
    ah_premium_data = []
    for date in dates:
        # Generate A-H premium with decreasing trend (convergence)
        trend = (date - pd.Timestamp('2014-01-01')).days / 365
        premium = 0.3 * np.exp(-0.15 * trend) + np.random.normal(0, 0.05)
        
        ah_premium_data.append({
            'date': date,
            'premium': premium
        })
    
    return (pd.DataFrame(efficiency_data), 
            pd.DataFrame(southbound_data),
            pd.DataFrame(ah_premium_data))

def main():
    """
    Main execution function
    """
    print("Phase 2: Market Efficiency Analysis")
    print("=" * 50)
    
    # Create sample data
    efficiency_data, southbound_flows, ah_premium_data = create_sample_data()
    
    # Initialize analysis
    efficiency_analysis = MarketEfficiencyAnalysis(efficiency_data, southbound_flows)
    
    # Calculate efficiency measures
    print("Calculating efficiency measures...")
    efficiency_analysis.calculate_efficiency_measures()
    
    # Run panel regression analysis
    print("\nRunning panel regression analysis...")
    efficiency_analysis.panel_regression_analysis()
    
    # Run ARDL cointegration analysis
    print("\nRunning ARDL cointegration analysis...")
    efficiency_analysis.ardl_cointegration_analysis(ah_premium_data)
    
    # Analyze efficiency evolution
    print("\nAnalyzing efficiency evolution...")
    efficiency_analysis.efficiency_evolution_analysis()
    
    # Structural break analysis
    print("\nRunning structural break analysis...")
    efficiency_analysis.structural_break_analysis()
    
    print("\nMarket efficiency analysis completed!")
    return efficiency_analysis

if __name__ == "__main__":
    efficiency_analysis = main()