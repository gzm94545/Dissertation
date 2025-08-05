"""
Data Preparation Script
Helper script to prepare data for Southbound Capital Flow analysis
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataPreparation:
    """
    Data preparation utilities for Southbound Capital Flow analysis
    """
    
    def __init__(self):
        """
        Initialize data preparation
        """
        self.data = None
    
    def download_sample_data(self, start_date='2014-01-01', end_date='2024-12-31'):
        """
        Download sample market data using yfinance
        
        Parameters:
        -----------
        start_date : str
            Start date for data download
        end_date : str
            End date for data download
        
        Returns:
        --------
        pd.DataFrame: Sample market data
        """
        print("Downloading sample market data...")
        
        try:
            # Download HSI data
            hsi = yf.download('^HSI', start=start_date, end=end_date)
            
            # Download CSI 300 data (mainland index)
            csi300 = yf.download('000300.SS', start=start_date, end=end_date)
            
            # Calculate returns
            hsi['HSI_Return'] = hsi['Close'].pct_change()
            csi300['Mainland_Return'] = csi300['Close'].pct_change()
            
            # Create sample data structure
            data = pd.DataFrame({
                'Date': hsi.index,
                'HSI_Return': hsi['HSI_Return'],
                'Mainland_Return': csi300['Mainland_Return'],
                'HSI_Close': hsi['Close'],
                'HSI_Volume': hsi['Volume'],
                'VIX': 20 + 5 * np.random.random(len(hsi)),  # Simulated VIX
                'Southbound_Flow': np.random.normal(1000, 500, len(hsi)),  # Simulated flows
                'Volatility': np.abs(hsi['HSI_Return']) + 0.01 * np.random.random(len(hsi))
            })
            
            # Add technical indicators
            data['Returns_MA5'] = data['HSI_Return'].rolling(5).mean()
            data['Returns_MA20'] = data['HSI_Return'].rolling(20).mean()
            data['Volatility_MA5'] = data['Volatility'].rolling(5).mean()
            
            # Clean data
            data = data.dropna()
            data.set_index('Date', inplace=True)
            
            print(f"Sample data created with {len(data)} observations")
            return data
            
        except Exception as e:
            print(f"Error downloading data: {e}")
            print("Creating synthetic data instead...")
            return self.create_synthetic_data(start_date, end_date)
    
    def create_synthetic_data(self, start_date='2014-01-01', end_date='2024-12-31'):
        """
        Create synthetic data for demonstration
        
        Parameters:
        -----------
        start_date : str
            Start date for data
        end_date : str
            End date for data
        
        Returns:
        --------
        pd.DataFrame: Synthetic market data
        """
        dates = pd.date_range(start_date, end_date, freq='D')
        dates = dates[dates.weekday < 5]  # Only weekdays
        
        np.random.seed(42)
        n = len(dates)
        
        # Generate realistic market data
        returns = np.random.normal(0.0005, 0.015, n)
        volatility = np.abs(returns) + 0.01 * np.random.random(n)
        
        # Add persistence to volatility
        for t in range(1, n):
            volatility[t] = 0.9 * volatility[t-1] + 0.1 * volatility[t]
        
        # Generate Southbound flows with some correlation to returns
        southbound_flows = np.random.normal(1000, 500, n)
        flow_effect = 0.1 * (returns - np.mean(returns)) / np.std(returns)
        southbound_flows = southbound_flows + flow_effect * 200
        
        # Other variables
        volume = np.random.lognormal(15, 1, n)
        vix = 20 + 5 * np.random.random(n) + 0.1 * volatility
        mainland_returns = returns + np.random.normal(0, 0.005, n)
        
        # Technical indicators
        returns_ma5 = pd.Series(returns).rolling(5).mean().fillna(0)
        returns_ma20 = pd.Series(returns).rolling(20).mean().fillna(0)
        volatility_ma5 = pd.Series(volatility).rolling(5).mean().fillna(0)
        
        data = pd.DataFrame({
            'HSI_Return': returns,
            'Mainland_Return': mainland_returns,
            'Southbound_Flow': southbound_flows,
            'Volume': volume,
            'VIX': vix,
            'Volatility': volatility,
            'Returns_MA5': returns_ma5,
            'Returns_MA20': returns_ma20,
            'Volatility_MA5': volatility_ma5
        }, index=dates)
        
        print(f"Synthetic data created with {len(data)} observations")
        return data
    
    def create_panel_data(self, n_stocks=50, start_date='2014-01-01', end_date='2024-12-31'):
        """
        Create panel data for market efficiency analysis
        
        Parameters:
        -----------
        n_stocks : int
            Number of stocks to simulate
        start_date : str
            Start date for data
        end_date : str
            End date for data
        
        Returns:
        --------
        pd.DataFrame: Panel data
        """
        dates = pd.date_range(start_date, end_date, freq='D')
        dates = dates[dates.weekday < 5]  # Only weekdays
        
        np.random.seed(42)
        n_dates = len(dates)
        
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
        
        panel_df = pd.DataFrame(panel_data)
        print(f"Panel data created with {len(panel_df)} observations across {n_stocks} stocks")
        return panel_df
    
    def save_data(self, data, filename, data_type='time_series'):
        """
        Save data to CSV file
        
        Parameters:
        -----------
        data : pd.DataFrame
            Data to save
        filename : str
            Output filename
        data_type : str
            Type of data ('time_series' or 'panel')
        """
        try:
            if data_type == 'time_series':
                # Ensure date is in the first column for time series data
                if 'Date' in data.columns:
                    data = data.set_index('Date')
                data.to_csv(filename)
            else:
                # Panel data
                data.to_csv(filename, index=False)
            
            print(f"Data saved to {filename}")
            
        except Exception as e:
            print(f"Error saving data: {e}")
    
    def validate_data(self, data, data_type='time_series'):
        """
        Validate data structure and quality
        
        Parameters:
        -----------
        data : pd.DataFrame
            Data to validate
        data_type : str
            Type of data to validate
        
        Returns:
        --------
        dict: Validation results
        """
        validation_results = {
            'valid': True,
            'issues': [],
            'summary': {}
        }
        
        # Check for missing values
        missing_values = data.isnull().sum()
        if missing_values.sum() > 0:
            validation_results['issues'].append(f"Missing values found: {missing_values.sum()}")
            validation_results['valid'] = False
        
        # Check for infinite values
        infinite_values = np.isinf(data.select_dtypes(include=[np.number])).sum()
        if infinite_values.sum() > 0:
            validation_results['issues'].append(f"Infinite values found: {infinite_values.sum()}")
            validation_results['valid'] = False
        
        # Check data types
        validation_results['summary']['data_types'] = data.dtypes.to_dict()
        
        # Check date range
        if data_type == 'time_series':
            if hasattr(data.index, 'date'):
                date_range = (data.index.min(), data.index.max())
                validation_results['summary']['date_range'] = date_range
        
        # Check number of observations
        validation_results['summary']['n_observations'] = len(data)
        
        if data_type == 'panel':
            validation_results['summary']['n_stocks'] = data['Stock_ID'].nunique()
            validation_results['summary']['n_dates'] = data['Date'].nunique()
        
        return validation_results
    
    def generate_data_template(self, data_type='time_series'):
        """
        Generate data template for users
        
        Parameters:
        -----------
        data_type : str
            Type of data template to generate
        """
        if data_type == 'time_series':
            template = pd.DataFrame({
                'Date': pd.date_range('2014-01-01', '2024-12-31', freq='D'),
                'HSI_Return': np.random.normal(0, 0.01, 3650),
                'Mainland_Return': np.random.normal(0, 0.01, 3650),
                'Southbound_Flow': np.random.normal(1000, 500, 3650),
                'Volume': np.random.lognormal(15, 1, 3650),
                'VIX': np.random.normal(20, 5, 3650),
                'Volatility': np.random.normal(0.02, 0.005, 3650)
            })
            
            # Add technical indicators
            template['Returns_MA5'] = template['HSI_Return'].rolling(5).mean()
            template['Returns_MA20'] = template['HSI_Return'].rolling(20).mean()
            template['Volatility_MA5'] = template['Volatility'].rolling(5).mean()
            
        else:  # panel data
            dates = pd.date_range('2014-01-01', '2024-12-31', freq='D')
            dates = dates[dates.weekday < 5]
            
            template_data = []
            for date in dates[:100]:  # First 100 trading days for template
                for stock_id in [f'STOCK_{i:03d}' for i in range(1, 6)]:  # 5 stocks for template
                    template_data.append({
                        'Date': date,
                        'Stock_ID': stock_id,
                        'Bid_Ask_Spread': np.random.normal(0.02, 0.005),
                        'Price_Impact': np.random.normal(0.001, 0.0005),
                        'Return_Autocorr': np.random.normal(0.05, 0.02),
                        'AH_Premium': np.random.normal(0.15, 0.05),
                        'Southbound_Flow': np.random.normal(1000, 500),
                        'Market_Cap': np.random.lognormal(10, 1),
                        'Volume': np.random.lognormal(15, 1)
                    })
            
            template = pd.DataFrame(template_data)
        
        return template


def main():
    """
    Main function to prepare sample data
    """
    print("Data Preparation for Southbound Capital Flow Analysis")
    print("=" * 60)
    
    dp = DataPreparation()
    
    # Create sample time series data
    print("\n1. Creating sample time series data...")
    ts_data = dp.create_synthetic_data()
    dp.save_data(ts_data, 'data/sample_time_series_data.csv')
    
    # Validate time series data
    ts_validation = dp.validate_data(ts_data, 'time_series')
    print(f"Time series data validation: {'✓ Valid' if ts_validation['valid'] else '✗ Issues found'}")
    if ts_validation['issues']:
        for issue in ts_validation['issues']:
            print(f"  - {issue}")
    
    # Create sample panel data
    print("\n2. Creating sample panel data...")
    panel_data = dp.create_panel_data(n_stocks=20)  # Smaller sample for demo
    dp.save_data(panel_data, 'data/sample_panel_data.csv', 'panel')
    
    # Validate panel data
    panel_validation = dp.validate_data(panel_data, 'panel')
    print(f"Panel data validation: {'✓ Valid' if panel_validation['valid'] else '✗ Issues found'}")
    if panel_validation['issues']:
        for issue in panel_validation['issues']:
            print(f"  - {issue}")
    
    # Generate data templates
    print("\n3. Generating data templates...")
    ts_template = dp.generate_data_template('time_series')
    panel_template = dp.generate_data_template('panel')
    
    dp.save_data(ts_template, 'data/time_series_template.csv')
    dp.save_data(panel_template, 'data/panel_template.csv', 'panel')
    
    print("\nData preparation completed!")
    print("Files created:")
    print("  - data/sample_time_series_data.csv")
    print("  - data/sample_panel_data.csv")
    print("  - data/time_series_template.csv")
    print("  - data/panel_template.csv")
    print("\nYou can now run the main analysis using: python main_analysis.py")


if __name__ == "__main__":
    main()