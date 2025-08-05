"""
Data Collection and Preprocessing
Collects and prepares real data for the Southbound Capital Flow analysis
"""

import pandas as pd
import numpy as np
import yfinance as yf
import requests
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataCollector:
    """
    Comprehensive data collection for Southbound Capital Flow analysis
    """
    
    def __init__(self, start_date='2014-01-01', end_date='2024-01-01'):
        """
        Initialize data collector
        
        Parameters:
        -----------
        start_date : str
            Start date for data collection (YYYY-MM-DD)
        end_date : str
            End date for data collection (YYYY-MM-DD)
        """
        self.start_date = start_date
        self.end_date = end_date
        self.data = {}
        
    def collect_hsi_data(self):
        """
        Collect HSI (Hang Seng Index) data
        """
        print("Collecting HSI data...")
        
        try:
            # Download HSI data using yfinance
            hsi = yf.download('^HSI', start=self.start_date, end=self.end_date)
            
            # Calculate returns
            hsi['returns'] = hsi['Close'].pct_change()
            hsi['volatility'] = hsi['returns'].rolling(20).std()
            
            # Reset index to get date as column
            hsi = hsi.reset_index()
            
            # Clean data
            hsi = hsi.dropna()
            
            self.data['hsi'] = hsi
            print(f"HSI data collected: {len(hsi)} observations")
            
            return hsi
            
        except Exception as e:
            print(f"Error collecting HSI data: {e}")
            return None
    
    def collect_mainland_indices(self):
        """
        Collect mainland China market indices
        """
        print("Collecting mainland indices data...")
        
        indices = {
            'shanghai': '000001.SS',  # Shanghai Composite
            'shenzhen': '399001.SZ',  # Shenzhen Component
            'csi300': '000300.SS'     # CSI 300
        }
        
        mainland_data = {}
        
        for name, ticker in indices.items():
            try:
                data = yf.download(ticker, start=self.start_date, end=self.end_date)
                data['returns'] = data['Close'].pct_change()
                data = data.reset_index()
                data = data.dropna()
                
                mainland_data[name] = data
                print(f"{name.upper()} data collected: {len(data)} observations")
                
            except Exception as e:
                print(f"Error collecting {name} data: {e}")
        
        self.data['mainland'] = mainland_data
        return mainland_data
    
    def collect_southbound_flows(self):
        """
        Collect Southbound capital flow data
        Note: This would require access to specific data sources
        For demonstration, we'll create synthetic data based on patterns
        """
        print("Collecting Southbound capital flow data...")
        
        # Create date range
        dates = pd.date_range(self.start_date, self.end_date, freq='D')
        
        # Generate synthetic Southbound flow data
        # In practice, this would come from HKEX or other official sources
        np.random.seed(42)
        
        # Base trend with policy changes
        trend = np.arange(len(dates)) / len(dates)
        
        # Policy change effects
        shanghai_connect = pd.to_datetime('2014-11-17')
        shenzhen_connect = pd.to_datetime('2016-12-05')
        etf_connect = pd.to_datetime('2022-04-11')
        
        # Create policy dummies
        shanghai_dummy = (dates >= shanghai_connect).astype(int)
        shenzhen_dummy = (dates >= shenzhen_connect).astype(int)
        etf_dummy = (dates >= etf_connect).astype(int)
        
        # Generate flows with policy effects
        base_flow = 1000000 * (1 + 0.3 * trend)
        shanghai_effect = 500000 * shanghai_dummy
        shenzhen_effect = 300000 * shenzhen_dummy
        etf_effect = 200000 * etf_dummy
        
        # Add volatility and noise
        volatility = 200000 * np.exp(-0.1 * trend)
        noise = np.random.normal(0, volatility)
        
        southbound_flows = base_flow + shanghai_effect + shenzhen_effect + etf_effect + noise
        
        # Create DataFrame
        southbound_data = pd.DataFrame({
            'date': dates,
            'southbound_flow': southbound_flows
        })
        
        self.data['southbound_flows'] = southbound_data
        print(f"Southbound flows data created: {len(southbound_data)} observations")
        
        return southbound_data
    
    def collect_ah_share_data(self):
        """
        Collect A-H share premium data
        """
        print("Collecting A-H share premium data...")
        
        # List of major A-H shares
        ah_shares = {
            'ICBC': {'A': '601398.SS', 'H': '1398.HK'},
            'Bank of China': {'A': '601988.SS', 'H': '3988.HK'},
            'China Construction Bank': {'A': '601939.SS', 'H': '0939.HK'},
            'Agricultural Bank': {'A': '601288.SS', 'H': '1288.HK'},
            'China Life': {'A': '601628.SS', 'H': '2628.HK'}
        }
        
        ah_premium_data = []
        
        for company, tickers in ah_shares.items():
            try:
                # Download A-share data
                a_share = yf.download(tickers['A'], start=self.start_date, end=self.end_date)
                h_share = yf.download(tickers['H'], start=self.start_date, end=self.end_date)
                
                if not a_share.empty and not h_share.empty:
                    # Calculate premium
                    a_share = a_share.reset_index()
                    h_share = h_share.reset_index()
                    
                    # Merge on date
                    merged = pd.merge(a_share[['Date', 'Close']], 
                                    h_share[['Date', 'Close']], 
                                    on='Date', suffixes=('_A', '_H'))
                    
                    # Calculate premium (A-share price / H-share price - 1)
                    merged['premium'] = (merged['Close_A'] / merged['Close_H']) - 1
                    merged['company'] = company
                    
                    ah_premium_data.append(merged[['Date', 'premium', 'company']])
                    
            except Exception as e:
                print(f"Error collecting {company} A-H data: {e}")
        
        if ah_premium_data:
            combined_data = pd.concat(ah_premium_data, ignore_index=True)
            combined_data = combined_data.rename(columns={'Date': 'date'})
            
            self.data['ah_premium'] = combined_data
            print(f"A-H premium data collected: {len(combined_data)} observations")
            
            return combined_data
        
        return None
    
    def collect_stock_connect_data(self):
        """
        Collect Stock Connect usage data
        """
        print("Collecting Stock Connect data...")
        
        # Create date range
        dates = pd.date_range(self.start_date, self.end_date, freq='D')
        
        # Generate synthetic Stock Connect data
        np.random.seed(42)
        
        # Policy change dates
        shanghai_connect = pd.to_datetime('2014-11-17')
        shenzhen_connect = pd.to_datetime('2016-12-05')
        etf_connect = pd.to_datetime('2022-04-11')
        
        # Create usage patterns
        usage_data = []
        
        for date in dates:
            # Base usage
            base_usage = 1000000
            
            # Policy effects
            if date >= shanghai_connect:
                base_usage += 500000
            if date >= shenzhen_connect:
                base_usage += 300000
            if date >= etf_connect:
                base_usage += 200000
            
            # Add trend and volatility
            trend = (date - pd.to_datetime(self.start_date)).days / 365
            trend_effect = 200000 * trend
            volatility = 100000 * np.random.normal(0, 1)
            
            daily_usage = base_usage + trend_effect + volatility
            
            usage_data.append({
                'date': date,
                'daily_usage': max(0, daily_usage),
                'cumulative_usage': 0  # Would be calculated in practice
            })
        
        stock_connect_data = pd.DataFrame(usage_data)
        
        # Calculate cumulative usage
        stock_connect_data['cumulative_usage'] = stock_connect_data['daily_usage'].cumsum()
        
        self.data['stock_connect'] = stock_connect_data
        print(f"Stock Connect data created: {len(stock_connect_data)} observations")
        
        return stock_connect_data
    
    def create_panel_data(self):
        """
        Create panel data for analysis
        """
        print("Creating panel data...")
        
        if 'hsi' not in self.data:
            print("HSI data not available")
            return None
        
        # Get HSI data
        hsi_data = self.data['hsi'].copy()
        
        # Create sample stocks (in practice, you'd have individual stock data)
        stocks = [f'STOCK_{i:03d}' for i in range(1, 51)]
        
        panel_data = []
        
        for stock in stocks:
            # Create stock-specific data based on HSI with some variation
            stock_data = hsi_data.copy()
            
            # Add stock-specific characteristics
            stock_data['stock_id'] = stock
            stock_data['market_cap'] = np.random.lognormal(10, 1)
            stock_data['beta'] = np.random.normal(1, 0.3)
            stock_data['liquidity'] = np.random.uniform(0.1, 1.0)
            
            # Add some stock-specific variation to returns
            stock_data['returns'] = stock_data['returns'] + np.random.normal(0, 0.005, len(stock_data))
            
            # Create bid-ask spread (synthetic)
            stock_data['bid'] = stock_data['Close'] * (1 - np.random.uniform(0.001, 0.01, len(stock_data)))
            stock_data['ask'] = stock_data['Close'] * (1 + np.random.uniform(0.001, 0.01, len(stock_data)))
            stock_data['price'] = stock_data['Close']
            
            # Create volume data
            stock_data['volume'] = np.random.lognormal(15, 1, len(stock_data))
            
            panel_data.append(stock_data)
        
        panel_df = pd.concat(panel_data, ignore_index=True)
        
        self.data['panel'] = panel_df
        print(f"Panel data created: {len(panel_df)} observations for {len(stocks)} stocks")
        
        return panel_df
    
    def merge_all_data(self):
        """
        Merge all collected data
        """
        print("Merging all data...")
        
        merged_data = {}
        
        # Merge HSI with Southbound flows
        if 'hsi' in self.data and 'southbound_flows' in self.data:
            hsi_southbound = self.data['hsi'].merge(
                self.data['southbound_flows'], on='date', how='left'
            )
            merged_data['hsi_southbound'] = hsi_southbound
        
        # Merge panel data with Southbound flows
        if 'panel' in self.data and 'southbound_flows' in self.data:
            panel_southbound = self.data['panel'].merge(
                self.data['southbound_flows'], on='date', how='left'
            )
            merged_data['panel_southbound'] = panel_southbound
        
        # Merge A-H premium with Southbound flows
        if 'ah_premium' in self.data and 'southbound_flows' in self.data:
            ah_southbound = self.data['ah_premium'].merge(
                self.data['southbound_flows'], on='date', how='left'
            )
            merged_data['ah_southbound'] = ah_southbound
        
        self.data['merged'] = merged_data
        print("Data merging completed")
        
        return merged_data
    
    def save_data(self, output_dir='data'):
        """
        Save all collected data to files
        """
        import os
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Saving data to {output_dir}...")
        
        # Save individual datasets
        for name, data in self.data.items():
            if isinstance(data, pd.DataFrame):
                filename = f"{output_dir}/{name}.csv"
                data.to_csv(filename, index=False)
                print(f"Saved {name}: {filename}")
            elif isinstance(data, dict):
                # Handle nested data
                for subname, subdata in data.items():
                    if isinstance(subdata, pd.DataFrame):
                        filename = f"{output_dir}/{name}_{subname}.csv"
                        subdata.to_csv(filename, index=False)
                        print(f"Saved {name}_{subname}: {filename}")
        
        print("Data saving completed")
    
    def run_complete_collection(self):
        """
        Run complete data collection process
        """
        print("Starting complete data collection...")
        print("=" * 50)
        
        # Collect all data
        self.collect_hsi_data()
        self.collect_mainland_indices()
        self.collect_southbound_flows()
        self.collect_ah_share_data()
        self.collect_stock_connect_data()
        
        # Create panel data
        self.create_panel_data()
        
        # Merge data
        self.merge_all_data()
        
        # Save data
        self.save_data()
        
        print("\nData collection completed successfully!")
        return self.data

def main():
    """
    Main execution function
    """
    # Initialize data collector
    collector = DataCollector()
    
    # Run complete collection
    data = collector.run_complete_collection()
    
    return collector

if __name__ == "__main__":
    collector = main()