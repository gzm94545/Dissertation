"""
Data Loading Utilities for Southbound Capital Flow Analysis
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from config.config import *

class DataLoader:
    """
    Comprehensive data loader for market data and southbound capital flows
    """
    
    def __init__(self):
        self.market_data = {}
        self.southbound_flows = None
        
    def load_market_data(self, tickers=None, start_date=None, end_date=None):
        """
        Load market data for specified tickers
        
        Parameters:
        -----------
        tickers : list, optional
            List of ticker symbols. If None, loads default indices
        start_date : str or datetime, optional
            Start date for data. If None, uses config default
        end_date : str or datetime, optional
            End date for data. If None, uses config default
            
        Returns:
        --------
        dict : Dictionary containing market data for each ticker
        """
        if tickers is None:
            tickers = [HSI_TICKER, SHANGHAI_TICKER, SHENZHEN_TICKER, CSI300_TICKER]
            
        if start_date is None:
            start_date = STUDY_START_DATE
        if end_date is None:
            end_date = STUDY_END_DATE
            
        print(f"Loading market data from {start_date} to {end_date}")
        
        for ticker in tickers:
            try:
                print(f"Loading {ticker}...")
                data = yf.download(ticker, start=start_date, end=end_date, progress=False)
                
                # Calculate returns
                data['Returns'] = data['Adj Close'].pct_change()
                data['Log_Returns'] = np.log(data['Adj Close'] / data['Adj Close'].shift(1))
                
                # Calculate volatility (rolling 20-day)
                data['Volatility'] = data['Returns'].rolling(window=20).std() * np.sqrt(252)
                
                # Store data
                self.market_data[ticker] = data
                print(f"Successfully loaded {len(data)} observations for {ticker}")
                
            except Exception as e:
                print(f"Error loading {ticker}: {str(e)}")
                
        return self.market_data
    
    def load_southbound_flows(self, file_path=None):
        """
        Load southbound capital flow data
        
        Parameters:
        -----------
        file_path : str, optional
            Path to southbound flow data file
            
        Returns:
        --------
        pd.DataFrame : Southbound flow data
        """
        if file_path is None:
            # Generate synthetic southbound flow data for demonstration
            print("Generating synthetic southbound flow data...")
            return self._generate_synthetic_flows()
        else:
            try:
                self.southbound_flows = pd.read_csv(file_path)
                self.southbound_flows['date'] = pd.to_datetime(self.southbound_flows['date'])
                self.southbound_flows.set_index('date', inplace=True)
                return self.southbound_flows
            except Exception as e:
                print(f"Error loading southbound flow data: {str(e)}")
                return self._generate_synthetic_flows()
    
    def _generate_synthetic_flows(self):
        """
        Generate synthetic southbound flow data for demonstration purposes
        """
        # Create date range
        date_range = pd.date_range(start=STUDY_START_DATE, end=STUDY_END_DATE, freq='D')
        
        # Generate synthetic flow data
        np.random.seed(42)  # For reproducibility
        
        # Base flow levels
        base_shanghai_flow = 5000  # Million HKD
        base_shenzhen_flow = 3000  # Million HKD
        
        # Generate flows with trend and noise
        n_days = len(date_range)
        
        # Shanghai-HK flows (starts from Stock Connect launch)
        shanghai_flows = np.zeros(n_days)
        shanghai_start_idx = (STOCK_CONNECT_LAUNCH_DATE - STUDY_START_DATE).days
        
        if shanghai_start_idx < n_days:
            # Gradual increase after launch with volatility
            post_launch_days = n_days - shanghai_start_idx
            trend = np.linspace(0, base_shanghai_flow, post_launch_days)
            noise = np.random.normal(0, base_shanghai_flow * 0.3, post_launch_days)
            shanghai_flows[shanghai_start_idx:] = trend + noise
            
        # Shenzhen-HK flows (starts from Shenzhen Connect launch)
        shenzhen_flows = np.zeros(n_days)
        shenzhen_start_idx = (SHENZHEN_CONNECT_DATE - STUDY_START_DATE).days
        
        if shenzhen_start_idx < n_days:
            post_launch_days = n_days - shenzhen_start_idx
            trend = np.linspace(0, base_shenzhen_flow, post_launch_days)
            noise = np.random.normal(0, base_shenzhen_flow * 0.3, post_launch_days)
            shenzhen_flows[shenzhen_start_idx:] = trend + noise
        
        # Ensure no negative flows
        shanghai_flows = np.maximum(shanghai_flows, 0)
        shenzhen_flows = np.maximum(shenzhen_flows, 0)
        
        # Create DataFrame
        flows_df = pd.DataFrame({
            'date': date_range,
            'shanghai_hk_flow': shanghai_flows,
            'shenzhen_hk_flow': shenzhen_flows,
            'total_southbound_flow': shanghai_flows + shenzhen_flows
        })
        
        flows_df.set_index('date', inplace=True)
        
        # Remove weekends (no trading)
        flows_df = flows_df[flows_df.index.dayofweek < 5]
        
        self.southbound_flows = flows_df
        print(f"Generated synthetic southbound flow data: {len(flows_df)} trading days")
        
        return flows_df
    
    def merge_market_and_flow_data(self, ticker=HSI_TICKER):
        """
        Merge market data with southbound flow data
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol for market data
            
        Returns:
        --------
        pd.DataFrame : Merged dataset
        """
        if ticker not in self.market_data:
            raise ValueError(f"Market data for {ticker} not loaded")
        
        if self.southbound_flows is None:
            raise ValueError("Southbound flow data not loaded")
        
        # Get market data
        market_df = self.market_data[ticker].copy()
        
        # Merge with flow data
        merged_df = market_df.join(self.southbound_flows, how='left')
        
        # Forward fill flow data for weekends/holidays
        flow_columns = ['shanghai_hk_flow', 'shenzhen_hk_flow', 'total_southbound_flow']
        merged_df[flow_columns] = merged_df[flow_columns].fillna(method='ffill')
        
        # Add lag variables for flows
        for col in flow_columns:
            merged_df[f'{col}_lag1'] = merged_df[col].shift(1)
            merged_df[f'{col}_lag2'] = merged_df[col].shift(2)
            merged_df[f'{col}_lag3'] = merged_df[col].shift(3)
        
        # Add binary indicator for post-Stock Connect periods
        merged_df['post_shanghai_connect'] = (merged_df.index >= STOCK_CONNECT_LAUNCH_DATE).astype(int)
        merged_df['post_shenzhen_connect'] = (merged_df.index >= SHENZHEN_CONNECT_DATE).astype(int)
        
        # Drop rows with NaN values
        merged_df.dropna(inplace=True)
        
        print(f"Merged dataset created: {len(merged_df)} observations")
        
        return merged_df
    
    def get_ah_share_data(self):
        """
        Load A-H share premium data for pricing efficiency analysis
        
        Returns:
        --------
        pd.DataFrame : A-H share premium data
        """
        # This would typically load actual A-H share premium data
        # For demonstration, we'll generate synthetic premium data
        
        print("Generating synthetic A-H share premium data...")
        
        # Create date range for trading days only
        date_range = pd.date_range(start=STUDY_START_DATE, end=STUDY_END_DATE, freq='B')
        
        # Generate synthetic premium data
        np.random.seed(123)
        n_days = len(date_range)
        
        # Base premium with trend toward convergence after Stock Connect
        base_premium = 0.15  # 15% average premium
        
        # Create time trend
        time_trend = np.linspace(0, 1, n_days)
        
        # Add structural break at Stock Connect launch
        connect_impact = np.where(
            date_range >= STOCK_CONNECT_LAUNCH_DATE,
            -0.1 * time_trend[date_range >= STOCK_CONNECT_LAUNCH_DATE],
            0
        )
        
        # Generate premium with mean reversion and volatility
        premium = base_premium + connect_impact + np.random.normal(0, 0.05, n_days)
        
        # Create DataFrame
        premium_df = pd.DataFrame({
            'date': date_range,
            'ah_premium': premium,
            'ah_premium_log': np.log(1 + premium)
        })
        
        premium_df.set_index('date', inplace=True)
        
        print(f"Generated A-H premium data: {len(premium_df)} observations")
        
        return premium_df
    
    def save_processed_data(self, data, filename):
        """
        Save processed data to disk
        
        Parameters:
        -----------
        data : pd.DataFrame
            Data to save
        filename : str
            Filename for saved data
        """
        filepath = os.path.join(DATA_PROCESSED_PATH, filename)
        os.makedirs(DATA_PROCESSED_PATH, exist_ok=True)
        
        data.to_csv(filepath)
        print(f"Data saved to {filepath}")
        
    def load_processed_data(self, filename):
        """
        Load processed data from disk
        
        Parameters:
        -----------
        filename : str
            Filename of saved data
            
        Returns:
        --------
        pd.DataFrame : Loaded data
        """
        filepath = os.path.join(DATA_PROCESSED_PATH, filename)
        
        if os.path.exists(filepath):
            data = pd.read_csv(filepath, index_col=0, parse_dates=True)
            print(f"Data loaded from {filepath}")
            return data
        else:
            raise FileNotFoundError(f"File {filepath} not found")