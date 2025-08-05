"""
Data Loading Utilities for Southbound Capital Flow Analysis
Handles loading of market data, capital flows, and A-H share data
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    """
    Comprehensive data loader for financial market data and capital flows
    """
    
    def __init__(self, start_date='2010-01-01', end_date=None):
        """
        Initialize DataLoader
        
        Parameters:
        -----------
        start_date : str
            Start date for data collection (YYYY-MM-DD)
        end_date : str
            End date for data collection (YYYY-MM-DD)
        """
        self.start_date = start_date
        self.end_date = end_date if end_date else datetime.now().strftime('%Y-%m-%d')
        
    def load_market_data(self, symbols):
        """
        Load market data for given symbols
        
        Parameters:
        -----------
        symbols : list or dict
            List of symbols or dict with symbol mappings
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with adjusted close prices
        """
        if isinstance(symbols, dict):
            symbol_list = list(symbols.values())
            symbol_names = list(symbols.keys())
        else:
            symbol_list = symbols
            symbol_names = symbols
            
        data = {}
        
        for i, symbol in enumerate(symbol_list):
            try:
                ticker_data = yf.download(symbol, start=self.start_date, end=self.end_date, progress=False)
                if not ticker_data.empty:
                    data[symbol_names[i]] = ticker_data['Adj Close']
                    print(f"✓ Loaded data for {symbol} ({symbol_names[i]})")
                else:
                    print(f"✗ No data found for {symbol}")
            except Exception as e:
                print(f"✗ Error loading {symbol}: {str(e)}")
                
        return pd.DataFrame(data)
    
    def load_hsi_data(self):
        """
        Load Hang Seng Index data with additional metrics
        
        Returns:
        --------
        pandas.DataFrame
            HSI data with OHLCV and derived metrics
        """
        try:
            hsi_data = yf.download('^HSI', start=self.start_date, end=self.end_date, progress=False)
            
            # Calculate additional metrics
            hsi_data['Returns'] = hsi_data['Adj Close'].pct_change()
            hsi_data['Log_Returns'] = np.log(hsi_data['Adj Close'] / hsi_data['Adj Close'].shift(1))
            hsi_data['Volatility'] = hsi_data['Returns'].rolling(window=30).std() * np.sqrt(252)
            hsi_data['Range'] = (hsi_data['High'] - hsi_data['Low']) / hsi_data['Low']
            
            # Trading volume in millions
            hsi_data['Volume_Millions'] = hsi_data['Volume'] / 1e6
            
            print("✓ HSI data loaded successfully with derived metrics")
            return hsi_data
            
        except Exception as e:
            print(f"✗ Error loading HSI data: {str(e)}")
            return pd.DataFrame()
    
    def load_ah_share_pairs(self, ah_pairs):
        """
        Load A-H share pairs data for dual-listed companies
        
        Parameters:
        -----------
        ah_pairs : list
            List of dictionaries with A_share, H_share, and name keys
            
        Returns:
        --------
        dict
            Dictionary with company data and premium calculations
        """
        ah_data = {}
        
        for pair in ah_pairs:
            try:
                # Load A-share data
                a_data = yf.download(pair['A_share'], start=self.start_date, end=self.end_date, progress=False)
                h_data = yf.download(pair['H_share'], start=self.start_date, end=self.end_date, progress=False)
                
                if not a_data.empty and not h_data.empty:
                    # Align dates
                    common_dates = a_data.index.intersection(h_data.index)
                    a_prices = a_data.loc[common_dates, 'Adj Close']
                    h_prices = h_data.loc[common_dates, 'Adj Close']
                    
                    # Calculate A-H premium (assume 1 HKD = 0.9 CNY for simplification)
                    # In practice, you should use actual exchange rates
                    exchange_rate = 0.9  # This should be dynamic
                    ah_premium = ((a_prices * exchange_rate) / h_prices - 1) * 100
                    
                    ah_data[pair['name']] = {
                        'A_prices': a_prices,
                        'H_prices': h_prices,
                        'AH_premium': ah_premium,
                        'A_returns': a_prices.pct_change(),
                        'H_returns': h_prices.pct_change()
                    }
                    
                    print(f"✓ Loaded A-H pair: {pair['name']}")
                else:
                    print(f"✗ Incomplete data for {pair['name']}")
                    
            except Exception as e:
                print(f"✗ Error loading {pair['name']}: {str(e)}")
                
        return ah_data
    
    def generate_synthetic_southbound_flows(self, market_data):
        """
        Generate synthetic Southbound capital flow data
        Note: In real analysis, this should be replaced with actual HKEX data
        
        Parameters:
        -----------
        market_data : pandas.DataFrame
            Market data to base synthetic flows on
            
        Returns:
        --------
        pandas.DataFrame
            Synthetic Southbound capital flow data
        """
        if market_data.empty:
            return pd.DataFrame()
            
        dates = market_data.index
        np.random.seed(42)  # For reproducibility
        
        # Generate synthetic flow data based on market conditions
        base_flow = 1000  # Million HKD base flow
        
        # Simulate flows with market-dependent patterns
        if 'hsi' in market_data.columns:
            market_returns = market_data['hsi'].pct_change().fillna(0)
        else:
            market_returns = pd.Series(np.random.normal(0, 0.02, len(dates)), index=dates)
        
        # Flow tends to increase with positive market performance (momentum effect)
        momentum_factor = market_returns.rolling(5).mean().fillna(0)
        
        # Add volatility clustering
        volatility = market_returns.rolling(20).std().fillna(0.02)
        
        # Generate flows with realistic patterns
        flows = []
        for i, date in enumerate(dates):
            # Base flow with trend
            trend = base_flow * (1 + 0.05 * i / len(dates))
            
            # Momentum effect
            momentum = momentum_factor.iloc[i] * 2000
            
            # Volatility effect (higher volatility = lower flows)
            vol_effect = -volatility.iloc[i] * 5000
            
            # Random component
            random_component = np.random.normal(0, 200)
            
            # Weekend effect (lower flows on Fridays)
            weekend_effect = -100 if date.weekday() == 4 else 0
            
            daily_flow = max(0, trend + momentum + vol_effect + random_component + weekend_effect)
            flows.append(daily_flow)
        
        southbound_data = pd.DataFrame({
            'Date': dates,
            'Gross_Purchase': flows,
            'Gross_Sale': [f * 0.7 + np.random.normal(0, 50) for f in flows],
        })
        
        southbound_data.set_index('Date', inplace=True)
        southbound_data['Net_Flow'] = southbound_data['Gross_Purchase'] - southbound_data['Gross_Sale']
        southbound_data['Turnover'] = southbound_data['Gross_Purchase'] + southbound_data['Gross_Sale']
        
        # Add lagged variables
        for lag in [1, 2, 3, 5, 10]:
            southbound_data[f'Net_Flow_Lag_{lag}'] = southbound_data['Net_Flow'].shift(lag)
            
        print("✓ Generated synthetic Southbound capital flow data")
        print(f"  Date range: {southbound_data.index.min()} to {southbound_data.index.max()}")
        print(f"  Mean daily net flow: {southbound_data['Net_Flow'].mean():.2f} Million HKD")
        
        return southbound_data
    
    def load_control_variables(self):
        """
        Load control variables for the analysis
        
        Returns:
        --------
        pandas.DataFrame
            Control variables including VIX, USD/HKD exchange rate, etc.
        """
        control_symbols = {
            'vix': '^VIX',
            'usd_hkd': 'HKD=X',
            'us_10y': '^TNX',
            'crude_oil': 'CL=F'
        }
        
        control_data = self.load_market_data(control_symbols)
        
        # Calculate additional control variables
        if 'vix' in control_data.columns:
            control_data['vix_change'] = control_data['vix'].pct_change()
            
        if 'usd_hkd' in control_data.columns:
            control_data['usd_hkd_change'] = control_data['usd_hkd'].pct_change()
            
        print("✓ Control variables loaded")
        return control_data
    
    def create_analysis_dataset(self, symbols, ah_pairs=None, include_controls=True):
        """
        Create comprehensive dataset for analysis
        
        Parameters:
        -----------
        symbols : dict
            Dictionary of market symbols to load
        ah_pairs : list, optional
            A-H share pairs for dual-listing analysis
        include_controls : bool
            Whether to include control variables
            
        Returns:
        --------
        dict
            Dictionary containing all loaded datasets
        """
        print("Creating comprehensive analysis dataset...")
        
        # Load market data
        market_data = self.load_market_data(symbols)
        
        # Load HSI specific data
        hsi_data = self.load_hsi_data()
        
        # Generate Southbound flows
        southbound_flows = self.generate_synthetic_southbound_flows(market_data)
        
        # Load A-H pairs if specified
        ah_data = {}
        if ah_pairs:
            ah_data = self.load_ah_share_pairs(ah_pairs)
        
        # Load control variables
        controls = {}
        if include_controls:
            controls = self.load_control_variables()
        
        # Create summary
        dataset = {
            'market_data': market_data,
            'hsi_data': hsi_data,
            'southbound_flows': southbound_flows,
            'ah_pairs': ah_data,
            'controls': controls,
            'date_range': {
                'start': self.start_date,
                'end': self.end_date
            }
        }
        
        print("\n" + "="*50)
        print("DATASET SUMMARY")
        print("="*50)
        print(f"Market data shape: {market_data.shape}")
        print(f"HSI data shape: {hsi_data.shape}")
        print(f"Southbound flows shape: {southbound_flows.shape}")
        print(f"A-H pairs loaded: {len(ah_data)}")
        print(f"Control variables shape: {controls.shape if hasattr(controls, 'shape') else 'N/A'}")
        print("="*50)
        
        return dataset