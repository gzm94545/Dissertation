"""
Machine Learning Volatility Forecasting
LSTM, GRU, and hybrid models for volatility prediction with Southbound flow features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

class MLVolatilityForecasting:
    """
    Machine learning models for volatility forecasting with Southbound flow features
    """
    
    def __init__(self, data_path=None):
        """
        Initialize ML volatility forecasting
        
        Parameters:
        -----------
        data_path : str, optional
            Path to data file containing volatility and feature data
        """
        self.data = None
        self.scaler = MinMaxScaler()
        self.models = {}
        self.results = {}
        
        if data_path:
            self.load_data(data_path)
    
    def load_data(self, data_path):
        """
        Load market data for ML analysis
        
        Parameters:
        -----------
        data_path : str
            Path to CSV file containing:
            - Date: Trading dates
            - Volatility: Realized volatility
            - Returns: Market returns
            - Southbound_Flow: Daily southbound flows
            - Volume: Trading volume
            - VIX: Volatility index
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
        
        # Generate realistic volatility data with GARCH-like properties
        returns = np.random.normal(0, 0.02, n)
        volatility = np.abs(returns) + 0.01 * np.random.random(n)
        
        # Add persistence to volatility
        for t in range(1, n):
            volatility[t] = 0.9 * volatility[t-1] + 0.1 * volatility[t]
        
        # Add Southbound flow effects
        southbound_flows = np.random.normal(1000, 500, n)
        flow_effect = 0.0001 * (southbound_flows - np.mean(southbound_flows)) / np.std(southbound_flows)
        volatility = volatility * (1 + flow_effect)
        
        # Other features
        volume = np.random.lognormal(15, 1, n)
        vix = 20 + 5 * np.random.random(n) + 0.1 * volatility
        
        # Technical indicators
        returns_ma5 = pd.Series(returns).rolling(5).mean().fillna(0)
        returns_ma20 = pd.Series(returns).rolling(20).mean().fillna(0)
        volatility_ma5 = pd.Series(volatility).rolling(5).mean().fillna(0)
        
        self.data = pd.DataFrame({
            'Volatility': volatility,
            'Returns': returns,
            'Southbound_Flow': southbound_flows,
            'Volume': volume,
            'VIX': vix,
            'Returns_MA5': returns_ma5,
            'Returns_MA20': returns_ma20,
            'Volatility_MA5': volatility_ma5
        }, index=dates)
        
        print("Sample ML data created for demonstration")
    
    def prepare_sequences(self, data, target_col, feature_cols, sequence_length=20):
        """
        Prepare sequences for time series forecasting
        
        Parameters:
        -----------
        data : pd.DataFrame
            Input data
        target_col : str
            Target variable column name
        feature_cols : list
            Feature column names
        sequence_length : int
            Length of input sequences
        
        Returns:
        --------
        tuple: (X, y) sequences
        """
        X, y = [], []
        
        for i in range(sequence_length, len(data)):
            # Input sequence
            X.append(data[feature_cols].iloc[i-sequence_length:i].values)
            # Target (next day volatility)
            y.append(data[target_col].iloc[i])
        
        return np.array(X), np.array(y)
    
    def create_lstm_model(self, input_shape, units=[50, 25], dropout=0.2):
        """
        Create LSTM model for volatility forecasting
        
        Parameters:
        -----------
        input_shape : tuple
            Shape of input data (timesteps, features)
        units : list
            Number of units in each LSTM layer
        dropout : float
            Dropout rate
        
        Returns:
        --------
        keras.Model: LSTM model
        """
        model = Sequential()
        
        # First LSTM layer
        model.add(LSTM(units[0], return_sequences=True, input_shape=input_shape))
        model.add(Dropout(dropout))
        
        # Additional LSTM layers
        for i in range(1, len(units)):
            if i == len(units) - 1:
                model.add(LSTM(units[i], return_sequences=False))
            else:
                model.add(LSTM(units[i], return_sequences=True))
            model.add(Dropout(dropout))
        
        # Output layer
        model.add(Dense(1))
        
        # Compile model
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
        
        return model
    
    def create_gru_model(self, input_shape, units=[40, 20], dropout=0.3):
        """
        Create GRU model for volatility forecasting
        
        Parameters:
        -----------
        input_shape : tuple
            Shape of input data (timesteps, features)
        units : list
            Number of units in each GRU layer
        dropout : float
            Dropout rate
        
        Returns:
        --------
        keras.Model: GRU model
        """
        model = Sequential()
        
        # First GRU layer
        model.add(GRU(units[0], return_sequences=True, input_shape=input_shape))
        model.add(Dropout(dropout))
        
        # Additional GRU layers
        for i in range(1, len(units)):
            if i == len(units) - 1:
                model.add(GRU(units[i], return_sequences=False))
            else:
                model.add(GRU(units[i], return_sequences=True))
            model.add(Dropout(dropout))
        
        # Output layer
        model.add(Dense(1))
        
        # Compile model
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
        
        return model
    
    def train_model(self, model, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """
        Train neural network model
        
        Parameters:
        -----------
        model : keras.Model
            Model to train
        X_train, y_train : np.array
            Training data
        X_val, y_val : np.array
            Validation data
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size for training
        
        Returns:
        --------
        keras.History: Training history
        """
        # Early stopping callback
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train model
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, model, X_test, y_test, scaler=None):
        """
        Evaluate model performance
        
        Parameters:
        -----------
        model : keras.Model
            Trained model
        X_test, y_test : np.array
            Test data
        scaler : sklearn.preprocessing.Scaler, optional
            Scaler for inverse transformation
        
        Returns:
        --------
        dict: Evaluation metrics
        """
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Inverse transform if scaler provided
        if scaler is not None:
            y_test_orig = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            y_pred_orig = scaler.inverse_transform(y_pred).flatten()
        else:
            y_test_orig = y_test
            y_pred_orig = y_pred.flatten()
        
        # Calculate metrics
        mse = mean_squared_error(y_test_orig, y_pred_orig)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_orig, y_pred_orig)
        r2 = r2_score(y_test_orig, y_pred_orig)
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'predictions': y_pred_orig,
            'actual': y_test_orig
        }
    
    def run_lstm_analysis(self, sequence_length=20, test_size=0.2):
        """
        Run LSTM volatility forecasting analysis
        
        Parameters:
        -----------
        sequence_length : int
            Length of input sequences
        test_size : float
            Proportion of data for testing
        
        Returns:
        --------
        dict: LSTM analysis results
        """
        # Prepare data
        feature_cols = ['Returns', 'Southbound_Flow', 'Volume', 'VIX', 
                       'Returns_MA5', 'Returns_MA20', 'Volatility_MA5']
        target_col = 'Volatility'
        
        # Scale data
        scaled_data = self.scaler.fit_transform(self.data[feature_cols + [target_col]])
        scaled_df = pd.DataFrame(scaled_data, columns=feature_cols + [target_col], 
                               index=self.data.index)
        
        # Prepare sequences
        X, y = self.prepare_sequences(scaled_df, target_col, feature_cols, sequence_length)
        
        # Split data
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Further split training data for validation
        val_split = int(len(X_train) * 0.8)
        X_train_final, X_val = X_train[:val_split], X_train[val_split:]
        y_train_final, y_val = y_train[:val_split], y_train[val_split:]
        
        # Create and train LSTM model
        lstm_model = self.create_lstm_model(input_shape=(sequence_length, len(feature_cols)))
        history = self.train_model(lstm_model, X_train_final, y_train_final, X_val, y_val)
        
        # Evaluate model
        results = self.evaluate_model(lstm_model, X_test, y_test, self.scaler)
        
        return {
            'model': lstm_model,
            'history': history,
            'results': results,
            'sequence_length': sequence_length
        }
    
    def run_gru_analysis(self, sequence_length=20, test_size=0.2):
        """
        Run GRU volatility forecasting analysis
        
        Parameters:
        -----------
        sequence_length : int
            Length of input sequences
        test_size : float
            Proportion of data for testing
        
        Returns:
        --------
        dict: GRU analysis results
        """
        # Prepare data
        feature_cols = ['Returns', 'Southbound_Flow', 'Volume', 'VIX', 
                       'Returns_MA5', 'Returns_MA20', 'Volatility_MA5']
        target_col = 'Volatility'
        
        # Scale data
        scaled_data = self.scaler.fit_transform(self.data[feature_cols + [target_col]])
        scaled_df = pd.DataFrame(scaled_data, columns=feature_cols + [target_col], 
                               index=self.data.index)
        
        # Prepare sequences
        X, y = self.prepare_sequences(scaled_df, target_col, feature_cols, sequence_length)
        
        # Split data
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Further split training data for validation
        val_split = int(len(X_train) * 0.8)
        X_train_final, X_val = X_train[:val_split], X_train[val_split:]
        y_train_final, y_val = y_train[:val_split], y_train[val_split:]
        
        # Create and train GRU model
        gru_model = self.create_gru_model(input_shape=(sequence_length, len(feature_cols)))
        history = self.train_model(gru_model, X_train_final, y_train_final, X_val, y_val)
        
        # Evaluate model
        results = self.evaluate_model(gru_model, X_test, y_test, self.scaler)
        
        return {
            'model': gru_model,
            'history': history,
            'results': results,
            'sequence_length': sequence_length
        }
    
    def run_hybrid_analysis(self, sequence_length=20, test_size=0.2):
        """
        Run hybrid GARCH-LSTM analysis
        
        Parameters:
        -----------
        sequence_length : int
            Length of input sequences
        test_size : float
            Proportion of data for testing
        
        Returns:
        --------
        dict: Hybrid analysis results
        """
        # This is a simplified hybrid approach
        # In practice, you would:
        # 1. Fit GARCH model to get predicted volatility and standardized residuals
        # 2. Use GARCH outputs + Southbound flows as LSTM inputs
        
        # For demonstration, we'll use a simple approach
        feature_cols = ['Returns', 'Southbound_Flow', 'Volume', 'VIX', 
                       'Returns_MA5', 'Returns_MA20', 'Volatility_MA5']
        target_col = 'Volatility'
        
        # Add GARCH-like features (simplified)
        self.data['GARCH_Volatility'] = self.data['Volatility'].rolling(5).mean().fillna(method='bfill')
        self.data['GARCH_Residual'] = self.data['Returns'] - self.data['Returns'].rolling(5).mean().fillna(0)
        
        feature_cols.extend(['GARCH_Volatility', 'GARCH_Residual'])
        
        # Scale data
        scaled_data = self.scaler.fit_transform(self.data[feature_cols + [target_col]])
        scaled_df = pd.DataFrame(scaled_data, columns=feature_cols + [target_col], 
                               index=self.data.index)
        
        # Prepare sequences
        X, y = self.prepare_sequences(scaled_df, target_col, feature_cols, sequence_length)
        
        # Split data
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Further split training data for validation
        val_split = int(len(X_train) * 0.8)
        X_train_final, X_val = X_train[:val_split], X_train[val_split:]
        y_train_final, y_val = y_train[:val_split], y_train[val_split:]
        
        # Create and train hybrid model (LSTM with GARCH features)
        hybrid_model = self.create_lstm_model(input_shape=(sequence_length, len(feature_cols)))
        history = self.train_model(hybrid_model, X_train_final, y_train_final, X_val, y_val)
        
        # Evaluate model
        results = self.evaluate_model(hybrid_model, X_test, y_test, self.scaler)
        
        return {
            'model': hybrid_model,
            'history': history,
            'results': results,
            'sequence_length': sequence_length,
            'model_type': 'Hybrid GARCH-LSTM'
        }
    
    def compare_models(self):
        """
        Compare different ML models for volatility forecasting
        """
        print("Running LSTM analysis...")
        lstm_results = self.run_lstm_analysis()
        self.results['lstm'] = lstm_results
        
        print("Running GRU analysis...")
        gru_results = self.run_gru_analysis()
        self.results['gru'] = gru_results
        
        print("Running Hybrid analysis...")
        hybrid_results = self.run_hybrid_analysis()
        self.results['hybrid'] = hybrid_results
        
        # Compare results
        comparison = {}
        for model_name, results in self.results.items():
            comparison[model_name] = {
                'RMSE': results['results']['rmse'],
                'MAE': results['results']['mae'],
                'R2': results['results']['r2']
            }
        
        return pd.DataFrame(comparison).T
    
    def plot_results(self):
        """
        Plot ML model results
        """
        if not self.results:
            print("No results to plot")
            return
        
        # Plot 1: Training history
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for i, (model_name, results) in enumerate(self.results.items()):
            history = results['history']
            axes[i].plot(history.history['loss'], label='Training Loss')
            axes[i].plot(history.history['val_loss'], label='Validation Loss')
            axes[i].set_title(f'{model_name.upper()} Training History')
            axes[i].set_xlabel('Epoch')
            axes[i].set_ylabel('Loss')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Plot 2: Predictions vs Actual
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for i, (model_name, results) in enumerate(self.results.items()):
            predictions = results['results']['predictions']
            actual = results['results']['actual']
            
            axes[i].scatter(actual, predictions, alpha=0.5)
            axes[i].plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--', lw=2)
            axes[i].set_title(f'{model_name.upper()} Predictions vs Actual')
            axes[i].set_xlabel('Actual Volatility')
            axes[i].set_ylabel('Predicted Volatility')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Plot 3: Time series predictions
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for i, (model_name, results) in enumerate(self.results.items()):
            predictions = results['results']['predictions']
            actual = results['results']['actual']
            
            axes[i].plot(actual, label='Actual', linewidth=1)
            axes[i].plot(predictions, label='Predicted', linewidth=1)
            axes[i].set_title(f'{model_name.upper()} Time Series Predictions')
            axes[i].set_xlabel('Time')
            axes[i].set_ylabel('Volatility')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def generate_report(self):
        """
        Generate comprehensive ML analysis report
        """
        report = []
        report.append("=" * 60)
        report.append("MACHINE LEARNING VOLATILITY FORECASTING REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Model comparison
        comparison_df = self.compare_models()
        if not comparison_df.empty:
            report.append("MODEL COMPARISON:")
            report.append("-" * 30)
            report.append(comparison_df.to_string())
            report.append("")
        
        # Individual model results
        for model_name, results in self.results.items():
            report.append(f"{model_name.upper()} MODEL RESULTS:")
            report.append("-" * 30)
            report.append(f"RMSE: {results['results']['rmse']:.6f}")
            report.append(f"MAE: {results['results']['mae']:.6f}")
            report.append(f"R²: {results['results']['r2']:.4f}")
            report.append("")
        
        return "\n".join(report)


def main():
    """
    Main function to run ML volatility forecasting
    """
    # Initialize analysis
    ml_forecasting = MLVolatilityForecasting()
    
    # Compare models
    print("Comparing ML models...")
    comparison_results = ml_forecasting.compare_models()
    
    # Generate plots
    print("Generating plots...")
    ml_forecasting.plot_results()
    
    # Generate report
    print("Generating report...")
    report = ml_forecasting.generate_report()
    print(report)
    
    # Save results
    comparison_results.to_csv('results/ml_model_comparison.csv')
    print("Results saved to results/ml_model_comparison.csv")


if __name__ == "__main__":
    main()