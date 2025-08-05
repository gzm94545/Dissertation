"""
Machine Learning Volatility Forecasting
LSTM, GRU, and hybrid models for volatility prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

class MLVolatilityForecasting:
    """
    Machine learning models for volatility forecasting
    """
    
    def __init__(self, volatility_data, southbound_flows, returns_data):
        """
        Initialize ML volatility forecasting
        
        Parameters:
        -----------
        volatility_data : pd.DataFrame
            Volatility data with columns: ['date', 'volatility']
        southbound_flows : pd.DataFrame
            Southbound capital flow data
        returns_data : pd.DataFrame
            Returns data
        """
        self.volatility_data = volatility_data
        self.southbound_flows = southbound_flows
        self.returns_data = returns_data
        self.scaler = MinMaxScaler()
        self.results = {}
        
    def prepare_data(self, sequence_length=60):
        """
        Prepare data for machine learning models
        """
        # Merge all datasets
        self.analysis_data = self.volatility_data.merge(
            self.southbound_flows, on='date', how='left'
        ).merge(
            self.returns_data, on='date', how='left'
        ).dropna()
        
        # Create features
        self.analysis_data['volatility'] = self.analysis_data['volatility'] * 100
        self.analysis_data['returns'] = self.analysis_data['returns'] * 100
        
        # Create lagged features
        for lag in range(1, sequence_length + 1):
            self.analysis_data[f'volatility_lag{lag}'] = self.analysis_data['volatility'].shift(lag)
            self.analysis_data[f'returns_lag{lag}'] = self.analysis_data['returns'].shift(lag)
            self.analysis_data[f'southbound_lag{lag}'] = self.analysis_data['southbound_flow'].shift(lag)
        
        # Create technical indicators
        self.analysis_data['volatility_ma5'] = self.analysis_data['volatility'].rolling(5).mean()
        self.analysis_data['volatility_ma20'] = self.analysis_data['volatility'].rolling(20).mean()
        self.analysis_data['volatility_std20'] = self.analysis_data['volatility'].rolling(20).std()
        
        # Remove missing values
        self.analysis_data = self.analysis_data.dropna()
        
        # Prepare features and target
        feature_columns = [col for col in self.analysis_data.columns if 'lag' in col or 'ma' in col or 'std' in col]
        feature_columns.extend(['southbound_flow'])
        
        X = self.analysis_data[feature_columns].values
        y = self.analysis_data['volatility'].values
        
        # Split data
        split_idx = int(len(X) * 0.8)
        self.X_train, self.X_test = X[:split_idx], X[split_idx:]
        self.y_train, self.y_test = y[:split_idx], y[split_idx:]
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # Reshape for LSTM/GRU (samples, timesteps, features)
        self.X_train_reshaped = self.X_train_scaled.reshape((self.X_train_scaled.shape[0], 1, self.X_train_scaled.shape[1]))
        self.X_test_reshaped = self.X_test_scaled.reshape((self.X_test_scaled.shape[0], 1, self.X_test_scaled.shape[1]))
        
        print(f"Data prepared: {len(self.X_train)} training samples, {len(self.X_test)} test samples")
        print(f"Features: {len(feature_columns)}")
        
        return feature_columns
    
    def build_lstm_model(self, input_shape):
        """
        Build LSTM model
        """
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(30, return_sequences=True),
            Dropout(0.2),
            LSTM(20),
            Dropout(0.2),
            Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def build_gru_model(self, input_shape):
        """
        Build GRU model
        """
        model = Sequential([
            GRU(50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            GRU(30, return_sequences=True),
            Dropout(0.2),
            GRU(20),
            Dropout(0.2),
            Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train_lstm_model(self):
        """
        Train LSTM model
        """
        print("\nTraining LSTM Model")
        print("=" * 50)
        
        # Build model
        model = self.build_lstm_model((1, self.X_train_reshaped.shape[2]))
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train model
        history = model.fit(
            self.X_train_reshaped, self.y_train,
            validation_split=0.2,
            epochs=100,
            batch_size=32,
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Make predictions
        y_pred = model.predict(self.X_test_reshaped).flatten()
        
        # Calculate metrics
        mse = mean_squared_error(self.y_test, y_pred)
        mae = mean_absolute_error(self.y_test, y_pred)
        rmse = np.sqrt(mse)
        
        print(f"LSTM Model Performance:")
        print(f"MSE: {mse:.6f}")
        print(f"MAE: {mae:.6f}")
        print(f"RMSE: {rmse:.6f}")
        
        # Store results
        self.results['lstm'] = {
            'model': model,
            'history': history,
            'predictions': y_pred,
            'metrics': {'mse': mse, 'mae': mae, 'rmse': rmse}
        }
        
        return model, y_pred
    
    def train_gru_model(self):
        """
        Train GRU model
        """
        print("\nTraining GRU Model")
        print("=" * 50)
        
        # Build model
        model = self.build_gru_model((1, self.X_train_reshaped.shape[2]))
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train model
        history = model.fit(
            self.X_train_reshaped, self.y_train,
            validation_split=0.2,
            epochs=100,
            batch_size=32,
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Make predictions
        y_pred = model.predict(self.X_test_reshaped).flatten()
        
        # Calculate metrics
        mse = mean_squared_error(self.y_test, y_pred)
        mae = mean_absolute_error(self.y_test, y_pred)
        rmse = np.sqrt(mse)
        
        print(f"GRU Model Performance:")
        print(f"MSE: {mse:.6f}")
        print(f"MAE: {mae:.6f}")
        print(f"RMSE: {rmse:.6f}")
        
        # Store results
        self.results['gru'] = {
            'model': model,
            'history': history,
            'predictions': y_pred,
            'metrics': {'mse': mse, 'mae': mae, 'rmse': rmse}
        }
        
        return model, y_pred
    
    def garch_lstm_hybrid(self, garch_volatility, garch_residuals):
        """
        GARCH-LSTM hybrid model
        """
        print("\nTraining GARCH-LSTM Hybrid Model")
        print("=" * 50)
        
        # Prepare hybrid features
        hybrid_features = np.column_stack([
            garch_volatility,
            garch_residuals,
            self.X_train_scaled
        ])
        
        # Reshape for LSTM
        hybrid_features_reshaped = hybrid_features.reshape((hybrid_features.shape[0], 1, hybrid_features.shape[1]))
        
        # Build hybrid model
        model = Sequential([
            LSTM(60, return_sequences=True, input_shape=(1, hybrid_features.shape[1])),
            Dropout(0.2),
            LSTM(40, return_sequences=True),
            Dropout(0.2),
            LSTM(20),
            Dropout(0.2),
            Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train model
        history = model.fit(
            hybrid_features_reshaped, self.y_train,
            validation_split=0.2,
            epochs=100,
            batch_size=32,
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Prepare test features
        test_hybrid_features = np.column_stack([
            garch_volatility[-len(self.X_test):],
            garch_residuals[-len(self.X_test):],
            self.X_test_scaled
        ])
        
        test_hybrid_features_reshaped = test_hybrid_features.reshape((test_hybrid_features.shape[0], 1, test_hybrid_features.shape[1]))
        
        # Make predictions
        y_pred = model.predict(test_hybrid_features_reshaped).flatten()
        
        # Calculate metrics
        mse = mean_squared_error(self.y_test, y_pred)
        mae = mean_absolute_error(self.y_test, y_pred)
        rmse = np.sqrt(mse)
        
        print(f"GARCH-LSTM Hybrid Model Performance:")
        print(f"MSE: {mse:.6f}")
        print(f"MAE: {mae:.6f}")
        print(f"RMSE: {rmse:.6f}")
        
        # Store results
        self.results['garch_lstm_hybrid'] = {
            'model': model,
            'history': history,
            'predictions': y_pred,
            'metrics': {'mse': mse, 'mae': mae, 'rmse': rmse}
        }
        
        return model, y_pred
    
    def plot_training_history(self, model_name):
        """
        Plot training history for a model
        """
        if model_name not in self.results:
            print(f"No results found for {model_name}")
            return
        
        history = self.results[model_name]['history']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot loss
        ax1.plot(history.history['loss'], label='Training Loss')
        ax1.plot(history.history['val_loss'], label='Validation Loss')
        ax1.set_title(f'{model_name.upper()} Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot MAE
        ax2.plot(history.history['mae'], label='Training MAE')
        ax2.plot(history.history['val_mae'], label='Validation MAE')
        ax2.set_title(f'{model_name.upper()} Training MAE')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MAE')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_predictions(self, model_name):
        """
        Plot predictions vs actual values
        """
        if model_name not in self.results:
            print(f"No results found for {model_name}")
            return
        
        predictions = self.results[model_name]['predictions']
        
        plt.figure(figsize=(12, 6))
        
        # Plot actual vs predicted
        plt.plot(self.y_test, label='Actual', linewidth=2)
        plt.plot(predictions, label='Predicted', linewidth=2, alpha=0.8)
        plt.title(f'{model_name.upper()} Predictions vs Actual')
        plt.xlabel('Time')
        plt.ylabel('Volatility')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Scatter plot
        plt.figure(figsize=(8, 8))
        plt.scatter(self.y_test, predictions, alpha=0.5)
        plt.plot([self.y_test.min(), self.y_test.max()], [self.y_test.min(), self.y_test.max()], 'r--', linewidth=2)
        plt.xlabel('Actual Volatility')
        plt.ylabel('Predicted Volatility')
        plt.title(f'{model_name.upper()} Prediction Accuracy')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def compare_models(self):
        """
        Compare performance of all models
        """
        print("\nModel Comparison")
        print("=" * 50)
        
        comparison_data = []
        
        for model_name, results in self.results.items():
            metrics = results['metrics']
            comparison_data.append({
                'Model': model_name.upper(),
                'MSE': metrics['mse'],
                'MAE': metrics['mae'],
                'RMSE': metrics['rmse']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        print("\nModel Performance Comparison:")
        print(comparison_df.to_string(index=False))
        
        # Plot comparison
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        metrics = ['MSE', 'MAE', 'RMSE']
        for i, metric in enumerate(metrics):
            axes[i].bar(comparison_df['Model'], comparison_df[metric])
            axes[i].set_title(f'{metric} Comparison')
            axes[i].set_ylabel(metric)
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return comparison_df
    
    def run_complete_analysis(self):
        """
        Run complete ML volatility forecasting analysis
        """
        print("Machine Learning Volatility Forecasting")
        print("=" * 50)
        
        # Prepare data
        feature_columns = self.prepare_data()
        
        # Train models
        self.train_lstm_model()
        self.train_gru_model()
        
        # Plot training histories
        self.plot_training_history('lstm')
        self.plot_training_history('gru')
        
        # Plot predictions
        self.plot_predictions('lstm')
        self.plot_predictions('gru')
        
        # Compare models
        comparison_df = self.compare_models()
        
        print("\nML volatility forecasting completed!")
        return self.results

def create_sample_data():
    """
    Create sample data for demonstration
    """
    np.random.seed(42)
    
    # Create sample data
    dates = pd.date_range('2014-01-01', '2024-01-01', freq='D')
    
    # Generate volatility with clustering
    volatility = []
    current_vol = 0.02
    
    for i in range(len(dates)):
        # GARCH-like process
        epsilon = np.random.normal(0, 1)
        volatility.append(current_vol)
        
        # Update volatility
        omega, alpha, beta = 0.0001, 0.1, 0.8
        current_vol = np.sqrt(omega + alpha * (current_vol * epsilon)**2 + beta * current_vol**2)
    
    # Generate returns
    returns = np.random.normal(0, 0.02, len(dates))
    
    # Generate Southbound flows
    trend = np.arange(len(dates)) / len(dates)
    southbound_flows = 1000000 * (1 + 0.2 * trend) + np.random.normal(0, 200000, len(dates))
    
    # Create DataFrames
    volatility_data = pd.DataFrame({
        'date': dates,
        'volatility': volatility
    })
    
    returns_data = pd.DataFrame({
        'date': dates,
        'returns': returns
    })
    
    southbound_flows_data = pd.DataFrame({
        'date': dates,
        'southbound_flow': southbound_flows
    })
    
    return volatility_data, southbound_flows_data, returns_data

def main():
    """
    Main execution function
    """
    # Create sample data
    volatility_data, southbound_flows, returns_data = create_sample_data()
    
    # Initialize analysis
    ml_forecasting = MLVolatilityForecasting(volatility_data, southbound_flows, returns_data)
    
    # Run complete analysis
    results = ml_forecasting.run_complete_analysis()
    
    return ml_forecasting

if __name__ == "__main__":
    ml_forecasting = main()