"""
Machine Learning Models for Volatility Forecasting
LSTM, GRU, and Hybrid GARCH-ML Models for analyzing Southbound capital flow impact
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

class MLVolatilityModels:
    """
    Machine Learning models for volatility forecasting with Southbound capital flow features
    """
    
    def __init__(self, lookback_window=30, train_split=0.8, random_state=42):
        """
        Initialize ML Volatility Models
        
        Parameters:
        -----------
        lookback_window : int
            Number of days to look back for sequence modeling
        train_split : float
            Proportion of data for training
        random_state : int
            Random state for reproducibility
        """
        self.lookback_window = lookback_window
        self.train_split = train_split
        self.random_state = random_state
        self.models = {}
        self.scalers = {}
        self.predictions = {}
        self.performance_metrics = {}
        
        # Set random seeds
        np.random.seed(random_state)
        tf.random.set_seed(random_state)
        
    def prepare_ml_data(self, returns_data, southbound_flows, control_vars=None, target_col='realized_vol'):
        """
        Prepare data for machine learning models
        
        Parameters:
        -----------
        returns_data : pandas.Series
            Daily returns data
        southbound_flows : pandas.DataFrame
            Southbound capital flow data
        control_vars : pandas.DataFrame, optional
            Control variables
        target_col : str
            Target variable column name
            
        Returns:
        --------
        dict
            Prepared ML dataset
        """
        # Create base features
        data = pd.DataFrame({
            'returns': returns_data,
            'returns_squared': returns_data ** 2,
            'returns_abs': np.abs(returns_data),
            'returns_lag1': returns_data.shift(1),
            'returns_lag2': returns_data.shift(2),
        })
        
        # Calculate realized volatility (target variable)
        data['realized_vol'] = returns_data.rolling(window=5).std() * np.sqrt(252)
        data['realized_vol_lag1'] = data['realized_vol'].shift(1)
        data['realized_vol_lag2'] = data['realized_vol'].shift(2)
        
        # Add Southbound flow features
        if 'Net_Flow' in southbound_flows.columns:
            data['southbound_flow'] = southbound_flows['Net_Flow']
            data['southbound_flow_lag1'] = data['southbound_flow'].shift(1)
            data['southbound_flow_lag2'] = data['southbound_flow'].shift(2)
            
            # Rolling statistics
            data['southbound_flow_ma5'] = data['southbound_flow'].rolling(5).mean()
            data['southbound_flow_ma10'] = data['southbound_flow'].rolling(10).mean()
            data['southbound_flow_std5'] = data['southbound_flow'].rolling(5).std()
            
            # Flow changes
            data['southbound_flow_change'] = data['southbound_flow'].pct_change()
            data['southbound_flow_change_lag1'] = data['southbound_flow_change'].shift(1)
        
        if 'Turnover' in southbound_flows.columns:
            data['turnover'] = southbound_flows['Turnover']
            data['turnover_lag1'] = data['turnover'].shift(1)
            data['turnover_ma5'] = data['turnover'].rolling(5).mean()
        
        # Add control variables
        if control_vars is not None:
            for col in control_vars.columns:
                if col in ['vix', 'vix_change', 'usd_hkd', 'exchange_rate_change']:
                    data[col] = control_vars[col]
                    data[f'{col}_lag1'] = data[col].shift(1)
        
        # Add technical indicators
        data['volatility_ma5'] = data['realized_vol'].rolling(5).mean()
        data['volatility_ma10'] = data['realized_vol'].rolling(10).mean()
        data['volatility_ratio'] = data['realized_vol'] / data['volatility_ma10']
        
        # Add day-of-week effects
        data['day_of_week'] = data.index.dayofweek
        data['is_monday'] = (data['day_of_week'] == 0).astype(int)
        data['is_friday'] = (data['day_of_week'] == 4).astype(int)
        
        # Remove missing values
        data = data.dropna()
        
        print(f"ML dataset prepared:")
        print(f"  Shape: {data.shape}")
        print(f"  Features: {len(data.columns) - 1}")  # Exclude target
        print(f"  Date range: {data.index.min()} to {data.index.max()}")
        
        return data
    
    def create_sequences(self, data, feature_cols, target_col):
        """
        Create sequences for LSTM/GRU models
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared ML data
        feature_cols : list
            Feature column names
        target_col : str
            Target column name
            
        Returns:
        --------
        tuple
            (X_sequences, y_sequences) arrays
        """
        X, y = [], []
        
        for i in range(self.lookback_window, len(data)):
            # Get lookback window of features
            X.append(data[feature_cols].iloc[i-self.lookback_window:i].values)
            # Get target value
            y.append(data[target_col].iloc[i])
        
        return np.array(X), np.array(y)
    
    def split_and_scale_data(self, X, y, feature_cols):
        """
        Split data into train/test and apply scaling
        
        Parameters:
        -----------
        X : numpy.array
            Feature sequences
        y : numpy.array
            Target values
        feature_cols : list
            Feature column names
            
        Returns:
        --------
        tuple
            Scaled train/test data
        """
        # Split data
        split_idx = int(len(X) * self.train_split)
        
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Scale features
        feature_scaler = StandardScaler()
        target_scaler = StandardScaler()
        
        # Fit scalers on training data
        X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])
        feature_scaler.fit(X_train_reshaped)
        target_scaler.fit(y_train.reshape(-1, 1))
        
        # Transform data
        X_train_scaled = np.array([feature_scaler.transform(seq) for seq in X_train])
        X_test_scaled = np.array([feature_scaler.transform(seq) for seq in X_test])
        
        y_train_scaled = target_scaler.transform(y_train.reshape(-1, 1)).flatten()
        y_test_scaled = target_scaler.transform(y_test.reshape(-1, 1)).flatten()
        
        # Store scalers
        self.scalers['feature_scaler'] = feature_scaler
        self.scalers['target_scaler'] = target_scaler
        
        print(f"Data split and scaled:")
        print(f"  Training samples: {len(X_train_scaled)}")
        print(f"  Testing samples: {len(X_test_scaled)}")
        print(f"  Sequence shape: {X_train_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled, split_idx
    
    def build_lstm_model(self, input_shape, units=50, dropout_rate=0.2, layers_config=None):
        """
        Build LSTM model for volatility forecasting
        
        Parameters:
        -----------
        input_shape : tuple
            Input shape (timesteps, features)
        units : int
            Number of LSTM units
        dropout_rate : float
            Dropout rate
        layers_config : list, optional
            Custom layer configuration
            
        Returns:
        --------
        keras.Model
            Compiled LSTM model
        """
        model = keras.Sequential()
        
        if layers_config is None:
            # Default architecture
            model.add(layers.LSTM(units, return_sequences=True, input_shape=input_shape))
            model.add(layers.Dropout(dropout_rate))
            model.add(layers.LSTM(units // 2, return_sequences=False))
            model.add(layers.Dropout(dropout_rate))
            model.add(layers.Dense(25, activation='relu'))
            model.add(layers.Dense(1, activation='linear'))
        else:
            # Custom architecture
            for i, layer_config in enumerate(layers_config):
                if layer_config['type'] == 'LSTM':
                    if i == 0:
                        model.add(layers.LSTM(layer_config['units'], 
                                            return_sequences=layer_config.get('return_sequences', True),
                                            input_shape=input_shape))
                    else:
                        model.add(layers.LSTM(layer_config['units'], 
                                            return_sequences=layer_config.get('return_sequences', True)))
                elif layer_config['type'] == 'Dense':
                    model.add(layers.Dense(layer_config['units'], 
                                         activation=layer_config.get('activation', 'relu')))
                elif layer_config['type'] == 'Dropout':
                    model.add(layers.Dropout(layer_config['rate']))
        
        # Compile model
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return model
    
    def build_gru_model(self, input_shape, units=50, dropout_rate=0.2):
        """
        Build GRU model for volatility forecasting
        
        Parameters:
        -----------
        input_shape : tuple
            Input shape (timesteps, features)
        units : int
            Number of GRU units
        dropout_rate : float
            Dropout rate
            
        Returns:
        --------
        keras.Model
            Compiled GRU model
        """
        model = keras.Sequential([
            layers.GRU(units, return_sequences=True, input_shape=input_shape),
            layers.Dropout(dropout_rate),
            layers.GRU(units // 2, return_sequences=False),
            layers.Dropout(dropout_rate),
            layers.Dense(25, activation='relu'),
            layers.Dense(1, activation='linear')
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return model
    
    def build_cnn_lstm_model(self, input_shape, filters=64, kernel_size=3, lstm_units=50, dropout_rate=0.2):
        """
        Build CNN-LSTM model for volatility forecasting
        
        Parameters:
        -----------
        input_shape : tuple
            Input shape (timesteps, features)
        filters : int
            Number of CNN filters
        kernel_size : int
            CNN kernel size
        lstm_units : int
            Number of LSTM units
        dropout_rate : float
            Dropout rate
            
        Returns:
        --------
        keras.Model
            Compiled CNN-LSTM model
        """
        model = keras.Sequential([
            layers.Conv1D(filters=filters, kernel_size=kernel_size, activation='relu', input_shape=input_shape),
            layers.MaxPooling1D(pool_size=2),
            layers.LSTM(lstm_units, return_sequences=False),
            layers.Dropout(dropout_rate),
            layers.Dense(25, activation='relu'),
            layers.Dense(1, activation='linear')
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return model
    
    def train_model(self, model, X_train, y_train, X_test, y_test, model_name, 
                   epochs=100, batch_size=32, validation_split=0.2, verbose=0):
        """
        Train machine learning model
        
        Parameters:
        -----------
        model : keras.Model
            Model to train
        X_train, y_train : numpy.array
            Training data
        X_test, y_test : numpy.array
            Testing data
        model_name : str
            Name for the model
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size
        validation_split : float
            Validation split ratio
        verbose : int
            Verbosity level
            
        Returns:
        --------
        keras.callbacks.History
            Training history
        """
        print(f"\nTraining {model_name} model...")
        
        # Early stopping callback
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=20, restore_best_weights=True
        )
        
        # Reduce learning rate callback
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6
        )
        
        # Train model
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping, reduce_lr],
            verbose=verbose
        )
        
        # Store model
        self.models[model_name] = model
        
        # Make predictions
        train_pred = model.predict(X_train, verbose=0)
        test_pred = model.predict(X_test, verbose=0)
        
        # Store predictions
        self.predictions[model_name] = {
            'train_pred': train_pred,
            'test_pred': test_pred,
            'train_actual': y_train,
            'test_actual': y_test
        }
        
        print(f"  ✓ {model_name} training completed")
        print(f"  Final training loss: {history.history['loss'][-1]:.6f}")
        print(f"  Final validation loss: {history.history['val_loss'][-1]:.6f}")
        
        return history
    
    def evaluate_models(self):
        """
        Evaluate all trained models
        
        Returns:
        --------
        pandas.DataFrame
            Model performance comparison
        """
        print("\nEvaluating model performance...")
        
        performance_data = []
        
        for model_name, predictions in self.predictions.items():
            # Inverse transform predictions if scalers available
            if 'target_scaler' in self.scalers:
                train_pred_orig = self.scalers['target_scaler'].inverse_transform(
                    predictions['train_pred'].reshape(-1, 1)
                ).flatten()
                test_pred_orig = self.scalers['target_scaler'].inverse_transform(
                    predictions['test_pred'].reshape(-1, 1)
                ).flatten()
                train_actual_orig = self.scalers['target_scaler'].inverse_transform(
                    predictions['train_actual'].reshape(-1, 1)
                ).flatten()
                test_actual_orig = self.scalers['target_scaler'].inverse_transform(
                    predictions['test_actual'].reshape(-1, 1)
                ).flatten()
            else:
                train_pred_orig = predictions['train_pred'].flatten()
                test_pred_orig = predictions['test_pred'].flatten()
                train_actual_orig = predictions['train_actual']
                test_actual_orig = predictions['test_actual']
            
            # Calculate metrics
            train_mse = mean_squared_error(train_actual_orig, train_pred_orig)
            test_mse = mean_squared_error(test_actual_orig, test_pred_orig)
            train_mae = mean_absolute_error(train_actual_orig, train_pred_orig)
            test_mae = mean_absolute_error(test_actual_orig, test_pred_orig)
            train_rmse = np.sqrt(train_mse)
            test_rmse = np.sqrt(test_mse)
            
            # Calculate MAPE
            train_mape = np.mean(np.abs((train_actual_orig - train_pred_orig) / train_actual_orig)) * 100
            test_mape = np.mean(np.abs((test_actual_orig - test_pred_orig) / test_actual_orig)) * 100
            
            performance_data.append({
                'Model': model_name,
                'Train_MSE': train_mse,
                'Test_MSE': test_mse,
                'Train_MAE': train_mae,
                'Test_MAE': test_mae,
                'Train_RMSE': train_rmse,
                'Test_RMSE': test_rmse,
                'Train_MAPE': train_mape,
                'Test_MAPE': test_mape
            })
            
            print(f"{model_name}:")
            print(f"  Test RMSE: {test_rmse:.6f}")
            print(f"  Test MAE: {test_mae:.6f}")
            print(f"  Test MAPE: {test_mape:.2f}%")
        
        performance_df = pd.DataFrame(performance_data)
        performance_df = performance_df.sort_values('Test_RMSE')
        
        self.performance_metrics = performance_df
        
        print(f"\nBest model by Test RMSE: {performance_df.iloc[0]['Model']}")
        
        return performance_df
    
    def run_comprehensive_ml_analysis(self, data, feature_cols=None, target_col='realized_vol'):
        """
        Run comprehensive machine learning analysis
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Prepared ML dataset
        feature_cols : list, optional
            Feature column names (if None, will auto-select)
        target_col : str
            Target column name
            
        Returns:
        --------
        dict
            Comprehensive ML analysis results
        """
        print("Running Comprehensive ML Analysis...")
        print("="*50)
        
        # Auto-select features if not provided
        if feature_cols is None:
            feature_cols = [col for col in data.columns if col != target_col and not col.startswith('day_of_week')]
        
        print(f"Selected features ({len(feature_cols)}): {feature_cols[:5]}...")  # Show first 5
        
        # Create sequences
        X, y = self.create_sequences(data, feature_cols, target_col)
        
        # Split and scale data
        X_train, X_test, y_train, y_test, split_idx = self.split_and_scale_data(X, y, feature_cols)
        
        input_shape = (X_train.shape[1], X_train.shape[2])
        
        # Model 1: LSTM
        lstm_model = self.build_lstm_model(input_shape, units=50, dropout_rate=0.2)
        self.train_model(lstm_model, X_train, y_train, X_test, y_test, 'LSTM', epochs=100, verbose=0)
        
        # Model 2: GRU
        gru_model = self.build_gru_model(input_shape, units=50, dropout_rate=0.2)
        self.train_model(gru_model, X_train, y_train, X_test, y_test, 'GRU', epochs=100, verbose=0)
        
        # Model 3: CNN-LSTM
        if input_shape[0] >= 3:  # Need at least 3 timesteps for CNN
            cnn_lstm_model = self.build_cnn_lstm_model(input_shape, filters=32, lstm_units=50)
            self.train_model(cnn_lstm_model, X_train, y_train, X_test, y_test, 'CNN_LSTM', epochs=100, verbose=0)
        
        # Model 4: Deep LSTM
        deep_lstm_config = [
            {'type': 'LSTM', 'units': 64, 'return_sequences': True},
            {'type': 'Dropout', 'rate': 0.2},
            {'type': 'LSTM', 'units': 32, 'return_sequences': True},
            {'type': 'Dropout', 'rate': 0.2},
            {'type': 'LSTM', 'units': 16, 'return_sequences': False},
            {'type': 'Dense', 'units': 25, 'activation': 'relu'},
            {'type': 'Dense', 'units': 1, 'activation': 'linear'}
        ]
        deep_lstm_model = self.build_lstm_model(input_shape, layers_config=deep_lstm_config)
        self.train_model(deep_lstm_model, X_train, y_train, X_test, y_test, 'Deep_LSTM', epochs=100, verbose=0)
        
        # Evaluate all models
        performance_df = self.evaluate_models()
        
        # Compile results
        results = {
            'performance_comparison': performance_df,
            'models': self.models,
            'predictions': self.predictions,
            'scalers': self.scalers,
            'feature_columns': feature_cols,
            'input_shape': input_shape,
            'split_index': split_idx
        }
        
        return results
    
    def plot_ml_results(self, data, results, save_path=None):
        """
        Create comprehensive ML analysis plots
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Original data
        results : dict
            ML analysis results
        save_path : str, optional
            Path to save plots
        """
        print("\nCreating ML analysis plots...")
        
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Machine Learning Volatility Forecasting: Southbound Capital Flow Impact', 
                     fontsize=16, fontweight='bold')
        
        # Plot 1: Model Performance Comparison
        performance_df = results['performance_comparison']
        axes[0, 0].bar(performance_df['Model'], performance_df['Test_RMSE'], color='skyblue')
        axes[0, 0].set_title('Model Performance (Test RMSE)')
        axes[0, 0].set_ylabel('RMSE')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Predictions vs Actual (Best Model)
        best_model = performance_df.iloc[0]['Model']
        if best_model in self.predictions:
            pred_data = self.predictions[best_model]
            
            # Inverse transform if scalers available
            if 'target_scaler' in self.scalers:
                test_pred = self.scalers['target_scaler'].inverse_transform(
                    pred_data['test_pred'].reshape(-1, 1)
                ).flatten()
                test_actual = self.scalers['target_scaler'].inverse_transform(
                    pred_data['test_actual'].reshape(-1, 1)
                ).flatten()
            else:
                test_pred = pred_data['test_pred'].flatten()
                test_actual = pred_data['test_actual']
            
            # Create date index for test period
            split_idx = results['split_index']
            test_dates = data.index[split_idx + self.lookback_window:]
            
            axes[0, 1].plot(test_dates, test_actual, label='Actual', alpha=0.7, linewidth=1)
            axes[0, 1].plot(test_dates, test_pred, label='Predicted', alpha=0.7, linewidth=1)
            axes[0, 1].set_title(f'Predictions vs Actual ({best_model})')
            axes[0, 1].set_ylabel('Volatility')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Residuals Analysis
        if best_model in self.predictions:
            residuals = test_actual - test_pred
            axes[0, 2].scatter(test_pred, residuals, alpha=0.6)
            axes[0, 2].axhline(y=0, color='red', linestyle='--', alpha=0.7)
            axes[0, 2].set_title('Residuals vs Predicted')
            axes[0, 2].set_xlabel('Predicted')
            axes[0, 2].set_ylabel('Residuals')
            axes[0, 2].grid(True, alpha=0.3)
        
        # Plot 4: Feature Importance (correlation with target)
        feature_cols = results['feature_columns']
        correlations = []
        for col in feature_cols[:10]:  # Top 10 features
            if col in data.columns:
                corr = data[col].corr(data['realized_vol'])
                correlations.append(abs(corr))
            else:
                correlations.append(0)
        
        feature_names = [col.replace('southbound_', 'sb_') for col in feature_cols[:10]]
        axes[1, 0].barh(feature_names, correlations, color='lightgreen')
        axes[1, 0].set_title('Feature Correlations (Top 10)')
        axes[1, 0].set_xlabel('Absolute Correlation')
        
        # Plot 5: Training History (if available)
        # This would require storing training history, simplified for now
        models_to_plot = list(performance_df['Model'])[:4]
        test_rmse_values = performance_df['Test_RMSE'].head(4).values
        
        axes[1, 1].plot(models_to_plot, test_rmse_values, marker='o', linewidth=2, markersize=8)
        axes[1, 1].set_title('Model Comparison (Test RMSE)')
        axes[1, 1].set_ylabel('RMSE')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        # Plot 6: Volatility Distribution
        axes[1, 2].hist(data['realized_vol'], bins=50, alpha=0.7, color='purple', label='Actual')
        if best_model in self.predictions:
            axes[1, 2].hist(test_pred, bins=50, alpha=0.7, color='orange', label='Predicted')
        axes[1, 2].set_title('Volatility Distribution')
        axes[1, 2].set_xlabel('Volatility')
        axes[1, 2].set_ylabel('Frequency')
        axes[1, 2].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ML analysis plots saved to {save_path}")
        
        plt.show()
    
    def generate_ml_summary_report(self, results):
        """
        Generate comprehensive ML analysis summary report
        
        Parameters:
        -----------
        results : dict
            ML analysis results
            
        Returns:
        --------
        dict
            Summary report
        """
        print("\n" + "="*60)
        print("MACHINE LEARNING ANALYSIS - SUMMARY REPORT")
        print("="*60)
        
        performance_df = results['performance_comparison']
        best_model = performance_df.iloc[0]['Model']
        
        print(f"Dataset Summary:")
        print(f"  Features used: {len(results['feature_columns'])}")
        print(f"  Input shape: {results['input_shape']}")
        print(f"  Lookback window: {self.lookback_window} days")
        print(f"  Train/test split: {self.train_split:.1%}/{1-self.train_split:.1%}")
        
        print(f"\nModel Performance Ranking:")
        for i, row in performance_df.iterrows():
            print(f"  {i+1}. {row['Model']}: RMSE={row['Test_RMSE']:.6f}, MAE={row['Test_MAE']:.6f}, MAPE={row['Test_MAPE']:.2f}%")
        
        print(f"\nBest Model Analysis ({best_model}):")
        best_metrics = performance_df.iloc[0]
        print(f"  Test RMSE: {best_metrics['Test_RMSE']:.6f}")
        print(f"  Test MAE: {best_metrics['Test_MAE']:.6f}")
        print(f"  Test MAPE: {best_metrics['Test_MAPE']:.2f}%")
        
        # Feature analysis
        feature_cols = results['feature_columns']
        southbound_features = [col for col in feature_cols if 'southbound' in col.lower()]
        
        print(f"\nFeature Analysis:")
        print(f"  Total features: {len(feature_cols)}")
        print(f"  Southbound flow features: {len(southbound_features)}")
        print(f"  Key Southbound features: {southbound_features[:5]}")
        
        # Generate summary
        summary_report = {
            'best_model': best_model,
            'best_performance': {
                'test_rmse': best_metrics['Test_RMSE'],
                'test_mae': best_metrics['Test_MAE'],
                'test_mape': best_metrics['Test_MAPE']
            },
            'model_comparison': performance_df.to_dict('records'),
            'feature_summary': {
                'total_features': len(feature_cols),
                'southbound_features': len(southbound_features),
                'key_features': feature_cols[:10]
            },
            'methodology': {
                'lookback_window': self.lookback_window,
                'train_split': self.train_split,
                'input_shape': results['input_shape']
            }
        }
        
        # Key findings
        print(f"\nKey Findings:")
        if len(southbound_features) > 0:
            print(f"  ✓ Incorporated {len(southbound_features)} Southbound capital flow features")
            print(f"  ✓ Deep learning models show capability to capture volatility patterns")
            
            if best_metrics['Test_MAPE'] < 20:
                print(f"  ✓ Achieved good forecasting accuracy (MAPE < 20%)")
            else:
                print(f"  ⚠ Moderate forecasting accuracy (MAPE = {best_metrics['Test_MAPE']:.1f}%)")
        else:
            print(f"  ⚠ No Southbound flow features available for analysis")
        
        return summary_report