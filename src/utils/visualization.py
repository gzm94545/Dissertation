"""
Visualization Utilities for Southbound Capital Flow Analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class Visualizer:
    """
    Comprehensive visualization suite for financial time series analysis
    """
    
    def __init__(self, figsize=(12, 8)):
        self.figsize = figsize
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                      '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    def plot_time_series(self, data, columns=None, title="Time Series Plot", 
                        save_path=None, interactive=False):
        """
        Plot time series data
        
        Parameters:
        -----------
        data : pd.DataFrame
            Time series data
        columns : list, optional
            Columns to plot. If None, plots all numeric columns
        title : str
            Plot title
        save_path : str, optional
            Path to save the plot
        interactive : bool
            Whether to create interactive plot
            
        Returns:
        --------
        matplotlib.figure.Figure or plotly.graph_objects.Figure
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns[:5]  # Limit to 5 series
        
        if interactive:
            return self._plot_interactive_time_series(data, columns, title, save_path)
        else:
            return self._plot_static_time_series(data, columns, title, save_path)
    
    def _plot_static_time_series(self, data, columns, title, save_path):
        """Static time series plot using matplotlib"""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for i, col in enumerate(columns):
            if col in data.columns:
                ax.plot(data.index, data[col], label=col, color=self.colors[i % len(self.colors)])
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def _plot_interactive_time_series(self, data, columns, title, save_path):
        """Interactive time series plot using plotly"""
        fig = go.Figure()
        
        for col in columns:
            if col in data.columns:
                fig.add_trace(go.Scatter(
                    x=data.index,
                    y=data[col],
                    mode='lines',
                    name=col,
                    line=dict(width=2)
                ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Value',
            hovermode='x unified',
            height=600
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def plot_event_study(self, cumulative_returns, event_window, title="Event Study Analysis", 
                        save_path=None):
        """
        Plot event study results
        
        Parameters:
        -----------
        cumulative_returns : pd.Series or pd.DataFrame
            Cumulative abnormal returns
        event_window : tuple
            Event window (start, end)
        title : str
            Plot title
        save_path : str, optional
            Path to save the plot
            
        Returns:
        --------
        matplotlib.figure.Figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if isinstance(cumulative_returns, pd.Series):
            ax.plot(cumulative_returns.index, cumulative_returns.values, 
                   linewidth=2, color=self.colors[0])
            ax.fill_between(cumulative_returns.index, cumulative_returns.values, 
                           alpha=0.3, color=self.colors[0])
        else:
            # Plot multiple series
            for i, col in enumerate(cumulative_returns.columns):
                ax.plot(cumulative_returns.index, cumulative_returns[col], 
                       linewidth=2, label=col, color=self.colors[i % len(self.colors)])
        
        # Add vertical line at event day (day 0)
        ax.axvline(x=0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Event Day')
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Days Relative to Event', fontsize=12)
        ax.set_ylabel('Cumulative Abnormal Returns', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_volatility_analysis(self, data, volatility_columns, title="Volatility Analysis", 
                                save_path=None):
        """
        Plot volatility analysis with multiple subplots
        
        Parameters:
        -----------
        data : pd.DataFrame
            Data containing returns and volatility
        volatility_columns : list
            List of volatility column names
        title : str
            Main title
        save_path : str, optional
            Path to save the plot
            
        Returns:
        --------
        matplotlib.figure.Figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # Returns plot
        if 'Returns' in data.columns:
            axes[0, 0].plot(data.index, data['Returns'], color=self.colors[0], alpha=0.7)
            axes[0, 0].set_title('Daily Returns')
            axes[0, 0].set_ylabel('Returns')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Volatility plot
        for i, col in enumerate(volatility_columns):
            if col in data.columns:
                axes[0, 1].plot(data.index, data[col], label=col, 
                               color=self.colors[i % len(self.colors)])
        axes[0, 1].set_title('Volatility Over Time')
        axes[0, 1].set_ylabel('Volatility')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Returns distribution
        if 'Returns' in data.columns:
            axes[1, 0].hist(data['Returns'].dropna(), bins=50, alpha=0.7, 
                           color=self.colors[1], density=True)
            axes[1, 0].set_title('Returns Distribution')
            axes[1, 0].set_xlabel('Returns')
            axes[1, 0].set_ylabel('Density')
        
        # Volatility distribution
        if volatility_columns and volatility_columns[0] in data.columns:
            axes[1, 1].hist(data[volatility_columns[0]].dropna(), bins=50, alpha=0.7,
                           color=self.colors[2], density=True)
            axes[1, 1].set_title('Volatility Distribution')
            axes[1, 1].set_xlabel('Volatility')
            axes[1, 1].set_ylabel('Density')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_correlation_matrix(self, data, title="Correlation Matrix", save_path=None):
        """
        Plot correlation matrix heatmap
        
        Parameters:
        -----------
        data : pd.DataFrame
            Data for correlation analysis
        title : str
            Plot title
        save_path : str, optional
            Path to save the plot
            
        Returns:
        --------
        matplotlib.figure.Figure
        """
        # Calculate correlation matrix
        corr_matrix = data.corr()
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create heatmap
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, ax=ax, cbar_kws={'shrink': 0.8})
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_impulse_response(self, irf_results, title="Impulse Response Functions", 
                             save_path=None):
        """
        Plot impulse response functions from VAR model
        
        Parameters:
        -----------
        irf_results : statsmodels IRF results
            Impulse response function results
        title : str
            Plot title
        save_path : str, optional
            Path to save the plot
            
        Returns:
        --------
        matplotlib.figure.Figure
        """
        n_vars = irf_results.irfs.shape[1]
        fig, axes = plt.subplots(n_vars, n_vars, figsize=(15, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        if n_vars == 1:
            axes = np.array([[axes]])
        elif n_vars == 2:
            axes = axes.reshape(2, 2)
        
        for i in range(n_vars):
            for j in range(n_vars):
                # Plot impulse response
                periods = range(len(irf_results.irfs[:, i, j]))
                axes[i, j].plot(periods, irf_results.irfs[:, i, j], 
                               color=self.colors[0], linewidth=2)
                
                # Add confidence intervals if available
                if hasattr(irf_results, 'stderr'):
                    upper = irf_results.irfs[:, i, j] + 1.96 * irf_results.stderr[:, i, j]
                    lower = irf_results.irfs[:, i, j] - 1.96 * irf_results.stderr[:, i, j]
                    axes[i, j].fill_between(periods, lower, upper, alpha=0.3, 
                                          color=self.colors[0])
                
                axes[i, j].axhline(y=0, color='black', linestyle='--', alpha=0.5)
                axes[i, j].set_title(f'Response of Var{i+1} to Shock in Var{j+1}')
                axes[i, j].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_garch_fit(self, returns, conditional_volatility, title="GARCH Model Fit", 
                      save_path=None):
        """
        Plot GARCH model fit
        
        Parameters:
        -----------
        returns : pd.Series
            Original returns
        conditional_volatility : pd.Series
            Fitted conditional volatility
        title : str
            Plot title
        save_path : str, optional
            Path to save the plot
            
        Returns:
        --------
        matplotlib.figure.Figure
        """
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # Returns plot
        axes[0].plot(returns.index, returns, color=self.colors[0], alpha=0.7)
        axes[0].set_title('Returns')
        axes[0].set_ylabel('Returns')
        axes[0].grid(True, alpha=0.3)
        
        # Conditional volatility plot
        axes[1].plot(conditional_volatility.index, conditional_volatility, 
                    color=self.colors[1], linewidth=2)
        axes[1].set_title('Conditional Volatility')
        axes[1].set_ylabel('Volatility')
        axes[1].grid(True, alpha=0.3)
        
        # Combined plot
        ax2 = axes[2].twinx()
        axes[2].plot(returns.index, returns, color=self.colors[0], alpha=0.5, label='Returns')
        ax2.plot(conditional_volatility.index, conditional_volatility, 
                color=self.colors[1], linewidth=2, label='Conditional Volatility')
        
        axes[2].set_title('Returns and Conditional Volatility')
        axes[2].set_xlabel('Date')
        axes[2].set_ylabel('Returns', color=self.colors[0])
        ax2.set_ylabel('Volatility', color=self.colors[1])
        
        # Add legends
        lines1, labels1 = axes[2].get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        axes[2].legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_forecast_comparison(self, actual, forecasts, title="Forecast Comparison", 
                               save_path=None):
        """
        Plot comparison between actual and forecasted values
        
        Parameters:
        -----------
        actual : pd.Series
            Actual values
        forecasts : dict
            Dictionary of forecasts {model_name: forecast_series}
        title : str
            Plot title
        save_path : str, optional
            Path to save the plot
            
        Returns:
        --------
        matplotlib.figure.Figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot actual values
        ax.plot(actual.index, actual, label='Actual', color='black', linewidth=2)
        
        # Plot forecasts
        for i, (model_name, forecast) in enumerate(forecasts.items()):
            ax.plot(forecast.index, forecast, label=model_name, 
                   color=self.colors[i % len(self.colors)], linewidth=2, alpha=0.8)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_residual_analysis(self, residuals, title="Residual Analysis", save_path=None):
        """
        Plot comprehensive residual analysis
        
        Parameters:
        -----------
        residuals : pd.Series
            Model residuals
        title : str
            Plot title
        save_path : str, optional
            Path to save the plot
            
        Returns:
        --------
        matplotlib.figure.Figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # Residuals over time
        axes[0, 0].plot(residuals.index, residuals, color=self.colors[0], alpha=0.7)
        axes[0, 0].axhline(y=0, color='red', linestyle='--', alpha=0.7)
        axes[0, 0].set_title('Residuals Over Time')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residual distribution
        axes[0, 1].hist(residuals.dropna(), bins=50, alpha=0.7, color=self.colors[1], 
                       density=True)
        axes[0, 1].set_title('Residual Distribution')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Density')
        
        # Q-Q plot
        from scipy.stats import probplot
        probplot(residuals.dropna(), dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot')
        
        # ACF of residuals
        from statsmodels.tsa.stattools import acf
        try:
            residual_acf = acf(residuals.dropna(), nlags=20, fft=True)
            axes[1, 1].stem(range(len(residual_acf)), residual_acf)
            axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
            axes[1, 1].set_title('Autocorrelation of Residuals')
            axes[1, 1].set_xlabel('Lag')
            axes[1, 1].set_ylabel('ACF')
        except:
            axes[1, 1].text(0.5, 0.5, 'ACF calculation failed', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig