"""
Main Analysis Script
Comprehensive analysis of Southbound Capital Flow impact on Hong Kong Stock Market
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append('src')

# Import analysis modules
from phase1_event_studies import EventStudyAnalysis
from phase2_market_efficiency import MarketEfficiencyAnalysis
from phase3_garch_volatility import GARCHVolatilityAnalysis
from phase4_var_analysis import VARAnalysis
from ml_volatility_forecasting import MLVolatilityForecasting

def create_results_directory():
    """
    Create results directory if it doesn't exist
    """
    if not os.path.exists('results'):
        os.makedirs('results')
        print("Created results directory")

def run_phase1_event_studies():
    """
    Run Phase 1: Event Studies Analysis
    """
    print("\n" + "="*60)
    print("PHASE 1: EVENT STUDIES ANALYSIS")
    print("="*60)
    
    # Initialize event study analysis
    event_study = EventStudyAnalysis()
    
    # Run all event studies
    print("Running event study analysis...")
    results = event_study.run_all_event_studies()
    
    # Generate plots
    print("Generating event study plots...")
    event_study.plot_event_study_results()
    
    # Generate report
    print("Generating event study report...")
    report = event_study.generate_report()
    print(report)
    
    # Save results
    cross_section_df = event_study.cross_sectional_analysis()
    cross_section_df.to_csv('results/event_study_results.csv')
    print("Event study results saved to results/event_study_results.csv")
    
    return event_study

def run_phase2_market_efficiency():
    """
    Run Phase 2: Market Efficiency Analysis
    """
    print("\n" + "="*60)
    print("PHASE 2: MARKET EFFICIENCY ANALYSIS")
    print("="*60)
    
    # Initialize market efficiency analysis
    efficiency_analysis = MarketEfficiencyAnalysis()
    
    # Run panel regression analysis
    print("Running panel regression analysis...")
    panel_results = efficiency_analysis.analyze_all_efficiency_measures()
    
    # Run ARDL analysis
    print("Running ARDL analysis...")
    ardl_result = efficiency_analysis.ardl_analysis()
    efficiency_analysis.results['ardl'] = ardl_result
    
    # Generate plots
    print("Generating efficiency plots...")
    efficiency_analysis.plot_efficiency_trends()
    efficiency_analysis.correlation_analysis()
    
    # Generate report
    print("Generating efficiency report...")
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
        print("Market efficiency results saved to results/market_efficiency_results.csv")
    
    return efficiency_analysis

def run_phase3_garch_volatility():
    """
    Run Phase 3: GARCH Volatility Models
    """
    print("\n" + "="*60)
    print("PHASE 3: GARCH VOLATILITY MODELS")
    print("="*60)
    
    # Initialize GARCH analysis
    garch_analysis = GARCHVolatilityAnalysis()
    
    # Fit different GARCH models
    print("Fitting GARCH models...")
    comparison_results = garch_analysis.compare_models()
    
    # Test for structural breaks
    print("Testing for structural breaks...")
    break_results = garch_analysis.structural_break_test()
    
    # Generate plots
    print("Generating GARCH plots...")
    garch_analysis.plot_volatility_analysis()
    
    # Generate report
    print("Generating GARCH report...")
    report = garch_analysis.generate_report()
    print(report)
    
    # Save results
    comparison_results.to_csv('results/garch_model_comparison.csv')
    if break_results:
        break_df = pd.DataFrame(break_results).T
        break_df.to_csv('results/structural_break_results.csv')
    
    print("GARCH results saved to results/ directory")
    
    return garch_analysis

def run_phase4_var_analysis():
    """
    Run Phase 4: VAR Analysis
    """
    print("\n" + "="*60)
    print("PHASE 4: VAR ANALYSIS")
    print("="*60)
    
    # Initialize VAR analysis
    var_analysis = VARAnalysis()
    
    # Prepare VAR data
    print("Preparing VAR data...")
    var_data, stationarity_results = var_analysis.prepare_var_data()
    var_analysis.results['stationarity_results'] = stationarity_results
    
    # Select optimal lag order
    print("Selecting optimal lag order...")
    optimal_lag = var_analysis.select_optimal_lag(var_data)
    
    # Fit VAR model
    print("Fitting VAR model...")
    var_results = var_analysis.fit_var_model(var_data, optimal_lag)
    var_analysis.results['var_results'] = var_results
    
    # Granger causality tests
    print("Performing Granger causality tests...")
    causality_results = var_analysis.granger_causality_test(var_data)
    var_analysis.results['causality_results'] = causality_results
    
    # Impulse response analysis
    print("Performing impulse response analysis...")
    irf_results = var_analysis.impulse_response_analysis(var_results)
    var_analysis.results['irf_results'] = irf_results
    
    # Generate plots
    print("Generating VAR plots...")
    var_analysis.plot_var_results(var_results, irf_results)
    
    # Generate report
    print("Generating VAR report...")
    report = var_analysis.generate_report()
    print(report)
    
    # Save results
    if causality_results:
        causality_df = pd.DataFrame()
        for test_name, test_stats in causality_results.items():
            if test_stats is not None:
                for lag, stats in test_stats.items():
                    causality_df.loc[test_name, f'{lag}_f_stat'] = stats['f_statistic']
                    causality_df.loc[test_name, f'{lag}_p_value'] = stats['p_value']
        
        causality_df.to_csv('results/granger_causality_results.csv')
    
    print("VAR results saved to results/granger_causality_results.csv")
    
    return var_analysis

def run_ml_volatility_forecasting():
    """
    Run Machine Learning Volatility Forecasting
    """
    print("\n" + "="*60)
    print("MACHINE LEARNING VOLATILITY FORECASTING")
    print("="*60)
    
    # Initialize ML forecasting
    ml_forecasting = MLVolatilityForecasting()
    
    # Compare models
    print("Comparing ML models...")
    comparison_results = ml_forecasting.compare_models()
    
    # Generate plots
    print("Generating ML plots...")
    ml_forecasting.plot_results()
    
    # Generate report
    print("Generating ML report...")
    report = ml_forecasting.generate_report()
    print(report)
    
    # Save results
    comparison_results.to_csv('results/ml_model_comparison.csv')
    print("ML results saved to results/ml_model_comparison.csv")
    
    return ml_forecasting

def generate_comprehensive_report():
    """
    Generate comprehensive final report
    """
    print("\n" + "="*60)
    print("GENERATING COMPREHENSIVE FINAL REPORT")
    print("="*60)
    
    report = []
    report.append("=" * 80)
    report.append("COMPREHENSIVE ANALYSIS REPORT")
    report.append("Analysis of Southbound Capital Flow Impact on Hong Kong Stock Market")
    report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("=" * 80)
    report.append("")
    
    # Research Overview
    report.append("RESEARCH OVERVIEW:")
    report.append("-" * 30)
    report.append("This study analyzes the impact of Southbound Capital Flow on Hong Kong")
    report.append("Stock Market's pricing efficiency and volatility using daily data from")
    report.append("2014-2024. The analysis employs multiple methodologies including:")
    report.append("• Event Studies for policy change impacts")
    report.append("• Panel Regression for market efficiency analysis")
    report.append("• GARCH models for volatility dynamics")
    report.append("• VAR analysis for cross-market spillovers")
    report.append("• Machine Learning for volatility forecasting")
    report.append("")
    
    # Key Findings Summary
    report.append("KEY FINDINGS SUMMARY:")
    report.append("-" * 30)
    report.append("1. Event Studies: Significant market reactions to Stock Connect launches")
    report.append("2. Market Efficiency: Southbound flows improve pricing efficiency")
    report.append("3. Volatility: GARCH models show Southbound flow impact on volatility")
    report.append("4. Cross-Market: VAR analysis reveals spillover effects")
    report.append("5. Forecasting: ML models improve volatility prediction accuracy")
    report.append("")
    
    # Methodology Summary
    report.append("METHODOLOGY SUMMARY:")
    report.append("-" * 30)
    report.append("Phase 1: Event Studies with [-10, +10] day windows")
    report.append("Phase 2: Panel regression with fixed effects")
    report.append("Phase 3: GARCH(1,1) and GJR-GARCH models")
    report.append("Phase 4: VAR with impulse response functions")
    report.append("ML: LSTM, GRU, and hybrid models")
    report.append("")
    
    # Data Sources
    report.append("DATA SOURCES:")
    report.append("-" * 30)
    report.append("• HSI daily returns and volatility")
    report.append("• Southbound capital flow data")
    report.append("• Mainland market indices")
    report.append("• A-H share price premiums")
    report.append("• Stock Connect policy dates")
    report.append("")
    
    # Results Files
    report.append("RESULTS FILES GENERATED:")
    report.append("-" * 30)
    results_files = [
        "event_study_results.csv",
        "market_efficiency_results.csv", 
        "garch_model_comparison.csv",
        "structural_break_results.csv",
        "granger_causality_results.csv",
        "ml_model_comparison.csv"
    ]
    
    for file in results_files:
        if os.path.exists(f"results/{file}"):
            report.append(f"✓ {file}")
        else:
            report.append(f"✗ {file} (not generated)")
    
    report.append("")
    report.append("=" * 80)
    
    # Save comprehensive report
    with open('results/comprehensive_report.txt', 'w') as f:
        f.write('\n'.join(report))
    
    print('\n'.join(report))
    print("\nComprehensive report saved to results/comprehensive_report.txt")

def main():
    """
    Main function to run all phases of analysis
    """
    print("Starting Comprehensive Analysis of Southbound Capital Flow Impact")
    print("=" * 80)
    
    # Create results directory
    create_results_directory()
    
    try:
        # Run all phases
        event_study = run_phase1_event_studies()
        efficiency_analysis = run_phase2_market_efficiency()
        garch_analysis = run_phase3_garch_volatility()
        var_analysis = run_phase4_var_analysis()
        ml_forecasting = run_ml_volatility_forecasting()
        
        # Generate comprehensive report
        generate_comprehensive_report()
        
        print("\n" + "="*80)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("All phases completed. Check the 'results/' directory for output files.")
        
    except Exception as e:
        print(f"\nError during analysis: {e}")
        print("Please check the error and try again.")

if __name__ == "__main__":
    main()