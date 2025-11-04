#!/usr/bin/env python3
"""
Risk-Averse Reinforcement Learning Trading System
Main execution script for training and evaluating RL trading agents
"""

import argparse
import sys
from train_agents import train_agents
from evaluate_strategies import evaluate_all_strategies, plot_performance_comparison, create_results_table

def main():
    parser = argparse.ArgumentParser(description='Risk-Averse RL Trading System')
    parser.add_argument('--mode', choices=['train', 'evaluate', 'both'], default='both',
                       help='Mode to run: train, evaluate, or both')
    parser.add_argument('--symbol', default='SPY', help='Stock symbol to trade')
    parser.add_argument('--train-start', default='2020-01-01', help='Training start date')
    parser.add_argument('--train-end', default='2022-12-31', help='Training end date')
    parser.add_argument('--test-start', default='2023-01-01', help='Testing start date')
    parser.add_argument('--test-end', default='2023-12-31', help='Testing end date')
    
    args = parser.parse_args()
    
    print("="*60)
    print("RISK-AVERSE REINFORCEMENT LEARNING TRADING SYSTEM")
    print("="*60)
    
    if args.mode in ['train', 'both']:
        print(f"\n🚀 TRAINING PHASE")
        print(f"Symbol: {args.symbol}")
        print(f"Period: {args.train_start} to {args.train_end}")
        
        try:
            train_agents(args.symbol, args.train_start, args.train_end)
            print("✅ Training completed successfully!")
        except Exception as e:
            print(f"❌ Training failed: {e}")
            sys.exit(1)
    
    if args.mode in ['evaluate', 'both']:
        print(f"\n📊 EVALUATION PHASE")
        print(f"Symbol: {args.symbol}")
        print(f"Period: {args.test_start} to {args.test_end}")
        
        try:
            results, portfolio_histories = evaluate_all_strategies(
                args.symbol, args.test_start, args.test_end
            )
            
            # Generate reports
            plot_performance_comparison(portfolio_histories, results)
            create_results_table(results)
            
            print("✅ Evaluation completed successfully!")
            print("\n📈 SUMMARY RESULTS:")
            
            for strategy, metrics in results.items():
                print(f"\n{strategy}:")
                print(f"  Total Return: {metrics['total_return']*100:.2f}%")
                print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
                print(f"  Max Drawdown: {metrics['max_drawdown']*100:.2f}%")
                print(f"  Final Value: ${metrics['final_portfolio_value']:,.0f}")
            
        except Exception as e:
            print(f"❌ Evaluation failed: {e}")
            sys.exit(1)
    
    print(f"\n🎯 PROJECT GOALS ACHIEVED:")
    print("✅ Risk-averse RL agent with reward shaping")
    print("✅ Custom trading environment with transaction costs")
    print("✅ Performance comparison vs risk-neutral and buy-hold")
    print("✅ Analysis across market conditions")
    
    print(f"\n📁 Output files saved in: /Users/malharshinde/Desktop/M.Tech/IPM/")

if __name__ == "__main__":
    main()
