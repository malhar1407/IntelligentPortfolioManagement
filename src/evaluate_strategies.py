import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from trading_environment import RiskAverseTradingEnv
from rl_agents import RiskAverseAgent, RiskNeutralAgent, BuyAndHoldStrategy, RiskNeutralTradingEnv
import warnings
warnings.filterwarnings('ignore')

def evaluate_all_strategies(symbol="SPY", test_start="2023-01-01", test_end="2023-12-31"):
    """Evaluate all three strategies on test data"""
    
    print(f"Evaluating strategies on {symbol} from {test_start} to {test_end}")
    
    # Create test environment
    test_env = RiskAverseTradingEnv(
        symbol=symbol,
        start_date=test_start,
        end_date=test_end,
        initial_balance=100000,
        transaction_cost=0.001
    )
    
    # Load trained agents
    risk_averse_agent = RiskAverseAgent(test_env)
    risk_averse_agent.load("/Users/malharshinde/Desktop/M.Tech/IPM/risk_averse_model")
    
    risk_neutral_env = RiskNeutralTradingEnv(test_env)
    risk_neutral_agent = RiskNeutralAgent(risk_neutral_env)
    risk_neutral_agent.load("/Users/malharshinde/Desktop/M.Tech/IPM/risk_neutral_model")
    
    buy_hold_strategy = BuyAndHoldStrategy()
    
    strategies = {
        'Risk-Averse RL': (risk_averse_agent, test_env),
        'Risk-Neutral RL': (risk_neutral_agent, risk_neutral_env),
        'Buy-and-Hold': (buy_hold_strategy, test_env)
    }
    
    results = {}
    portfolio_histories = {}
    
    # Evaluate each strategy
    for name, (agent, env) in strategies.items():
        print(f"Evaluating {name}...")
        
        obs = env.reset()
        done = False
        portfolio_history = [env.initial_balance]
        
        if name == 'Buy-and-Hold':
            agent.reset()
        
        while not done:
            action = agent.predict(obs)
            obs, reward, done, info = env.step(action)
            portfolio_history.append(info['portfolio_value'])
        
        metrics = env.get_portfolio_metrics()
        results[name] = metrics
        portfolio_histories[name] = portfolio_history
    
    return results, portfolio_histories

def plot_performance_comparison(portfolio_histories, results):
    """Create comprehensive performance comparison plots"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Portfolio value over time
    ax1 = axes[0, 0]
    for strategy, history in portfolio_histories.items():
        ax1.plot(history, label=strategy, linewidth=2)
    ax1.set_title('Portfolio Value Over Time')
    ax1.set_xlabel('Trading Days')
    ax1.set_ylabel('Portfolio Value ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Returns comparison
    ax2 = axes[0, 1]
    strategies = list(results.keys())
    returns = [results[s]['total_return'] * 100 for s in strategies]
    colors = ['green', 'blue', 'orange']
    bars = ax2.bar(strategies, returns, color=colors, alpha=0.7)
    ax2.set_title('Total Returns Comparison')
    ax2.set_ylabel('Total Return (%)')
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, ret in zip(bars, returns):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{ret:.1f}%', ha='center', va='bottom')
    
    # Risk metrics comparison
    ax3 = axes[1, 0]
    metrics = ['volatility', 'sharpe_ratio', 'max_drawdown']
    x = np.arange(len(strategies))
    width = 0.25
    
    for i, metric in enumerate(metrics):
        values = [results[s][metric] for s in strategies]
        ax3.bar(x + i*width, values, width, label=metric.replace('_', ' ').title())
    
    ax3.set_title('Risk Metrics Comparison')
    ax3.set_xlabel('Strategies')
    ax3.set_xticks(x + width)
    ax3.set_xticklabels(strategies)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Risk-Return scatter plot
    ax4 = axes[1, 1]
    for i, strategy in enumerate(strategies):
        ret = results[strategy]['total_return'] * 100
        vol = results[strategy]['volatility'] * 100
        ax4.scatter(vol, ret, s=100, label=strategy, color=colors[i])
        ax4.annotate(strategy, (vol, ret), xytext=(5, 5), 
                    textcoords='offset points', fontsize=9)
    
    ax4.set_title('Risk-Return Profile')
    ax4.set_xlabel('Volatility (%)')
    ax4.set_ylabel('Total Return (%)')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    plt.tight_layout()
    plt.savefig('/Users/malharshinde/Desktop/M.Tech/IPM/performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_results_table(results):
    """Create a detailed results comparison table"""
    
    df = pd.DataFrame(results).T
    df = df.round(4)
    
    # Format percentages
    percentage_cols = ['total_return', 'volatility', 'max_drawdown']
    for col in percentage_cols:
        df[col] = (df[col] * 100).round(2).astype(str) + '%'
    
    # Format ratios
    ratio_cols = ['sharpe_ratio', 'sortino_ratio']
    for col in ratio_cols:
        df[col] = df[col].round(3)
    
    # Format portfolio value
    df['final_portfolio_value'] = df['final_portfolio_value'].astype(float).round(0).astype(int)
    
    print("\n" + "="*80)
    print("STRATEGY PERFORMANCE COMPARISON")
    print("="*80)
    print(df.to_string())
    print("="*80)
    
    # Save to CSV
    df.to_csv('/Users/malharshinde/Desktop/M.Tech/IPM/results_comparison.csv')
    
    return df

def analyze_market_regimes(symbol="SPY", test_start="2023-01-01", test_end="2023-12-31"):
    """Analyze performance across different market conditions"""
    
    import yfinance as yf
    
    # Get market data
    ticker = yf.Ticker(symbol)
    market_data = ticker.history(start=test_start, end=test_end)
    market_data['Returns'] = market_data['Close'].pct_change()
    
    # Define market regimes based on volatility and returns
    volatility_threshold = market_data['Returns'].std()
    return_threshold = 0
    
    conditions = []
    for _, row in market_data.iterrows():
        if abs(row['Returns']) > volatility_threshold:
            if row['Returns'] > return_threshold:
                conditions.append('High Volatility Bull')
            else:
                conditions.append('High Volatility Bear')
        else:
            if row['Returns'] > return_threshold:
                conditions.append('Low Volatility Bull')
            else:
                conditions.append('Low Volatility Bear')
    
    market_data['Regime'] = conditions
    
    # Count regime occurrences
    regime_counts = pd.Series(conditions).value_counts()
    
    print("\nMARKET REGIME ANALYSIS")
    print("-" * 40)
    for regime, count in regime_counts.items():
        percentage = (count / len(conditions)) * 100
        print(f"{regime}: {count} days ({percentage:.1f}%)")
    
    return market_data

if __name__ == "__main__":
    # Evaluate all strategies
    results, portfolio_histories = evaluate_all_strategies()
    
    # Create visualizations
    plot_performance_comparison(portfolio_histories, results)
    
    # Create results table
    results_df = create_results_table(results)
    
    # Analyze market regimes
    market_analysis = analyze_market_regimes()
    
    print(f"\nResults saved to:")
    print("- Performance chart: /Users/malharshinde/Desktop/M.Tech/IPM/performance_comparison.png")
    print("- Results table: /Users/malharshinde/Desktop/M.Tech/IPM/results_comparison.csv")
