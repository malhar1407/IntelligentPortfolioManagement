import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from trading_environment import RiskAverseTradingEnv
from rl_agents import RiskAverseAgent, RiskNeutralAgent, BuyAndHoldStrategy, RiskNeutralTradingEnv
from train_agents import train_agents, evaluate_agent
import warnings
warnings.filterwarnings('ignore')

# Market regime definitions
MARKET_REGIMES = {
    'COVID-19 Crisis': {
        'train_start': '2019-01-01',
        'train_end': '2019-12-31', 
        'test_start': '2020-02-01',
        'test_end': '2020-06-30',
        'description': 'COVID-19 market crash and recovery'
    },
    '2008 Financial Crisis': {
        'train_start': '2006-01-01',
        'train_end': '2007-12-31',
        'test_start': '2008-01-01', 
        'test_end': '2009-06-30',
        'description': 'Global financial crisis period'
    },
    'Bull Market 2016-2017': {
        'train_start': '2014-01-01',
        'train_end': '2015-12-31',
        'test_start': '2016-01-01',
        'test_end': '2017-12-31', 
        'description': 'Strong upward market trend'
    },
    'Post-COVID Recovery': {
        'train_start': '2020-01-01',
        'train_end': '2020-12-31',
        'test_start': '2021-01-01',
        'test_end': '2022-06-30',
        'description': 'Market recovery and growth'
    }
}

# Symbols to test
SYMBOLS = {
    'SPY': 'S&P 500 ETF',
    '^NSEI': 'Nifty 50 Index',
    'NIFTYBEES.NS': 'Nifty 50 ETF (India)'  # Alternative for Nifty 50
}

def test_market_regime(symbol, regime_name, regime_config, retrain=True):
    """Test agents on a specific market regime"""
    
    print(f"\n{'='*80}")
    print(f"TESTING: {regime_name} - {SYMBOLS.get(symbol, symbol)}")
    print(f"Description: {regime_config['description']}")
    print(f"Train: {regime_config['train_start']} to {regime_config['train_end']}")
    print(f"Test: {regime_config['test_start']} to {regime_config['test_end']}")
    print(f"{'='*80}")
    
    try:
        # Train agents for this regime (if retrain=True)
        if retrain:
            print("🚀 Training agents for this regime...")
            train_agents(
                symbol=symbol,
                train_start=regime_config['train_start'],
                train_end=regime_config['train_end']
            )
        else:
            print("📊 Using pre-trained models...")
        
        # Create test environment
        test_env = RiskAverseTradingEnv(
            symbol=symbol,
            start_date=regime_config['test_start'],
            end_date=regime_config['test_end'],
            initial_balance=100000,
            transaction_cost=0.001
        )
        
        # Load agents
        risk_averse_agent = RiskAverseAgent(test_env)
        risk_averse_agent.load("/Users/malharshinde/Desktop/M.Tech/IPM/risk_averse_model")
        
        risk_neutral_env = RiskNeutralTradingEnv(test_env)
        risk_neutral_agent = RiskNeutralAgent(risk_neutral_env)
        risk_neutral_agent.load("/Users/malharshinde/Desktop/M.Tech/IPM/risk_neutral_model")
        
        buy_hold_strategy = BuyAndHoldStrategy()
        
        # Test each strategy
        strategies = {
            'Risk-Averse RL': (risk_averse_agent, test_env),
            'Risk-Neutral RL': (risk_neutral_agent, risk_neutral_env),
            'Buy-and-Hold': (buy_hold_strategy, test_env)
        }
        
        results = {}
        portfolio_histories = {}
        
        for name, (agent, env) in strategies.items():
            print(f"Testing {name}...")
            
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
        
    except Exception as e:
        print(f"❌ Error testing {regime_name} with {symbol}: {e}")
        return None, None

def plot_regime_comparison(all_results, regime_name, symbol):
    """Create comparison plots for a specific regime"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'{regime_name} - {SYMBOLS.get(symbol, symbol)} Performance', fontsize=16, fontweight='bold')
    
    strategies = list(all_results.keys())
    colors = ['green', 'blue', 'orange']
    
    # Portfolio evolution
    ax1 = axes[0, 0]
    for i, (strategy, history) in enumerate(all_results.items()):
        if 'portfolio_history' in history:
            ax1.plot(history['portfolio_history'], label=strategy, color=colors[i], linewidth=2)
    ax1.set_title('Portfolio Value Evolution')
    ax1.set_xlabel('Trading Days')
    ax1.set_ylabel('Portfolio Value ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Returns comparison
    ax2 = axes[0, 1]
    returns = [all_results[s]['metrics']['total_return'] * 100 for s in strategies]
    bars = ax2.bar(strategies, returns, color=colors, alpha=0.7)
    ax2.set_title('Total Returns (%)')
    ax2.set_ylabel('Return (%)')
    ax2.grid(True, alpha=0.3)
    
    # Add value labels
    for bar, ret in zip(bars, returns):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{ret:.1f}%', ha='center', va='bottom')
    
    # Risk metrics
    ax3 = axes[1, 0]
    metrics = ['sharpe_ratio', 'sortino_ratio']
    x = np.arange(len(strategies))
    width = 0.35
    
    for i, metric in enumerate(metrics):
        values = [all_results[s]['metrics'][metric] for s in strategies]
        ax3.bar(x + i*width, values, width, label=metric.replace('_', ' ').title())
    
    ax3.set_title('Risk-Adjusted Performance')
    ax3.set_xlabel('Strategies')
    ax3.set_xticks(x + width/2)
    ax3.set_xticklabels(strategies)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Drawdown comparison
    ax4 = axes[1, 1]
    drawdowns = [all_results[s]['metrics']['max_drawdown'] * 100 for s in strategies]
    bars = ax4.bar(strategies, drawdowns, color=colors, alpha=0.7)
    ax4.set_title('Maximum Drawdown (%)')
    ax4.set_ylabel('Drawdown (%)')
    ax4.grid(True, alpha=0.3)
    
    # Add value labels
    for bar, dd in zip(bars, drawdowns):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{dd:.1f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    
    # Save plot
    filename = f"/Users/malharshinde/Desktop/M.Tech/IPM/{regime_name.replace(' ', '_')}_{symbol.replace('^', '').replace('.', '_')}_analysis.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    
    return filename

def create_comprehensive_report(all_regime_results):
    """Create comprehensive comparison across all regimes"""
    
    # Prepare data for comparison
    comparison_data = []
    
    for symbol in all_regime_results:
        for regime in all_regime_results[symbol]:
            if all_regime_results[symbol][regime] is not None:
                results, _ = all_regime_results[symbol][regime]
                for strategy, metrics in results.items():
                    comparison_data.append({
                        'Symbol': SYMBOLS.get(symbol, symbol),
                        'Regime': regime,
                        'Strategy': strategy,
                        'Total_Return': metrics['total_return'] * 100,
                        'Sharpe_Ratio': metrics['sharpe_ratio'],
                        'Sortino_Ratio': metrics['sortino_ratio'],
                        'Max_Drawdown': metrics['max_drawdown'] * 100,
                        'Volatility': metrics['volatility'] * 100,
                        'Final_Value': metrics['final_portfolio_value']
                    })
    
    df = pd.DataFrame(comparison_data)
    
    # Create summary statistics
    print("\n" + "="*100)
    print("COMPREHENSIVE MARKET REGIME ANALYSIS")
    print("="*100)
    
    # Performance by strategy across all regimes
    strategy_summary = df.groupby('Strategy').agg({
        'Total_Return': ['mean', 'std', 'min', 'max'],
        'Sharpe_Ratio': ['mean', 'std', 'min', 'max'],
        'Max_Drawdown': ['mean', 'std', 'min', 'max']
    }).round(3)
    
    print("\nSTRATEGY PERFORMANCE ACROSS ALL REGIMES:")
    print(strategy_summary)
    
    # Performance by regime
    regime_summary = df.groupby('Regime').agg({
        'Total_Return': 'mean',
        'Sharpe_Ratio': 'mean',
        'Max_Drawdown': 'mean'
    }).round(3)
    
    print("\nAVERAGE PERFORMANCE BY MARKET REGIME:")
    print(regime_summary)
    
    # Risk-averse vs others comparison
    risk_averse_wins = 0
    total_comparisons = 0
    
    for symbol in all_regime_results:
        for regime in all_regime_results[symbol]:
            if all_regime_results[symbol][regime] is not None:
                results, _ = all_regime_results[symbol][regime]
                if 'Risk-Averse RL' in results:
                    ra_sharpe = results['Risk-Averse RL']['sharpe_ratio']
                    for strategy, metrics in results.items():
                        if strategy != 'Risk-Averse RL':
                            if ra_sharpe > metrics['sharpe_ratio']:
                                risk_averse_wins += 1
                            total_comparisons += 1
    
    win_rate = (risk_averse_wins / total_comparisons * 100) if total_comparisons > 0 else 0
    
    print(f"\nRISK-AVERSE AGENT WIN RATE:")
    print(f"Outperformed other strategies in {risk_averse_wins}/{total_comparisons} comparisons ({win_rate:.1f}%)")
    
    # Save detailed results
    df.to_csv('/Users/malharshinde/Desktop/M.Tech/IPM/comprehensive_regime_analysis.csv', index=False)
    
    return df

def run_comprehensive_testing():
    """Run comprehensive testing across all market regimes and symbols"""
    
    print("🚀 COMPREHENSIVE MARKET REGIME TESTING")
    print("Testing Risk-Averse RL across different market conditions...")
    
    all_results = {}
    
    for symbol in SYMBOLS.keys():
        print(f"\n📊 Testing {SYMBOLS[symbol]} ({symbol})")
        all_results[symbol] = {}
        
        for regime_name, regime_config in MARKET_REGIMES.items():
            print(f"\n🔄 Testing {regime_name}...")
            
            # Test this regime
            results, portfolio_histories = test_market_regime(
                symbol=symbol, 
                regime_name=regime_name, 
                regime_config=regime_config,
                retrain=True  # Retrain for each regime
            )
            
            if results is not None:
                # Store results with portfolio histories
                all_results[symbol][regime_name] = (results, portfolio_histories)
                
                # Create individual regime plot
                regime_results_with_history = {}
                for strategy, metrics in results.items():
                    regime_results_with_history[strategy] = {
                        'metrics': metrics,
                        'portfolio_history': portfolio_histories[strategy]
                    }
                
                plot_regime_comparison(regime_results_with_history, regime_name, symbol)
                
                # Print summary for this regime
                print(f"\n📈 {regime_name} Results:")
                for strategy, metrics in results.items():
                    print(f"  {strategy}:")
                    print(f"    Return: {metrics['total_return']*100:.2f}%")
                    print(f"    Sharpe: {metrics['sharpe_ratio']:.3f}")
                    print(f"    Max DD: {metrics['max_drawdown']*100:.2f}%")
            else:
                all_results[symbol][regime_name] = None
    
    # Create comprehensive report
    comprehensive_df = create_comprehensive_report(all_results)
    
    print(f"\n✅ Comprehensive testing completed!")
    print(f"📁 Results saved in: /Users/malharshinde/Desktop/M.Tech/IPM/")
    print(f"📊 Individual regime charts and comprehensive analysis available")
    
    return all_results, comprehensive_df

if __name__ == "__main__":
    # Run comprehensive testing
    all_results, summary_df = run_comprehensive_testing()
