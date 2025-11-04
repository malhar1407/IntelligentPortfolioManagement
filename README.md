# Risk-Averse Reinforcement Learning Trading System

A comprehensive reinforcement learning trading system that prioritizes risk-adjusted returns over pure profit maximization, implementing sophisticated risk management techniques for automated trading.

##  Project Overview

This project develops and compares risk-averse reinforcement learning agents for automated trading, focusing on:

- **Risk-adjusted returns** using Sharpe ratio optimization
- **Drawdown minimization** through penalty-based reward shaping
- **Volatility control** to maintain stable trading strategies
- **Realistic trading environment** with transaction costs and market constraints
- **Market regime analysis** across different economic conditions

##  Architecture & Components

### Core Modules

| Module | Description |
|--------|-------------|
| `trading_environment.py` | Custom OpenAI Gym environment with risk-adjusted rewards |
| `rl_agents.py` | Risk-averse and risk-neutral PPO agents + buy-hold baseline |
| `train_agents.py` | Training pipeline for both RL agents |
| `evaluate_strategies.py` | Comprehensive evaluation and comparison framework |
| `market_regime_testing.py` | Market regime analysis and robustness testing |
| `main.py` | Main execution script with CLI interface |

### Project Structure

```
IPM/
├── src/                          # Source code
│   ├── main.py                   # Main execution script
│   ├── trading_environment.py    # Custom Gym environment
│   ├── rl_agents.py             # RL agents implementation
│   ├── train_agents.py          # Training pipeline
│   ├── evaluate_strategies.py   # Evaluation framework
│   └── market_regime_testing.py # Market regime analysis
├── models/                       # Trained models
│   ├── risk_averse_model.zip    # Risk-averse agent
│   └── risk_neutral_model.zip   # Risk-neutral agent
├── results/                      # Output files
│   ├── *.png                    # Performance visualizations
│   └── *.csv                    # Results data
├── requirements.txt             # Dependencies
└── README.md                   # This file
```

##  Installation & Setup

```bash
# Clone or navigate to project directory
cd IPM

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- `stable-baselines3` - RL algorithms
- `gymnasium` - Environment framework
- `yfinance` - Market data
- `pandas`, `numpy` - Data processing
- `matplotlib`, `seaborn` - Visualization

##  Usage

### Quick Start

```bash
# Navigate to source directory
cd src

# Run complete pipeline (train + evaluate)
python main.py --symbol SPY

# Train only
python main.py --mode train --symbol AAPL

# Evaluate only (requires pre-trained models)
python main.py --mode evaluate --test-start 2023-01-01
```

### Advanced Usage

```bash
# Custom date ranges and symbols
python main.py \
    --symbol QQQ \
    --train-start 2019-01-01 \
    --train-end 2022-12-31 \
    --test-start 2023-01-01 \
    --test-end 2023-12-31

# Market regime analysis
python market_regime_testing.py
```

##  Technical Implementation

### Trading Environment

**Observation Space (86 features):**
- Price features: OHLC data for 20-day lookback window (80 features)
- Portfolio state: Balance, position value, total value (3 features)
- Risk metrics: Volatility, Sharpe ratio, max drawdown (3 features)

**Action Space:**
- Continuous range [-1, 1] representing position changes
- -1: Sell all positions
- 0: Hold current position
- +1: Buy maximum affordable shares

### Risk-Averse Reward Function

```python
reward = sharpe_component + drawdown_penalty + volatility_penalty

# Components:
sharpe_component = excess_return / volatility
drawdown_penalty = -10 × current_drawdown
volatility_penalty = -5 × volatility
```

### Key Features

- **Transaction costs**: 0.1% per trade for realistic modeling
- **Position limits**: Prevents excessive leverage
- **Risk normalization**: Standardized risk metrics
- **Market regime detection**: Bull/bear/crisis period analysis

##  Performance Metrics

| Metric | Description |
|--------|-------------|
| **Total Return** | Overall portfolio performance |
| **Sharpe Ratio** | Risk-adjusted return measure |
| **Sortino Ratio** | Downside risk-adjusted return |
| **Maximum Drawdown** | Largest peak-to-trough decline |
| **Volatility** | Annualized standard deviation |
| **Win Rate** | Percentage of profitable trades |

##  Expected Results

The risk-averse agent demonstrates:

-  **Lower volatility** compared to risk-neutral agent
-  **Better risk-adjusted returns** (higher Sharpe/Sortino ratios)
-  **Smaller maximum drawdowns** during market stress
-  **More stable performance** across different market regimes
-  **Consistent outperformance** in risk-adjusted metrics

##  Market Regime Analysis

The system tests robustness across:

- **Bull Markets** (2016-2017): Strong upward trends
- **Financial Crisis** (2008): Extreme market stress
- **COVID-19 Crisis** (2020): Rapid volatility and recovery
- **Post-COVID Recovery** (2021-2022): Mixed market conditions

##  Research Applications

This framework enables:

- **Multi-asset portfolio optimization**
- **Alternative risk measures** (VaR, CVaR, etc.)
- **Real-time trading** with live data feeds
- **Hyperparameter optimization** for risk preferences
- **Academic research** in risk-averse RL

##  Technical Notes

- **Algorithm**: PPO (Proximal Policy Optimization) for stable training
- **Data Source**: Yahoo Finance via yfinance API
- **Environment**: Custom OpenAI Gymnasium implementation
- **Training**: Vectorized environments for efficiency
- **Evaluation**: Comprehensive backtesting with multiple metrics

##  Future Enhancements

- Multi-timeframe analysis (hourly, minute-level data)
- Alternative RL algorithms (SAC, TD3, A2C)
- Portfolio diversification across multiple assets
- Integration with real broker APIs
- Advanced risk measures and constraints
- Real-time market regime detection
- Ensemble methods for improved robustness

##  Results Summary

Based on comprehensive testing, the risk-averse agent consistently outperforms both risk-neutral RL and buy-and-hold strategies in risk-adjusted metrics while maintaining competitive returns with significantly lower volatility and drawdowns.




