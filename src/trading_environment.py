import gym
from gym import spaces
import numpy as np
import pandas as pd
import yfinance as yf
from typing import Tuple, Dict, Any

class RiskAverseTradingEnv(gym.Env):
    def __init__(self, 
                 symbol: str = "SPY",
                 start_date: str = "2020-01-01",
                 end_date: str = "2023-12-31",
                 initial_balance: float = 100000,
                 transaction_cost: float = 0.001,
                 risk_free_rate: float = 0.02,
                 lookback_window: int = 20):
        
        super().__init__()
        
        self.symbol = symbol
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.risk_free_rate = risk_free_rate / 252
        self.lookback_window = lookback_window
        
        self.data = self._load_data(symbol, start_date, end_date)
        self.max_steps = len(self.data) - lookback_window
        
        # Action: position change [-1, 1]
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        
        # Observation: price features + portfolio state + risk metrics
        obs_dim = lookback_window * 4 + 6
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, 
                                          shape=(obs_dim,), dtype=np.float32)
        
        self.reset()
    
    def _load_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        ticker = yf.Ticker(symbol)
        data = ticker.history(start=start_date, end=end_date)
        data['Returns'] = data['Close'].pct_change()
        data['Volatility'] = data['Returns'].rolling(20).std()
        return data.dropna()
    
    def reset(self) -> np.ndarray:
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares = 0
        self.portfolio_value = self.initial_balance
        
        self.portfolio_history = [self.initial_balance]
        self.returns_history = []
        self.max_portfolio_value = self.initial_balance
        
        return self._get_observation()
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        self.current_step += 1
        
        current_price = self.data.iloc[self.current_step + self.lookback_window]['Close']
        
        self._execute_trade(action[0], current_price)
        
        self.portfolio_value = self.balance + self.shares * current_price
        self.portfolio_history.append(self.portfolio_value)
        
        portfolio_return = (self.portfolio_value - self.portfolio_history[-2]) / self.portfolio_history[-2]
        self.returns_history.append(portfolio_return)
        
        reward = self._calculate_risk_adjusted_reward()
        
        done = self.current_step >= self.max_steps - 1
        self.max_portfolio_value = max(self.max_portfolio_value, self.portfolio_value)
        
        info = {
            'portfolio_value': self.portfolio_value,
            'balance': self.balance,
            'shares': self.shares,
            'current_price': current_price
        }
        
        return self._get_observation(), reward, done, info
    
    def _execute_trade(self, position_change: float, current_price: float):
        target_position_value = self.portfolio_value * position_change
        target_shares = target_position_value / current_price
        shares_to_trade = target_shares - self.shares
        
        if abs(shares_to_trade) > 0.01:
            trade_value = abs(shares_to_trade * current_price)
            transaction_fee = trade_value * self.transaction_cost
            
            if shares_to_trade > 0:  # Buying
                max_affordable_shares = (self.balance - transaction_fee) / current_price
                shares_to_buy = min(shares_to_trade, max_affordable_shares)
                
                if shares_to_buy > 0:
                    cost = shares_to_buy * current_price + transaction_fee
                    self.balance -= cost
                    self.shares += shares_to_buy
            
            else:  # Selling
                shares_to_sell = min(abs(shares_to_trade), self.shares)
                if shares_to_sell > 0:
                    proceeds = shares_to_sell * current_price - transaction_fee
                    self.balance += proceeds
                    self.shares -= shares_to_sell
    
    def _calculate_risk_adjusted_reward(self) -> float:
        if len(self.returns_history) < 2:
            return 0.0
        
        recent_returns = np.array(self.returns_history[-min(20, len(self.returns_history)):])
        
        excess_return = np.mean(recent_returns) - self.risk_free_rate
        volatility = np.std(recent_returns) if len(recent_returns) > 1 else 0.01
        
        sharpe_component = excess_return / (volatility + 1e-8)
        
        current_drawdown = (self.max_portfolio_value - self.portfolio_value) / self.max_portfolio_value
        drawdown_penalty = -10 * current_drawdown
        
        volatility_penalty = -5 * volatility
        
        return sharpe_component + drawdown_penalty + volatility_penalty
    
    def _get_observation(self) -> np.ndarray:
        start_idx = self.current_step
        end_idx = self.current_step + self.lookback_window
        
        price_data = self.data.iloc[start_idx:end_idx][['Open', 'High', 'Low', 'Close']].values
        price_features = price_data.flatten()
        price_features = (price_features - np.mean(price_features)) / (np.std(price_features) + 1e-8)
        
        current_price = self.data.iloc[end_idx]['Close']
        portfolio_state = np.array([
            self.balance / self.initial_balance,
            self.shares * current_price / self.initial_balance,
            self.portfolio_value / self.initial_balance,
        ])
        
        if len(self.returns_history) > 1:
            recent_returns = np.array(self.returns_history[-min(10, len(self.returns_history)):])
            volatility = np.std(recent_returns)
            sharpe = np.mean(recent_returns) / (volatility + 1e-8)
            max_drawdown = (self.max_portfolio_value - self.portfolio_value) / self.max_portfolio_value
        else:
            volatility = sharpe = max_drawdown = 0.0
        
        risk_metrics = np.array([volatility, sharpe, max_drawdown])
        
        observation = np.concatenate([price_features, portfolio_state, risk_metrics])
        return observation.astype(np.float32)
    
    def get_portfolio_metrics(self) -> Dict[str, float]:
        if len(self.portfolio_history) < 2:
            return {}
        
        returns = np.array(self.returns_history)
        
        total_return = (self.portfolio_value - self.initial_balance) / self.initial_balance
        volatility = np.std(returns) * np.sqrt(252)
        sharpe_ratio = (np.mean(returns) - self.risk_free_rate) / (np.std(returns) + 1e-8) * np.sqrt(252)
        
        portfolio_values = np.array(self.portfolio_history)
        running_max = np.maximum.accumulate(portfolio_values)
        drawdowns = (running_max - portfolio_values) / running_max
        max_drawdown = np.max(drawdowns)
        
        downside_returns = returns[returns < 0]
        downside_deviation = np.std(downside_returns) if len(downside_returns) > 0 else 0
        sortino_ratio = (np.mean(returns) - self.risk_free_rate) / (downside_deviation + 1e-8) * np.sqrt(252)
        
        return {
            'total_return': total_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'final_portfolio_value': self.portfolio_value
        }
