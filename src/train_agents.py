import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from trading_environment import RiskAverseTradingEnv
from rl_agents import RiskAverseAgent, RiskNeutralAgent, RiskNeutralTradingEnv
import warnings
warnings.filterwarnings('ignore')

def train_agents(symbol="SPY", train_start="2020-01-01", train_end="2022-12-31"):
    """Train both risk-averse and risk-neutral agents"""
    
    print(f"Training agents on {symbol} from {train_start} to {train_end}")
    
    # Create environments
    risk_averse_env = RiskAverseTradingEnv(
        symbol=symbol,
        start_date=train_start,
        end_date=train_end,
        initial_balance=100000,
        transaction_cost=0.001
    )
    
    risk_neutral_env = RiskNeutralTradingEnv(
        RiskAverseTradingEnv(
            symbol=symbol,
            start_date=train_start,
            end_date=train_end,
            initial_balance=100000,
            transaction_cost=0.001
        )
    )
    
    # Initialize agents
    print("Initializing agents...")
    risk_averse_agent = RiskAverseAgent(risk_averse_env)
    risk_neutral_agent = RiskNeutralAgent(risk_neutral_env)
    
    # Train risk-averse agent
    print("Training risk-averse agent...")
    risk_averse_agent.train(total_timesteps=50000)
    risk_averse_agent.save("/Users/malharshinde/Desktop/M.Tech/IPM/risk_averse_model")
    
    # Train risk-neutral agent
    print("Training risk-neutral agent...")
    risk_neutral_agent.train(total_timesteps=50000)
    risk_neutral_agent.save("/Users/malharshinde/Desktop/M.Tech/IPM/risk_neutral_model")
    
    print("Training completed!")
    return risk_averse_agent, risk_neutral_agent

def evaluate_agent(agent, env, num_episodes=5):
    """Evaluate agent performance"""
    episode_metrics = []
    
    for episode in range(num_episodes):
        obs = env.reset()
        done = False
        
        while not done:
            action = agent.predict(obs)
            obs, reward, done, info = env.step(action)
        
        metrics = env.get_portfolio_metrics()
        episode_metrics.append(metrics)
    
    # Average metrics across episodes
    avg_metrics = {}
    for key in episode_metrics[0].keys():
        avg_metrics[key] = np.mean([ep[key] for ep in episode_metrics])
    
    return avg_metrics

if __name__ == "__main__":
    # Train agents
    risk_averse_agent, risk_neutral_agent = train_agents()
    
    print("Agents trained successfully!")
    print("Models saved to:")
    print("- Risk-averse: /Users/malharshinde/Desktop/M.Tech/IPM/risk_averse_model")
    print("- Risk-neutral: /Users/malharshinde/Desktop/M.Tech/IPM/risk_neutral_model")
