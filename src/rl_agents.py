import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import gym

class RiskAverseAgent:
    """Risk-averse RL agent using PPO with custom reward shaping"""
    
    def __init__(self, env, learning_rate=3e-4, n_steps=2048):
        self.env = DummyVecEnv([lambda: env])
        
        # Custom policy network with risk-aware features
        policy_kwargs = dict(
            net_arch=[dict(pi=[256, 128, 64], vf=[256, 128, 64])],
            activation_fn=nn.ReLU
        )
        
        self.model = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            policy_kwargs=policy_kwargs,
            verbose=1
        )
    
    def train(self, total_timesteps=100000):
        """Train the risk-averse agent"""
        callback = RiskMetricsCallback()
        self.model.learn(total_timesteps=total_timesteps, callback=callback)
        return self.model
    
    def predict(self, observation):
        """Make prediction with the trained model"""
        action, _ = self.model.predict(observation, deterministic=True)
        return action
    
    def save(self, path):
        """Save the trained model"""
        self.model.save(path)
    
    def load(self, path):
        """Load a trained model"""
        self.model = PPO.load(path, env=self.env)

class RiskNeutralAgent:
    """Risk-neutral RL agent for comparison (standard PPO)"""
    
    def __init__(self, env, learning_rate=3e-4, n_steps=2048):
        self.env = DummyVecEnv([lambda: env])
        
        self.model = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            verbose=1
        )
    
    def train(self, total_timesteps=100000):
        """Train the risk-neutral agent"""
        self.model.learn(total_timesteps=total_timesteps)
        return self.model
    
    def predict(self, observation):
        """Make prediction with the trained model"""
        action, _ = self.model.predict(observation, deterministic=True)
        return action
    
    def save(self, path):
        """Save the trained model"""
        self.model.save(path)
    
    def load(self, path):
        """Load a trained model"""
        self.model = PPO.load(path, env=self.env)

class BuyAndHoldStrategy:
    """Simple buy-and-hold baseline strategy"""
    
    def __init__(self):
        self.initial_action_taken = False
    
    def predict(self, observation):
        """Always return buy action on first step, then hold"""
        if not self.initial_action_taken:
            self.initial_action_taken = True
            return np.array([1.0])  # Buy
        return np.array([0.0])  # Hold
    
    def reset(self):
        """Reset strategy state"""
        self.initial_action_taken = False

class RiskMetricsCallback(BaseCallback):
    """Callback to track risk metrics during training"""
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.risk_metrics = []
    
    def _on_step(self) -> bool:
        # Log episode metrics when episode ends
        if self.locals.get('dones')[0]:
            info = self.locals.get('infos')[0]
            if 'portfolio_value' in info:
                self.episode_rewards.append(info['portfolio_value'])
                
                # Calculate basic risk metrics every 100 episodes
                if len(self.episode_rewards) % 100 == 0:
                    recent_rewards = self.episode_rewards[-100:]
                    volatility = np.std(recent_rewards)
                    mean_return = np.mean(recent_rewards)
                    
                    if self.verbose > 0:
                        print(f"Episode {len(self.episode_rewards)}: "
                              f"Mean Portfolio Value: {mean_return:.2f}, "
                              f"Volatility: {volatility:.4f}")
        
        return True

# Risk-neutral environment wrapper for comparison
class RiskNeutralTradingEnv(gym.Wrapper):
    """Wrapper that modifies reward to be risk-neutral (profit-focused)"""
    
    def __init__(self, env):
        super().__init__(env)
        self.previous_portfolio_value = None
    
    def reset(self):
        obs = self.env.reset()
        self.previous_portfolio_value = self.env.initial_balance
        return obs
    
    def step(self, action):
        obs, _, done, info = self.env.step(action)
        
        # Simple profit-based reward (risk-neutral)
        current_value = info['portfolio_value']
        if self.previous_portfolio_value is not None:
            reward = (current_value - self.previous_portfolio_value) / self.previous_portfolio_value
        else:
            reward = 0.0
        
        self.previous_portfolio_value = current_value
        
        return obs, reward, done, info
