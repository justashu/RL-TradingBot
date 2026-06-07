import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ==========================================
# 1. DATA PRE-CALCULATION
# ==========================================
def load_and_prepare_data(csv_path):
    df = pd.read_csv(csv_path, sep=';')
    df['Date'] = pd.to_datetime(df['Date'], format='%Y.%m.%d %H:%M')
    df.set_index('Date', inplace=True)
    
    # Technical Indicators
    df['SMA20'] = df['Close'].rolling(window=20).mean()
    df['SMA50'] = df['Close'].rolling(window=50).mean()
    
    # RSI 14
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI14'] = 100 - (100 / (1 + rs))
    
    # MACD for momentum
    ema12 = df['Close'].ewm(span=12).mean()
    ema26 = df['Close'].ewm(span=26).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
    
    # ATR for volatility (important for position sizing)
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    df['ATR'] = true_range.rolling(14).mean()
    
    # Higher timeframe context (15 min)
    df_15m = df['Close'].resample('15min').last().to_frame(name='15m_Close')
    df_15m['15m_Close'] = df_15m['15m_Close'].shift(1)
    df = df.join(df_15m).ffill()
    
    # Normalized features
    df['Price_Normalized'] = df['Close'] / df['Close'].rolling(50).mean() - 1
    df['SMA20_Relative'] = df['SMA20'] / df['Close'] - 1
    df['SMA50_Relative'] = df['SMA50'] / df['Close'] - 1
    df['RSI_Normalized'] = df['RSI14'] / 100 - 0.5
    df['15m_Trend'] = df['15m_Close'] / df['Close'] - 1
    df['MACD_Normalized'] = df['MACD'] / df['Close']
    df['ATR_Normalized'] = df['ATR'] / df['Close']
    
    # Recent momentum
    df['Returns_5'] = df['Close'].pct_change(5)
    df['Returns_20'] = df['Close'].pct_change(20)
    
    df.dropna(inplace=True)
    return df

# ==========================================
# 2. IMPROVED GYMNASIUM ENVIRONMENT
# ==========================================
class TradingEnv(gym.Env):
    def __init__(self, df, initial_balance=10000, render_mode=None):
        super(TradingEnv, self).__init__()
        
        self.df = df
        self.initial_balance = initial_balance
        self.render_mode = render_mode
        
        # Action space: Discrete actions for clearer signals
        # 0: Hold, 1: Buy (go long), 2: Sell (go flat/short)
        self.action_space = spaces.Discrete(3)
        
        # Expanded observation space
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32
        )
        
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = self.initial_balance
        self.position = 0  # 0: flat, 1: long, -1: short
        self.portfolio_value = self.initial_balance
        self.entry_price = 0
        self.entry_step = 0
        self.trades = []
        self.position_history = []
        self.value_history = []
        
        if self.render_mode == 'human':
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(10, 5))
        
        return self._get_observation(), {}

    def _get_observation(self):
        row = self.df.iloc[self.current_step]
        
        # Calculate time in position
        time_in_position = self.current_step - self.entry_step if self.position != 0 else 0
        time_normalized = min(time_in_position / 100, 1.0)  # Normalize to [0, 1]
        
        # Calculate unrealized P&L if in position
        current_price = row['Close']
        if self.position != 0 and self.entry_price > 0:
            unrealized_pnl = (current_price - self.entry_price) / self.entry_price * self.position
        else:
            unrealized_pnl = 0
        
        obs = np.array([
            row['Price_Normalized'],
            row['SMA20_Relative'],
            row['SMA50_Relative'],
            row['RSI_Normalized'],
            row['15m_Trend'],
            row['MACD_Normalized'],
            row['ATR_Normalized'],
            row['Returns_5'],
            row['Returns_20'],
            float(self.position),  # Current position state
            time_normalized,  # How long we've been in this position
            unrealized_pnl  # Current unrealized P&L
        ], dtype=np.float32)
        
        return obs

    def step(self, action):
        current_price = self.df.iloc[self.current_step]['Close']
        atr = self.df.iloc[self.current_step]['ATR']
        
        # Map discrete actions to positions
        # Convert numpy array/scalar to int
        if isinstance(action, np.ndarray):
            action = int(action.item())  # Use .item() for numpy scalars
        else:
            action = int(action)
        
        action_map = {0: 0, 1: 1, 2: -1}  # Hold, Long, Short
        target_position = action_map[action]
        
        reward = 0
        position_changed = False
        
        # Execute trade if position changes
        if target_position != self.position:
            position_changed = True
            
            # Close existing position if any
            if self.position != 0:
                # Calculate realized P&L
                exit_pnl = (current_price - self.entry_price) / self.entry_price * self.position
                trade_return = exit_pnl * self.portfolio_value
                
                # Transaction cost: 0.1% of position size
                transaction_cost = abs(self.portfolio_value * 0.001)
                
                # Net profit/loss from closing
                net_pnl = trade_return - transaction_cost
                self.portfolio_value += net_pnl
                
                # Record trade
                self.trades.append({
                    'entry_price': self.entry_price,
                    'exit_price': current_price,
                    'position': self.position,
                    'pnl': net_pnl,
                    'return_pct': exit_pnl * 100,
                    'duration': self.current_step - self.entry_step
                })
                
                # Reward for profitable trades, penalty for losses
                # Scale by risk (ATR) to encourage better risk-adjusted returns
                risk_adjusted_return = exit_pnl / (atr / current_price + 0.01)
                reward += risk_adjusted_return * 10  # Amplify signal
                
            # Open new position if not going flat
            if target_position != 0:
                self.entry_price = current_price
                self.entry_step = self.current_step
                transaction_cost = abs(self.portfolio_value * 0.001)
                self.portfolio_value -= transaction_cost
            
            self.position = target_position
        
        # Move to next step
        self.current_step += 1
        done = self.current_step >= len(self.df) - 1
        
        if not done:
            next_price = self.df.iloc[self.current_step]['Close']
            price_change_pct = (next_price - current_price) / current_price
            
            # Update portfolio value based on position
            if self.position != 0:
                position_return = self.position * price_change_pct
                self.portfolio_value *= (1 + position_return)
                
                # Small continuous reward for being in the right direction
                reward += position_return * 2
            else:
                # Small penalty for being flat (encourages participation)
                reward -= 0.001
        
        # Penalty for holding losing positions too long
        if self.position != 0 and self.entry_price > 0:
            unrealized_pnl = (current_price - self.entry_price) / self.entry_price * self.position
            time_in_position = self.current_step - self.entry_step
            
            # Penalize holding losing positions
            if unrealized_pnl < -0.01 and time_in_position > 20:  # Losing > 1% for > 20 steps
                reward -= 0.01 * (time_in_position / 20)
        
        # Track history
        self.position_history.append(self.position)
        self.value_history.append(self.portfolio_value)
        
        if self.render_mode == 'human':
            pass  # Will render in separate call
        
        info = {
            'portfolio_value': self.portfolio_value,
            'position': self.position,
            'trades': len(self.trades)
        }
        
        return self._get_observation(), reward, done, False, info

    def render(self):
        if self.render_mode == 'human' and self.current_step % 100 == 0:
            self.ax.clear()
            self.ax.plot(self.value_history, color='green', label='Portfolio Value')
            self.ax.axhline(y=self.initial_balance, color='gray', linestyle='--', alpha=0.5)
            self.ax.set_title(f"Step: {self.current_step} | Value: ${self.portfolio_value:.2f} | Trades: {len(self.trades)}")
            self.ax.set_ylabel("USD")
            self.ax.legend()
            plt.pause(0.001)

    def close(self):
        if self.render_mode == 'human':
            plt.ioff()
            plt.show()

# ==========================================
# 3. TRAINING WITH BETTER HYPERPARAMETERS
# ==========================================
if __name__ == "__main__":
    print("Loading and preparing data...")
    df = load_and_prepare_data('XAU_5m_data.csv')
    
    # Split into train/test (80/20)
    split_idx = int(len(df) * 0.8)
    df_train = df.iloc[:split_idx]
    df_test = df.iloc[split_idx:]
    
    print(f"Training samples: {len(df_train)}, Test samples: {len(df_test)}")
    
    # Initialize Environment
    env = TradingEnv(df_train, render_mode=None)
    
    # PPO with adjusted hyperparameters
    print("Initializing PPO Model...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,  # Encourage exploration
        policy_kwargs=dict(net_arch=[128, 128])  # Larger network
    )
    
    print("Starting training...")
    model.learn(total_timesteps=100000)
    
    print("Saving model...")
    model.save("ppo_trading_bot")
    
    print("\n" + "="*50)
    print("Training complete! Testing on held-out data...")
    print("="*50)
    
    # Test on unseen data
    env_test = TradingEnv(df_test, render_mode=None)
    obs, _ = env_test.reset()
    done = False
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env_test.step(action)
    
    # Calculate metrics
    trades = env_test.trades
    total_trades = len(trades)
    
    if total_trades > 0:
        winning_trades = sum(1 for t in trades if t['pnl'] > 0)
        losing_trades = sum(1 for t in trades if t['pnl'] <= 0)
        win_rate = (winning_trades / total_trades) * 100
        
        avg_win = np.mean([t['pnl'] for t in trades if t['pnl'] > 0]) if winning_trades > 0 else 0
        avg_loss = np.mean([t['pnl'] for t in trades if t['pnl'] < 0]) if losing_trades > 0 else 0
        
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
    else:
        win_rate = 0
        avg_win = 0
        avg_loss = 0
        profit_factor = 0
    
    returns = [(env_test.value_history[i] - env_test.value_history[i-1]) / env_test.value_history[i-1] 
               for i in range(1, len(env_test.value_history))]
    sharpe = (np.mean(returns) / (np.std(returns) + 1e-6)) * np.sqrt(252 * 288) if len(returns) > 0 else 0
    
    print(f"\nTest Results:")
    print(f"Initial Balance: ${env_test.initial_balance:,.2f}")
    print(f"Final Balance: ${env_test.portfolio_value:,.2f}")
    print(f"Return: {((env_test.portfolio_value / env_test.initial_balance - 1) * 100):.2f}%")
    print(f"Total Trades: {total_trades}")
    print(f"Win Rate: {win_rate:.1f}%")
    print(f"Sharpe Ratio: {sharpe:.2f}")
    print(f"Profit Factor: {profit_factor:.2f}")
    
    env.close()
    env_test.close()
