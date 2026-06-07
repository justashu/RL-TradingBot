
import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ==========================================
# 1. DATA PRE-CALCULATION (V3)
#    Price action + volatility + structure
#    (no SMA / RSI / MACD)
# ==========================================
def load_and_prepare_data(csv_path):
    print("Loading and calculating price-action features...")
    df = pd.read_csv(csv_path, sep=';')
    df['Date'] = pd.to_datetime(df['Date'], format='%Y.%m.%d %H:%M')
    df.set_index('Date', inplace=True)

    eps = 1e-9

    # Core volatility
    prev_close = df['Close'].shift(1)
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - prev_close).abs()
    low_close = (df['Low'] - prev_close).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean()
    df['ATR_SMA50'] = df['ATR'].rolling(50).mean()
    df['ATR_Normalized'] = df['ATR'] / df['Close']
    df['ATR_Expansion'] = df['ATR'] / (df['ATR_SMA50'] + eps) - 1.0

    # Candle anatomy
    df['Range_Pct'] = (df['High'] - df['Low']) / (df['Close'] + eps)
    df['Body_Pct'] = (df['Close'] - df['Open']).abs() / (df['Close'] + eps)
    df['Upper_Wick_Pct'] = (df['High'] - np.maximum(df['Open'], df['Close'])) / (df['Close'] + eps)
    df['Lower_Wick_Pct'] = (np.minimum(df['Open'], df['Close']) - df['Low']) / (df['Close'] + eps)
    df['Close_Location'] = (df['Close'] - df['Low']) / ((df['High'] - df['Low']) + eps)  # 0 to 1

    # Short-term momentum (minimal, not MA/oscillator based)
    df['Return_1'] = df['Close'].pct_change(1)
    df['Return_3'] = df['Close'].pct_change(3)
    df['Return_6'] = df['Close'].pct_change(6)

    # Volume context
    df['Volume_SMA20'] = df['Volume'].rolling(20).mean()
    df['Volume_Surge'] = df['Volume'] / (df['Volume_SMA20'] + eps) - 1.0

    # Price-structure / breakout context using only past data
    # Donchian channels based on previous bars (no look-ahead)
    df['Donchian_High_20'] = df['High'].rolling(20).max().shift(1)
    df['Donchian_Low_20'] = df['Low'].rolling(20).min().shift(1)
    channel_width = (df['Donchian_High_20'] - df['Donchian_Low_20']).abs()

    df['Donchian_Position'] = (df['Close'] - df['Donchian_Low_20']) / (channel_width + eps)
    df['Breakout_Long'] = (df['Close'] - df['Donchian_High_20']) / (df['Close'] + eps)
    df['Breakout_Short'] = (df['Donchian_Low_20'] - df['Close']) / (df['Close'] + eps)

    # Simple structure bias: where price sits in its recent range
    recent_mid = (df['Donchian_High_20'] + df['Donchian_Low_20']) / 2.0
    df['Structure_Bias'] = (df['Close'] - recent_mid) / (df['Close'] + eps)

    # Clean up
    df.dropna(inplace=True)

    if len(df) == 0:
        raise ValueError(
            "Dataset is empty after dropping NaNs. Ensure your CSV has enough history "
            "for ATR(14), ATR SMA(50), and Donchian(20) calculations."
        )

    return df


# ==========================================
# 2. TRADING ENVIRONMENT (V3)
# ==========================================
# ==========================================
# 2. TRADING ENVIRONMENT (V4 - Dense Rewards & Set-and-Forget)
# ==========================================
class TradingEnv(gym.Env):
    def __init__(self, df, initial_balance=10000):
        super().__init__()

        self.df = df
        self.initial_balance = initial_balance

        # Risk management
        self.max_risk_pct = 0.01
        self.sl_atr_multiplier = 1.5
        self.tp_atr_multiplier = 3.0
        # Removed trailing and breakeven multipliers as we are now "Set and Forget"
        self.spread_cost = 0.30

        # Action space: 0 = flat, 1 = long, 2 = short
        self.action_space = spaces.Discrete(3)

        # Observation vector: 15 market features + 4 state features = 19
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0
        self.portfolio_value = self.initial_balance
        self.prev_equity = self.initial_balance  # Tracked for dense rewards

        self.position = 0
        self.entry_price = 0.0
        self.position_size = 0.0
        self.sl_price = 0.0
        self.tp_price = 0.0
        self.entry_step = 0
        self.risk_amount_at_entry = 0.0

        self.cooldown_remaining = 0

        self.trades = []
        self.value_history = []

        return self._get_observation(), {}

    def _get_observation(self):
        row = self.df.iloc[self.current_step]
        time_normalized = min((self.current_step - self.entry_step) / 100, 1.0) if self.position != 0 else 0.0

        current_price = row['Close']
        sl_distance = 0.0
        if self.position != 0:
            if self.position == 1:
                sl_distance = (current_price - self.sl_price) / current_price
            else:
                sl_distance = (self.sl_price - current_price) / current_price

        obs = np.array([
            row['Return_1'],
            row['Return_3'],
            row['Return_6'],
            row['Range_Pct'],
            row['Body_Pct'],
            row['Upper_Wick_Pct'],
            row['Lower_Wick_Pct'],
            row['Close_Location'],
            row['ATR_Normalized'],
            row['ATR_Expansion'],
            row['Volume_Surge'],
            row['Donchian_Position'],
            row['Breakout_Long'],
            row['Breakout_Short'],
            row['Structure_Bias'],
            float(self.position),
            time_normalized,
            sl_distance,
            self.cooldown_remaining / 6.0
        ], dtype=np.float32)

        return obs

    def _close_position(self, exit_price, reason):
        if self.position == 1:
            pnl = (exit_price - self.entry_price) * self.position_size
        else:
            pnl = (self.entry_price - exit_price) * self.position_size

        self.portfolio_value += pnl

        if self.risk_amount_at_entry > 0:
            r_multiple = pnl / self.risk_amount_at_entry
        else:
            r_multiple = 0.0

        self.trades.append({
            'entry_step': self.entry_step,
            'exit_step': self.current_step,
            'entry': self.entry_price,
            'exit': exit_price,
            'pnl': pnl,
            'reason': reason,
            'r_multiple': r_multiple,
            'type': 'Long' if self.position == 1 else 'Short',
            'sl_price': self.sl_price,
            'tp_price': self.tp_price
        })

        self.position = 0
        self.entry_price = 0.0
        self.position_size = 0.0
        self.sl_price = 0.0
        self.tp_price = 0.0
        self.risk_amount_at_entry = 0.0

        return r_multiple

    def step(self, action):
        row = self.df.iloc[self.current_step]
        current_close = row['Close']
        current_high = row['High']
        current_low = row['Low']
        atr = row['ATR']

        done = False

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        # 1) HARD EXIT LOGIC
        if self.position == 1:
            if current_low <= self.sl_price:
                self._close_position(self.sl_price, "SL")
                self.cooldown_remaining = 6
            elif current_high >= self.tp_price:
                self._close_position(self.tp_price, "TP")

        elif self.position == -1:
            if current_high >= self.sl_price:
                self._close_position(self.sl_price, "SL")
                self.cooldown_remaining = 6
            elif current_low <= self.tp_price:
                self._close_position(self.tp_price, "TP")

        # 2) ENTRY LOGIC
        if isinstance(action, np.ndarray):
            action = int(action.item())

        target_position = {0: 0, 1: 1, 2: -1}[action]

        if self.position == 0 and self.cooldown_remaining == 0:
            if target_position == 1:
                if row['Breakout_Long'] <= 0 and row['Structure_Bias'] <= 0:
                    target_position = 0
            elif target_position == -1:
                if row['Breakout_Short'] <= 0 and row['Structure_Bias'] >= 0:
                    target_position = 0

            if target_position != 0:
                self.entry_price = current_close
                self.position = target_position
                self.entry_step = self.current_step

                risk_amount = self.portfolio_value * self.max_risk_pct
                sl_distance_abs = max(atr * self.sl_atr_multiplier, current_close * 0.0005)
                true_risk_per_unit = sl_distance_abs + self.spread_cost
                self.position_size = risk_amount / true_risk_per_unit
                self.risk_amount_at_entry = risk_amount

                # Entry cost applied immediately to portfolio value
                cost = self.position_size * self.spread_cost
                self.portfolio_value -= cost

                if self.position == 1:
                    self.sl_price = self.entry_price - sl_distance_abs
                    self.tp_price = self.entry_price + (atr * self.tp_atr_multiplier)
                else:
                    self.sl_price = self.entry_price + sl_distance_abs
                    self.tp_price = self.entry_price - (atr * self.tp_atr_multiplier)

        # 3) DENSE REWARD CALCULATION (Real-time Equity Curve Delta)
        # Calculate what the account is actually worth right now (Realized + Unrealized)
        current_equity = self.portfolio_value
        if self.position == 1:
            current_equity += (current_close - self.entry_price) * self.position_size
        elif self.position == -1:
            current_equity += (self.entry_price - current_close) * self.position_size

        # The reward is the step-by-step change in equity, normalized into an "R-multiple" format
        current_risk_basis = self.portfolio_value * self.max_risk_pct
        reward = (current_equity - self.prev_equity) / current_risk_basis
        
        # Update trackers for the next step
        self.prev_equity = current_equity
        self.value_history.append(current_equity)
        self.current_step += 1

        if self.portfolio_value <= self.initial_balance * 0.1 or self.current_step >= len(self.df) - 1:
            done = True

        info = {
            'portfolio_value': self.portfolio_value,
            'current_equity': current_equity,
            'position': self.position
        }
        
        return self._get_observation(), reward, done, False, info

# ==========================================
# 3. EXECUTION
# ==========================================
if __name__ == "__main__":
    df = load_and_prepare_data('XAU_5m_data.csv')

    split_idx = int(len(df) * 0.8)
    df_train, df_test = df.iloc[:split_idx], df.iloc[split_idx:]

    env = TradingEnv(df_train)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[256, 256])
    )

    print("\nStarting training...")
    model.learn(total_timesteps=500000)

    # SAVE THE MODEL HERE
    model.save("ppo_trading_model")
    print("Model saved as ppo_trading_model.zip")

    print("\nRunning Backtest on Out-of-Sample Test Data...")
    env_test = TradingEnv(df_test)
    obs, _ = env_test.reset()
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env_test.step(action)

    trades = env_test.trades
    print(f"\n{'='*40}")
    print("V3 BACKTEST RESULTS")
    print(f"{'='*40}")
    print(f"Final Balance: ${env_test.portfolio_value:,.2f}")
    print(f"Total Trades: {len(trades)}")

    if len(trades) > 0:
        winning_trades = [t for t in trades if t['pnl'] > 0]
        print(f"Win Rate: {(len(winning_trades) / len(trades) * 100):.1f}%")

        sl_hits = len([t for t in trades if t['reason'] == 'SL'])
        tp_hits = len([t for t in trades if t['reason'] == 'TP'])
        print(f"Hit Stop-Loss: {sl_hits} times | Hit Take-Profit: {tp_hits} times")
    print(f"{'='*40}")
