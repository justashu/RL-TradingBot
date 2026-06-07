import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import warnings
import argparse
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
import matplotlib.gridspec as gridspec
from datetime import datetime
import time

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ==========================================
# 1. TREND DETECTION MODULE
# ==========================================
def calculate_adx(df, period=14):
    """
    Calculate ADX (Average Directional Index) - THE gold standard for trend strength
    ADX > 25: Trending market (tradeable)
    ADX < 20: Sideways/choppy market (avoid)
    """
    high = df['High']
    low = df['Low']
    close = df['Close']
    
    # Calculate +DM and -DM
    high_diff = high.diff()
    low_diff = -low.diff()
    
    plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0)
    minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0)
    
    # Calculate True Range
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = abs(high - prev_close)
    tr3 = abs(low - prev_close)
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    # Smooth using Wilder's smoothing (exponential moving average)
    atr = tr.ewm(span=period, adjust=False).mean()
    
    # THE FIX: Add index=df.index so the Datetime index aligns with the ATR Series
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(span=period, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(span=period, adjust=False).mean() / atr
    
    # Calculate DX and ADX
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)
    adx = dx.ewm(span=period, adjust=False).mean()
    
    return adx, plus_di, minus_di


def detect_market_regime(df, adx_threshold=20, trend_strength_threshold=25):
    """
    Multi-factor trend detection system
    Returns regime classification for each candle
    
    Regimes:
    0 = Sideways/Choppy (NO TRADE)
    1 = Trending Up
    2 = Trending Down
    """
    eps = 1e-9
    
    # 1. ADX - Primary trend strength indicator
    adx, plus_di, minus_di = calculate_adx(df, period=14)
    df['ADX'] = adx
    df['Plus_DI'] = plus_di
    df['Minus_DI'] = minus_di
    
    # 2. Price position relative to EMAs (trend direction)
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA_100'] = df['Close'].ewm(span=100, adjust=False).mean()
    
    # 3. Trend slope (linear regression over recent period)
    def calculate_slope(series, window=20):
        slopes = []
        for i in range(len(series)):
            if i < window:
                slopes.append(0)
            else:
                y = series.iloc[i-window:i].values
                x = np.arange(window)
                slope = np.polyfit(x, y, 1)[0]
                slopes.append(slope / series.iloc[i])  # Normalize by price
        return pd.Series(slopes, index=series.index)
    
    df['Price_Slope'] = calculate_slope(df['Close'], window=20)
    
    # 4. Volatility expansion (trending markets have expanding volatility)
    df['BB_Width'] = (df['High'].rolling(20).std() / df['Close']) * 100
    df['BB_Width_SMA'] = df['BB_Width'].rolling(50).mean()
    df['Vol_Expansion'] = df['BB_Width'] / (df['BB_Width_SMA'] + eps)
    
    # REGIME CLASSIFICATION LOGIC
    regime = []
    for i in range(len(df)):
        current_adx = df['ADX'].iloc[i]
        price = df['Close'].iloc[i]
        ema20 = df['EMA_20'].iloc[i]
        ema50 = df['EMA_50'].iloc[i]
        ema100 = df['EMA_100'].iloc[i]
        plus_di_val = df['Plus_DI'].iloc[i]
        minus_di_val = df['Minus_DI'].iloc[i]
        slope = df['Price_Slope'].iloc[i]
        
        # First check: Is ADX strong enough?
        if pd.isna(current_adx) or current_adx < adx_threshold:
            regime.append(0)  # Sideways - ADX too weak
            continue
        
        # Second check: Determine trend direction
        # Uptrend confirmation
        uptrend_signals = 0
        if price > ema20 > ema50:
            uptrend_signals += 1
        if plus_di_val > minus_di_val:
            uptrend_signals += 1
        if slope > 0:
            uptrend_signals += 1
        if price > ema100:
            uptrend_signals += 1
            
        # Downtrend confirmation
        downtrend_signals = 0
        if price < ema20 < ema50:
            downtrend_signals += 1
        if minus_di_val > plus_di_val:
            downtrend_signals += 1
        if slope < 0:
            downtrend_signals += 1
        if price < ema100:
            downtrend_signals += 1
        
        # Strong trending market needs ADX > trend_strength_threshold
        if current_adx > trend_strength_threshold:
            if uptrend_signals >= 3:
                regime.append(1)  # Strong uptrend
            elif downtrend_signals >= 3:
                regime.append(2)  # Strong downtrend
            else:
                regime.append(0)  # Mixed signals = sideways
        else:
            # Moderate ADX (20-25) - need very clear signals
            if uptrend_signals >= 4:
                regime.append(1)
            elif downtrend_signals >= 4:
                regime.append(2)
            else:
                regime.append(0)
    
    df['Market_Regime'] = regime
    return df


# ==========================================
# 2. DATA PRE-CALCULATION (ENHANCED)
# ==========================================
def load_and_prepare_data(csv_path):
    print("Loading and calculating features...")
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
    df['Close_Location'] = (df['Close'] - df['Low']) / ((df['High'] - df['Low']) + eps)

    # Short-term momentum
    df['Return_1'] = df['Close'].pct_change(1)
    df['Return_3'] = df['Close'].pct_change(3)
    df['Return_6'] = df['Close'].pct_change(6)

    # Volume context
    df['Volume_SMA20'] = df['Volume'].rolling(20).mean()
    df['Volume_Surge'] = df['Volume'] / (df['Volume_SMA20'] + eps) - 1.0

    # Price structure
    df['Donchian_High_20'] = df['High'].rolling(20).max().shift(1)
    df['Donchian_Low_20'] = df['Low'].rolling(20).min().shift(1)
    channel_width = (df['Donchian_High_20'] - df['Donchian_Low_20']).abs()
    df['Donchian_Position'] = (df['Close'] - df['Donchian_Low_20']) / (channel_width + eps)
    df['Breakout_Long'] = (df['Close'] - df['Donchian_High_20']) / (df['Close'] + eps)
    df['Breakout_Short'] = (df['Donchian_Low_20'] - df['Close']) / (df['Close'] + eps)
    recent_mid = (df['Donchian_High_20'] + df['Donchian_Low_20']) / 2.0
    df['Structure_Bias'] = (df['Close'] - recent_mid) / (df['Close'] + eps)

    # TREND DETECTION - This is the new critical component
    print("Calculating market regime (trend detection)...")
    df = detect_market_regime(df, adx_threshold=20, trend_strength_threshold=25)

    # Clean up
    df.dropna(inplace=True)

    if len(df) == 0:
        raise ValueError("Dataset is empty after dropping NaNs.")

    # Print regime statistics
    regime_counts = df['Market_Regime'].value_counts()
    total = len(df)
    print(f"\nMarket Regime Distribution:")
    print(f"  Sideways/Choppy: {regime_counts.get(0, 0)} ({regime_counts.get(0, 0)/total*100:.1f}%)")
    print(f"  Uptrend: {regime_counts.get(1, 0)} ({regime_counts.get(1, 0)/total*100:.1f}%)")
    print(f"  Downtrend: {regime_counts.get(2, 0)} ({regime_counts.get(2, 0)/total*100:.1f}%)")

    return df


# ==========================================
# 3. TRADING ENVIRONMENT (TREND-FOLLOWING)
# ==========================================
class TrendFollowingEnv(gym.Env):
    def __init__(self, df, initial_balance=10000, trade_only_trends=True):
        super().__init__()

        self.df = df
        self.initial_balance = initial_balance
        self.trade_only_trends = trade_only_trends  # Filter for trending markets only

        # Risk management
        self.max_risk_pct = 0.01
        self.sl_atr_multiplier = 1.5
        self.tp_atr_multiplier = 2.0
        self.spread_cost = 0.30

        # Action space: 0 = flat, 1 = long, 2 = short
        self.action_space = spaces.Discrete(3)

        # Observation: 15 original + 4 state + 5 trend features = 24
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(24,), dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0
        self.portfolio_value = self.initial_balance
        self.prev_equity = self.initial_balance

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
        self.equity_history = []
        
        # Tracking for visualization
        self.trade_entries = []  # [(step, price, type)]
        self.trade_exits = []    # [(step, price, type, pnl)]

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
            # Original features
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
            # State features
            float(self.position),
            time_normalized,
            sl_distance,
            self.cooldown_remaining / 6.0,
            # NEW: Trend features
            row['ADX'] / 100.0,  # Normalize
            row['Plus_DI'] / 100.0,
            row['Minus_DI'] / 100.0,
            row['Price_Slope'] * 100,  # Scale up
            float(row['Market_Regime'])  # 0, 1, or 2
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

        trade_type = 'Long' if self.position == 1 else 'Short'
        
        self.trades.append({
            'entry_step': self.entry_step,
            'exit_step': self.current_step,
            'entry': self.entry_price,
            'exit': exit_price,
            'pnl': pnl,
            'reason': reason,
            'r_multiple': r_multiple,
            'type': trade_type,
            'sl_price': self.sl_price,
            'tp_price': self.tp_price,
            'regime_at_entry': self.df.iloc[self.entry_step]['Market_Regime']
        })
        
        # Track for visualization
        self.trade_exits.append((self.current_step, exit_price, trade_type, pnl))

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
        market_regime = row['Market_Regime']

        done = False
        step_reward = 0.0  # Initialize SPARSE reward

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        # Parse action
        if isinstance(action, np.ndarray):
            action = int(action.item())
        target_position = {0: 0, 1: 1, 2: -1}[action]

        # ==========================================
        # 1) EXIT LOGIC (Hard Stops + Dynamic AI Exit)
        # ==========================================
        if self.position == 1:
            if current_low <= self.sl_price:
                # Hard SL hit
                step_reward = self._close_position(self.sl_price, "SL")
                self.cooldown_remaining = 6
            elif current_high >= self.tp_price:
                # Hard TP hit
                step_reward = self._close_position(self.tp_price, "TP")
            elif target_position == 0:
                # DYNAMIC EXIT: Agent chose to close the trade early
                step_reward = self._close_position(current_close, "Agent_Exit")
            else:
                # Small penalty for holding a position to encourage faster turnaround
                step_reward = -0.001 

        elif self.position == -1:
            if current_high >= self.sl_price:
                # Hard SL hit
                step_reward = self._close_position(self.sl_price, "SL")
                self.cooldown_remaining = 6
            elif current_low <= self.tp_price:
                # Hard TP hit
                step_reward = self._close_position(self.tp_price, "TP")
            elif target_position == 0:
                # DYNAMIC EXIT: Agent chose to close the trade early
                step_reward = self._close_position(current_close, "Agent_Exit")
            else:
                # Small penalty for holding a position
                step_reward = -0.001 

        # ==========================================
        # 2) ENTRY LOGIC (Unrestricted)
        # ==========================================
        if self.position == 0 and self.cooldown_remaining == 0:
            # We removed the hard-coded regime and breakout blockers. 
            # The agent now has full freedom to enter, forcing it to learn 
            # FROM THE OBSERVATIONS what a good setup looks like.
            
            if target_position != 0:
                self.entry_price = current_close
                self.position = target_position
                self.entry_step = self.current_step

                risk_amount = self.portfolio_value * self.max_risk_pct
                sl_distance_abs = max(atr * self.sl_atr_multiplier, current_close * 0.0005)
                true_risk_per_unit = sl_distance_abs + self.spread_cost
                self.position_size = risk_amount / true_risk_per_unit
                self.risk_amount_at_entry = risk_amount

                cost = self.position_size * self.spread_cost
                self.portfolio_value -= cost
                
                # Tiny penalty on entry to represent spread cost, discouraging over-trading
                step_reward = -0.05

                if self.position == 1:
                    self.sl_price = self.entry_price - sl_distance_abs
                    self.tp_price = self.entry_price + (atr * self.tp_atr_multiplier)
                else:
                    self.sl_price = self.entry_price + sl_distance_abs
                    self.tp_price = self.entry_price - (atr * self.tp_atr_multiplier)
                
                # Track for visualization
                trade_type = 'Long' if self.position == 1 else 'Short'
                self.trade_entries.append((self.current_step, self.entry_price, trade_type))

        # ==========================================
        # 3) EQUITY TRACKING & ENVIRONMENT UPDATES
        # ==========================================
        current_equity = self.portfolio_value
        if self.position == 1:
            current_equity += (current_close - self.entry_price) * self.position_size
        elif self.position == -1:
            current_equity += (self.entry_price - current_close) * self.position_size

        self.prev_equity = current_equity
        self.value_history.append(self.portfolio_value)
        self.equity_history.append(current_equity)
        self.current_step += 1

        if self.portfolio_value <= self.initial_balance * 0.1 or self.current_step >= len(self.df) - 1:
            done = True

        info = {
            'portfolio_value': self.portfolio_value,
            'current_equity': current_equity,
            'position': self.position,
            'market_regime': market_regime
        }
        
        return self._get_observation(), step_reward, done, False, info


# ==========================================
# 4. TRAINING CALLBACK (Progress Tracking)
# ==========================================
class TrainingCallback(BaseCallback):
    def __init__(self, check_freq=10000):
        super().__init__()
        self.check_freq = check_freq

    def _on_step(self):
        if self.n_calls % self.check_freq == 0:
            print(f"Steps: {self.n_calls:,} | Rollouts: {self.n_calls // self.model.n_steps}")
        return True


# ==========================================
# 5. LIVE VISUALIZATION DURING BACKTESTING
# ==========================================
class LiveBacktestVisualizer:
    def __init__(self, env, update_interval=50):
        """
        Real-time visualization of backtesting
        update_interval: Update chart every N steps (lower = slower but smoother)
        """
        self.env = env
        self.update_interval = update_interval
        
        # Setup the plot
        plt.style.use('dark_background')
        self.fig = plt.figure(figsize=(16, 10))
        gs = gridspec.GridSpec(3, 2, figure=self.fig, hspace=0.3, wspace=0.3)
        
        # Candlestick chart (main)
        self.ax_candles = self.fig.add_subplot(gs[0:2, :])
        self.ax_equity = self.fig.add_subplot(gs[2, 0])
        self.ax_metrics = self.fig.add_subplot(gs[2, 1])
        
        self.window_size = 100  # Show last 100 candles
        
    def plot_candlestick(self, df, start_idx, end_idx):
        """Draw candlestick chart with positions"""
        self.ax_candles.clear()
        
        window_df = df.iloc[start_idx:end_idx]
        
        # Plot candlesticks
        for idx, row in window_df.iterrows():
            i = window_df.index.get_loc(idx)
            color = 'lime' if row['Close'] >= row['Open'] else 'red'
            
            # Draw high-low line
            self.ax_candles.plot([i, i], [row['Low'], row['High']], color=color, linewidth=0.5)
            
            # Draw body
            body_height = abs(row['Close'] - row['Open'])
            body_bottom = min(row['Open'], row['Close'])
            self.ax_candles.add_patch(Rectangle((i-0.3, body_bottom), 0.6, body_height, 
                                                  facecolor=color, edgecolor=color))
        
        # Overlay regime coloring (background)
        for idx, row in window_df.iterrows():
            i = window_df.index.get_loc(idx)
            regime = row['Market_Regime']
            if regime == 1:  # Uptrend
                self.ax_candles.axvspan(i-0.5, i+0.5, alpha=0.1, color='green')
            elif regime == 2:  # Downtrend
                self.ax_candles.axvspan(i-0.5, i+0.5, alpha=0.1, color='red')
            # Sideways = no color (black background)
        
        # Mark entry points
        for entry_step, entry_price, trade_type in self.env.trade_entries:
            if start_idx <= entry_step < end_idx:
                i = entry_step - start_idx
                marker = '^' if trade_type == 'Long' else 'v'
                color = 'cyan' if trade_type == 'Long' else 'magenta'
                self.ax_candles.plot(i, entry_price, marker, markersize=10, color=color)
        
        # Mark exit points
        for exit_step, exit_price, trade_type, pnl in self.env.trade_exits:
            if start_idx <= exit_step < end_idx:
                i = exit_step - start_idx
                marker = 'x'
                color = 'lime' if pnl > 0 else 'red'
                self.ax_candles.plot(i, exit_price, marker, markersize=10, color=color, markeredgewidth=2)
        
        # Current position
        if self.env.position != 0:
            current_idx = end_idx - 1 - start_idx
            if current_idx >= 0:
                current_price = window_df.iloc[-1]['Close']
                
                # Draw SL and TP lines
                self.ax_candles.axhline(self.env.sl_price, color='red', linestyle='--', 
                                       linewidth=1, alpha=0.7, label='Stop Loss')
                self.ax_candles.axhline(self.env.tp_price, color='lime', linestyle='--', 
                                       linewidth=1, alpha=0.7, label='Take Profit')
                
                # Position indicator
                pos_text = "LONG" if self.env.position == 1 else "SHORT"
                self.ax_candles.text(0.02, 0.98, f"Position: {pos_text}", 
                                    transform=self.ax_candles.transAxes,
                                    fontsize=12, color='yellow', weight='bold',
                                    verticalalignment='top',
                                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
        
        self.ax_candles.set_ylabel('Price', fontsize=10)
        self.ax_candles.set_title('Live Market | Green BG=Uptrend | Red BG=Downtrend | Black=Sideways', 
                                  fontsize=12, weight='bold')
        self.ax_candles.grid(True, alpha=0.2)
        self.ax_candles.legend(loc='upper right', fontsize=8)
        
    def plot_equity_curve(self):
        """Draw equity curve"""
        self.ax_equity.clear()
        
        if len(self.env.equity_history) > 1:
            self.ax_equity.plot(self.env.equity_history, color='cyan', linewidth=1.5)
            self.ax_equity.axhline(self.env.initial_balance, color='white', 
                                  linestyle='--', linewidth=0.8, alpha=0.5, label='Initial')
            
            # Fill area
            self.ax_equity.fill_between(range(len(self.env.equity_history)), 
                                       self.env.equity_history, 
                                       self.env.initial_balance,
                                       where=np.array(self.env.equity_history) >= self.env.initial_balance,
                                       facecolor='green', alpha=0.3)
            self.ax_equity.fill_between(range(len(self.env.equity_history)), 
                                       self.env.equity_history, 
                                       self.env.initial_balance,
                                       where=np.array(self.env.equity_history) < self.env.initial_balance,
                                       facecolor='red', alpha=0.3)
        
        self.ax_equity.set_ylabel('Equity ($)', fontsize=10)
        self.ax_equity.set_xlabel('Step', fontsize=10)
        self.ax_equity.set_title('Live Equity Curve', fontsize=11, weight='bold')
        self.ax_equity.grid(True, alpha=0.2)
        self.ax_equity.legend(fontsize=8)
        
    def plot_metrics(self):
        """Display key metrics"""
        self.ax_metrics.clear()
        self.ax_metrics.axis('off')
        
        # Calculate metrics
        current_equity = self.env.equity_history[-1] if self.env.equity_history else self.env.initial_balance
        pnl = current_equity - self.env.initial_balance
        pnl_pct = (pnl / self.env.initial_balance) * 100
        
        total_trades = len(self.env.trades)
        winning_trades = len([t for t in self.env.trades if t['pnl'] > 0])
        losing_trades = total_trades - winning_trades
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        
        # Calculate max drawdown
        if len(self.env.equity_history) > 1:
            equity_array = np.array(self.env.equity_history)
            running_max = np.maximum.accumulate(equity_array)
            drawdown = (equity_array - running_max) / running_max * 100
            max_dd = drawdown.min()
        else:
            max_dd = 0
        
        # R-multiples
        r_multiples = [t['r_multiple'] for t in self.env.trades if 'r_multiple' in t]
        avg_r = np.mean(r_multiples) if r_multiples else 0
        
        # Regime trade distribution
        regime_trades = {0: 0, 1: 0, 2: 0}
        for t in self.env.trades:
            regime_trades[t.get('regime_at_entry', 0)] += 1
        
        # Format metrics text
        metrics_text = f"""
╔══════════════════════════════════╗
║     PERFORMANCE METRICS          ║
╠══════════════════════════════════╣
║ Current Equity: ${current_equity:,.2f}
║ P&L: ${pnl:,.2f} ({pnl_pct:+.2f}%)
║ Max Drawdown: {max_dd:.2f}%
╠══════════════════════════════════╣
║ Total Trades: {total_trades}
║ Winners: {winning_trades} | Losers: {losing_trades}
║ Win Rate: {win_rate:.1f}%
║ Avg R-Multiple: {avg_r:.2f}R
╠══════════════════════════════════╣
║ TRADES BY REGIME:
║ Sideways: {regime_trades[0]}
║ Uptrend: {regime_trades[1]}
║ Downtrend: {regime_trades[2]}
╠══════════════════════════════════╣
║ Current Step: {self.env.current_step}/{len(self.env.df)}
║ Progress: {self.env.current_step/len(self.env.df)*100:.1f}%
╚══════════════════════════════════╝
        """
        
        self.ax_metrics.text(0.05, 0.95, metrics_text, 
                           transform=self.ax_metrics.transAxes,
                           fontsize=9, family='monospace',
                           verticalalignment='top',
                           color='white',
                           bbox=dict(boxstyle='round', facecolor='black', alpha=0.8))
    
    def update(self):
        """Update all plots"""
        current_step = self.env.current_step
        
        # Determine window for candlestick chart
        end_idx = current_step
        start_idx = max(0, end_idx - self.window_size)
        
        self.plot_candlestick(self.env.df, start_idx, end_idx)
        self.plot_equity_curve()
        self.plot_metrics()
        
        plt.pause(0.001)  # Allow plot to update
        
    def show_final(self):
        """Show final results and wait for user to close"""
        self.update()
        print("\n" + "="*50)
        print("BACKTEST COMPLETE - Close the plot window to exit")
        print("="*50)
        plt.show()


# ==========================================
# 6. EXECUTION MODES
# ==========================================
def train_model(df, model_name="ppo_trend_follower", timesteps=500000):
    """Training mode"""
    print("\n" + "="*60)
    print("TRAINING MODE - Trend Following Bot")
    print("="*60)
    
    env = TrendFollowingEnv(df, trade_only_trends=True)
    
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[256, 256, 128])
    )
    
    print(f"\nStarting training for {timesteps:,} timesteps...")
    print("This may take a while...\n")
    
    callback = TrainingCallback(check_freq=10000)
    model.learn(total_timesteps=timesteps, callback=callback)
    
    model.save(model_name)
    print(f"\n{'='*60}")
    print(f"✓ Model saved as {model_name}.zip")
    print(f"{'='*60}")
    
    return model


def test_model(df, model_path="ppo_trend_follower", live_viz=True, viz_update_interval=50):
    """Testing/Backtesting mode with live visualization"""
    print("\n" + "="*60)
    print("TESTING MODE - Backtest with Live Visualization")
    print("="*60)
    
    # Load model
    print(f"Loading model from {model_path}.zip...")
    model = PPO.load(model_path)
    
    # Create test environment
    env = TrendFollowingEnv(df, trade_only_trends=True)
    
    # Setup visualizer if requested
    if live_viz:
        viz = LiveBacktestVisualizer(env, update_interval=viz_update_interval)
        plt.ion()  # Interactive mode
    
    # Run backtest
    print("Running backtest...\n")
    obs, _ = env.reset()
    done = False
    step_count = 0
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        step_count += 1
        
        # Update visualization
        if live_viz and step_count % viz_update_interval == 0:
            viz.update()
    
    # Final update
    if live_viz:
        viz.show_final()
    
    # Print detailed results
    print_backtest_results(env)


def print_backtest_results(env):
    """Print comprehensive backtest statistics"""
    print("\n" + "="*60)
    print("BACKTEST RESULTS")
    print("="*60)
    
    trades = env.trades
    final_equity = env.equity_history[-1] if env.equity_history else env.initial_balance
    pnl = final_equity - env.initial_balance
    pnl_pct = (pnl / env.initial_balance) * 100
    
    print(f"\n📊 OVERALL PERFORMANCE")
    print(f"  Initial Balance: ${env.initial_balance:,.2f}")
    print(f"  Final Equity: ${final_equity:,.2f}")
    print(f"  Net P&L: ${pnl:,.2f} ({pnl_pct:+.2f}%)")
    
    if len(trades) > 0:
        winning_trades = [t for t in trades if t['pnl'] > 0]
        losing_trades = [t for t in trades if t['pnl'] <= 0]
        
        print(f"\n📈 TRADE STATISTICS")
        print(f"  Total Trades: {len(trades)}")
        print(f"  Winning Trades: {len(winning_trades)} ({len(winning_trades)/len(trades)*100:.1f}%)")
        print(f"  Losing Trades: {len(losing_trades)} ({len(losing_trades)/len(trades)*100:.1f}%)")
        
        if winning_trades:
            avg_win = np.mean([t['pnl'] for t in winning_trades])
            max_win = max([t['pnl'] for t in winning_trades])
            print(f"  Average Win: ${avg_win:.2f}")
            print(f"  Largest Win: ${max_win:.2f}")
        
        if losing_trades:
            avg_loss = np.mean([t['pnl'] for t in losing_trades])
            max_loss = min([t['pnl'] for t in losing_trades])
            print(f"  Average Loss: ${avg_loss:.2f}")
            print(f"  Largest Loss: ${max_loss:.2f}")
        
        # Profit factor
        total_wins = sum([t['pnl'] for t in winning_trades]) if winning_trades else 0
        total_losses = abs(sum([t['pnl'] for t in losing_trades])) if losing_trades else 0
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        print(f"  Profit Factor: {profit_factor:.2f}")
        
        # R-multiples
        r_multiples = [t['r_multiple'] for t in trades]
        print(f"\n💰 RISK METRICS (R-Multiples)")
        print(f"  Average R: {np.mean(r_multiples):.2f}R")
        print(f"  Best Trade: {max(r_multiples):.2f}R")
        print(f"  Worst Trade: {min(r_multiples):.2f}R")
        
        # Exit reasons
        sl_count = len([t for t in trades if t['reason'] == 'SL'])
        tp_count = len([t for t in trades if t['reason'] == 'TP'])
        print(f"\n🎯 EXIT ANALYSIS")
        print(f"  Stop Loss Hits: {sl_count} ({sl_count/len(trades)*100:.1f}%)")
        print(f"  Take Profit Hits: {tp_count} ({tp_count/len(trades)*100:.1f}%)")
        
        # Regime analysis
        regime_map = {0: 'Sideways', 1: 'Uptrend', 2: 'Downtrend'}
        regime_counts = {0: 0, 1: 0, 2: 0}
        regime_pnl = {0: 0, 1: 0, 2: 0}
        for t in trades:
            regime = t.get('regime_at_entry', 0)
            regime_counts[regime] += 1
            regime_pnl[regime] += t['pnl']
        
        print(f"\n🌊 MARKET REGIME ANALYSIS")
        for regime_id, regime_name in regime_map.items():
            count = regime_counts[regime_id]
            pnl_regime = regime_pnl[regime_id]
            if count > 0:
                print(f"  {regime_name}: {count} trades, P&L: ${pnl_regime:.2f}")
        
        # Drawdown
        if len(env.equity_history) > 1:
            equity_array = np.array(env.equity_history)
            running_max = np.maximum.accumulate(equity_array)
            drawdown = (equity_array - running_max) / running_max * 100
            max_dd = drawdown.min()
            print(f"\n📉 DRAWDOWN")
            print(f"  Maximum Drawdown: {max_dd:.2f}%")
    else:
        print("\n⚠️  No trades were executed!")
    
    print("="*60 + "\n")


# ==========================================
# 7. MAIN ENTRY POINT
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Trend-Following Trading Bot with PPO')
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'test', 'both'],
                       help='Execution mode: train, test, or both')
    parser.add_argument('--data', type=str, default='XAU_5m_data.csv',
                       help='Path to CSV data file')
    parser.add_argument('--model', type=str, default='ppo_trend_follower',
                       help='Model name for save/load')
    parser.add_argument('--timesteps', type=int, default=500000,
                       help='Training timesteps')
    parser.add_argument('--train-split', type=float, default=0.8,
                       help='Train/test split ratio (default: 0.8)')
    parser.add_argument('--no-viz', action='store_true',
                       help='Disable live visualization during testing')
    parser.add_argument('--viz-interval', type=int, default=50,
                       help='Visualization update interval (steps)')
    
    args = parser.parse_args()
    
    # Load and prepare data
    print("\n" + "="*60)
    print("Loading data...")
    df = load_and_prepare_data(args.data)
    
    # Split data
    split_idx = int(len(df) * args.train_split)
    df_train = df.iloc[:split_idx].copy()
    df_test = df.iloc[split_idx:].copy()
    
    print(f"Train samples: {len(df_train)} | Test samples: {len(df_test)}")
    print("="*60)
    
    # Execute based on mode
    if args.mode == 'train':
        train_model(df_train, model_name=args.model, timesteps=args.timesteps)
        
    elif args.mode == 'test':
        test_model(df_test, model_path=args.model, 
                  live_viz=not args.no_viz, 
                  viz_update_interval=args.viz_interval)
        
    elif args.mode == 'both':
        # Train first
        train_model(df_train, model_name=args.model, timesteps=args.timesteps)
        
        # Ask user if they want to test
        response = input("\nTraining complete. Run backtest now? (y/n): ")
        if response.lower() == 'y':
            test_model(df_test, model_path=args.model,
                      live_viz=not args.no_viz,
                      viz_update_interval=args.viz_interval)
