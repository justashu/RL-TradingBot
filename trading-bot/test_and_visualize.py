import pandas as pd
import numpy as np
import plotly.graph_objects as go
from stable_baselines3 import PPO
from trading_bot_5min import load_and_prepare_data, TradingEnv # Ensure your main file is named trading_bot.py

def visualize_trades(df, trades):
    print("Generating interactive chart...")
    
    # Calculate lightweight EMAs for visual context
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()

    # Create the candlestick figure
    fig = go.Figure(data=[go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Price'
    )])

    # Add EMAs
    fig.add_trace(go.Scatter(x=df.index, y=df['EMA_20'], mode='lines', line=dict(color='blue', width=1), name='EMA 20'))
    fig.add_trace(go.Scatter(x=df.index, y=df['EMA_50'], mode='lines', line=dict(color='orange', width=1), name='EMA 50'))

    # Plot trades with clean SL/TP visualization
    for trade in trades:
        entry_idx = df.index[trade['entry_step']]
        exit_idx = df.index[trade['exit_step']]
        
        is_win = trade['pnl'] > 0
        trade_color = 'green' if is_win else 'red'
        
        # Entry Marker
        fig.add_trace(go.Scatter(
            x=[entry_idx], y=[trade['entry']],
            mode='markers',
            marker=dict(
                symbol='triangle-up' if trade['type'] == 'Long' else 'triangle-down',
                color=trade_color, size=12, line=dict(width=2, color='black')
            ),
            name=f"{trade['type']} Entry",
            showlegend=False,
            hoverinfo='text',
            hovertext=f"{trade['type']} Entry<br>Price: {trade['entry']:.2f}"
        ))

        # Exit Marker
        fig.add_trace(go.Scatter(
            x=[exit_idx], y=[trade['exit']],
            mode='markers',
            marker=dict(symbol='x', color=trade_color, size=8, line=dict(width=1, color='black')),
            name='Exit',
            showlegend=False,
            hoverinfo='text',
            hovertext=f"Exit ({trade['reason']})<br>PnL: ${trade['pnl']:.2f}"
        ))

        # Side-by-side SL/TP lines for the duration of the trade
        fig.add_trace(go.Scatter(
            x=[entry_idx, exit_idx], y=[trade['sl_price'], trade['sl_price']],
            mode='lines', line=dict(color='red', width=2, dash='dot'),
            name='SL', showlegend=False, hoverinfo='skip'
        ))
        
        fig.add_trace(go.Scatter(
            x=[entry_idx, exit_idx], y=[trade['tp_price'], trade['tp_price']],
            mode='lines', line=dict(color='green', width=2, dash='dot'),
            name='TP', showlegend=False, hoverinfo='skip'
        ))

    # Clean UI Layout
    fig.update_layout(
        title='PPO Trading Bot Backtest Execution',
        yaxis_title='Price',
        xaxis_title='Date',
        xaxis_rangeslider_visible=False,
        template='plotly_dark',
        height=800,
        margin=dict(l=50, r=50, t=50, b=50)
    )

    # Save and open in browser
    fig.write_html("backtest_results.html", auto_open=True)
    print("Chart saved and opened as backtest_results.html")


if __name__ == "__main__":
    # 1. Load Data
    # Point this to your separate testing file
    test_file_path = 'XAU_5m_data_test.csv' 
    df_test = load_and_prepare_data(test_file_path)
    
    # 2. Setup Environment
    env_test = TradingEnv(df_test)
    
    # 3. Load Model (Make sure you saved it in your main script using: model.save("ppo_trading_model"))
    try:
        model = PPO.load("ppo_trading_model")
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Could not load model: {e}")
        print("Ensure you added `model.save('ppo_trading_model')` at the end of your training script.")
        exit()

    # 4. Run Execution
    print("Running Backtest...")
    obs, _ = env_test.reset()
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env_test.step(action)

    print(f"Backtest Complete. Total Trades Taken: {len(env_test.trades)}")
    print(f"Final Portfolio Value: ${env_test.portfolio_value:,.2f}")
    
    # 5. Visualize
    if len(env_test.trades) > 0:
        visualize_trades(df_test, env_test.trades)
    else:
        print("No trades were taken to visualize.")