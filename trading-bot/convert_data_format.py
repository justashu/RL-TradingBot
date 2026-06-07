import pandas as pd

# Load your CSV (comma-separated)
df = pd.read_csv("btc_usd_5m_bitstamp_18-08-2011_27-04-2021.csv")

# Convert Timestamp (milliseconds) → datetime
df['Date'] = pd.to_datetime(df['Timestamp'], unit='ms')

# Format as: YYYY.MM.DD HH:MM
df['Date'] = df['Date'].dt.strftime('%Y.%m.%d %H:%M')

# Reorder and select columns
df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]

# Save as semicolon-separated CSV
df.to_csv("btc_usd_5m_bitstamp_18-08-2011_27-04-2021.csv", sep=';', index=False)

print("Conversion complete")