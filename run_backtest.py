"""
Run Backtest - Main entry point.

Usage:
    python run_backtest.py

Edit the settings below to configure your backtest.
"""

import sys
sys.path.insert(0, ".")

from engine.data_loader import fetch_ohlcv, save_csv, load_csv
from engine.backtester import Backtester
from engine.visualizer import plot_results

# === IMPORT YOUR STRATEGY HERE ===
from strategies.sma_crossover import strategy
# from strategies.rsi_strategy import strategy

# === SETTINGS ===
SYMBOL = "BTC/USDT"
TIMEFRAME = "1d"
EXCHANGE = "binance"
CANDLES = 365           # how many candles to fetch
INITIAL_CAPITAL = 10000  # starting capital in USDT
COMMISSION = 0.1         # commission per trade in %

# === DATA ===
# Option 1: Fetch from exchange (requires internet)
data = fetch_ohlcv(SYMBOL, TIMEFRAME, EXCHANGE, limit=CANDLES)
save_csv(data, f"data/{SYMBOL.replace('/', '_')}_{TIMEFRAME}.csv")

# Option 2: Load from CSV (uncomment to use saved data)
# data = load_csv("data/BTC_USDT_1d.csv")

# === RUN BACKTEST ===
bt = Backtester(data, initial_capital=INITIAL_CAPITAL, commission_pct=COMMISSION)
bt.run(strategy)

# === RESULTS ===
metrics = bt.report()

# === CHART ===
plot_results(bt, title=f"{SYMBOL} - SMA Crossover Strategy")

# === TRADE LOG ===
print("\nTrade Log:")
for i, trade in enumerate(bt.trades, 1):
    print(f"  {i}. {trade}")
