"""
Quick single-run backtest for the Gaussian Channel Strategy.
Edit the parameters below and run: python run_gaussian_backtest.py
"""

import sys
sys.path.insert(0, ".")

from engine.data_loader import load_csv
from engine.backtester_v2 import BacktesterV2
from engine.visualizer import plot_results
from strategies.gaussian_channel import make_strategy

# ============================================================
# DATA
# ============================================================
df = load_csv("data/INDEX_ETHUSD, 240.csv", start="2018-01-01")

print(f"Loaded {len(df)} candles: {df.index[0]} -> {df.index[-1]}")

# ============================================================
# STRATEGY PARAMETERS — edit these!
# ============================================================
strat = make_strategy(
    # Gaussian core
    source_type="hlc3",
    sampling_period=144,
    poles=4,
    tr_multiplier=1.414,
    reduced_lag=False,
    fast_response=False,
    # EMA filter
    use_ema_filter=False,
    ema_length=200,
    # RSI filter
    use_rsi_filter=False,
    rsi_length=14,
    rsi_ob=70,
    rsi_os=30,
    # ATR stops
    use_atr_stops=False,
    atr_length=14,
    sl_mult=2.5,
    tp_mult=4.0,
    # Trailing stop
    use_trailing_stop=False,
    trail_mult=3.0,
)

# ============================================================
# RUN
# ============================================================
bt = BacktesterV2(
    df,
    initial_capital=100,
    commission_pct=0.045,
    slippage_pct=0.01,
    history_window=512,
)
bt.run(strat)
metrics = bt.report()

# Plot equity curve (PNG)
try:
    plot_results(bt, title="Gaussian Channel Strategy — ETHUSD 4H")
    print("\nChart saved to backtest_results.png")
except Exception as e:
    print(f"Could not plot PNG: {e}")

# Generate interactive HTML report
try:
    from engine.html_report import generate_html_report
    html_path = generate_html_report(bt,
        title="Gaussian Channel Strategy — ETHUSD 4H",
        filename="backtest_report.html")
    print(f"Open in browser: file:///{html_path.replace(chr(92), '/')}")
except Exception as e:
    print(f"Could not generate HTML: {e}")
