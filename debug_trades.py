"""
Debug script: dump first 20 trades and key signal events
to compare with TradingView trade list.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from engine.data_loader import load_csv
from engine.backtester_v2 import BacktesterV2
from strategies.gaussian_channel_v4 import make_strategy

# Load data
df = load_csv("data/INDEX_ETHUSD, 240.csv", start="2018-01-01")

print(f"Data: {len(df)} candles, {df.index[0]} -> {df.index[-1]}")
print()

# Run with default params
strat = make_strategy()
bt = BacktesterV2(
    df.copy(),
    initial_capital=100,
    commission_pct=0.045,
    slippage_pct=0.0,
    history_window=512,
)
bt.run(strat, silent=True)

print(f"Total trades: {len(bt.trades)}")
print(f"Final equity: ${bt.equity_df['equity'].iloc[-1]:.2f}")
print()

# Print first 20 trades
print("=" * 120)
print(f"{'#':>3} {'Side':<6} {'Entry Date':<22} {'Entry Price':>12} {'Exit Date':<22} {'Exit Price':>12} {'PnL':>10} {'PnL%':>8} {'Reason':<10}")
print("=" * 120)
for i, t in enumerate(bt.trades[:30]):
    print(f"{i+1:>3} {t.side:<6} {str(t.entry_date):<22} {t.entry_price:>12.2f} {str(t.exit_date):<22} {t.exit_price:>12.2f} {t.pnl:>+10.4f} {t.pnl_pct:>+8.2f}% {t.exit_reason:<10}")

print()
print("=" * 120)
print("SIGNAL DEBUG: First 500 bars with signals")
print("=" * 120)

# Re-run but this time capture signals
import math

def _binom(n, k):
    if k < 0 or k > n:
        return 0
    return math.factorial(n) // (math.factorial(k) * math.factorial(n - k))

def _compute_gaussian_filter(src_arr, N, period):
    length = len(src_arr)
    beta = (1 - math.cos(4 * math.pi / period)) / (math.pow(2, 2.0 / N) - 1)
    alpha = -beta + math.sqrt(beta ** 2 + 2 * beta)
    filt = np.zeros(length)
    for t in range(length):
        filt[t] = (alpha ** N) * src_arr[t]
        for k in range(1, N + 1):
            if t - k >= 0:
                sign = (-1) ** (k + 1)
                coeff = _binom(N, k)
                filt[t] += sign * coeff * ((1 - alpha) ** k) * filt[t - k]
    return filt

# Compute indicators
h = df['high'].values
l = df['low'].values
c = df['close'].values
src = (h + l + c) / 3.0
n = len(c)

tr_arr = np.zeros(n)
for t in range(n):
    if t == 0:
        tr_arr[t] = h[t] - l[t]
    else:
        tr_arr[t] = max(h[t] - l[t], abs(h[t] - c[t-1]), abs(l[t] - c[t-1]))

N = 4
per = 144
beta_val = (1 - math.cos(4 * math.pi / per)) / (math.pow(2, 2.0 / N) - 1)
alpha_val = -beta_val + math.sqrt(beta_val ** 2 + 2 * beta_val)

filt = _compute_gaussian_filter(src, N, per)

filttr = _compute_gaussian_filter(tr_arr, N, per)

hband = filt + filttr * 1.414
lband = filt - filttr * 1.414

# Print signal events in first 500 bars
print(f"{'Bar':>5} {'Date':<22} {'Close':>10} {'HBand':>10} {'LBand':>10} {'Signal':<20}")
print("-" * 90)
signal_count = 0
for i in range(2, min(len(c), 1000)):
    close_now = c[i]
    close_prev = c[i-1]
    hband_now = hband[i]
    hband_prev = hband[i-1]
    lband_now = lband[i]
    lband_prev = lband[i-1]

    cross_over_hband = close_prev <= hband_prev and close_now > hband_now
    cross_under_lband = close_prev >= lband_prev and close_now < lband_now
    cross_under_hband = close_prev >= hband_prev and close_now < hband_now
    cross_over_lband = close_prev <= lband_prev and close_now > lband_now

    signals = []
    if cross_over_hband:
        signals.append("CROSS_OVER_HBAND")
    if cross_under_lband:
        signals.append("CROSS_UNDER_LBAND")
    if cross_under_hband:
        signals.append("CROSS_UNDER_HBAND")
    if cross_over_lband:
        signals.append("CROSS_OVER_LBAND")

    if signals:
        signal_count += 1
        dt = df.index[i]
        for sig in signals:
            print(f"{i:>5} {str(dt):<22} {close_now:>10.2f} {hband_now:>10.2f} {lband_now:>10.2f} {sig:<20}")

print(f"\nTotal signal events in first 1000 bars: {signal_count}")
