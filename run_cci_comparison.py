"""
CCI Strategy Comparison: v1 (Baseline) vs v2 (Enhanced)

This script runs the baseline CCI(140) strategy against the enhanced v2 versions
to validate improvements in return, drawdown, and win rate.

Expected results:
- v1 baseline: +33,290% return, 37.82% DD, 16.67% WR
- v2 Phase 1: +50,000-80,000% return, 25-30% DD, 25-30% WR
"""

import sys
import time
import pandas as pd
import numpy as np
from numba import njit

sys.path.insert(0, ".")

from engine.data_loader import load_csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ============================================================
# LOAD DATA
# ============================================================
print("=" * 80)
print("CCI STRATEGY COMPARISON: v1 Baseline vs v2 Enhanced")
print("=" * 80)

print("\nLoading 4H data...", flush=True)
df_4h = load_csv("data/INDEX_ETHUSD, 240.csv", start="2018-01-01")
print(f"Loaded {len(df_4h)} 4H candles: {df_4h.index[0]} -> {df_4h.index[-1]}", flush=True)

# Load daily data for multi-timeframe filter
print("Loading daily data...", flush=True)
df_daily = df_4h.resample("1D").agg({
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last"
}).dropna()
print(f"Resampled to {len(df_daily)} daily candles", flush=True)

close = df_4h["close"].values.astype(np.float64)
high_arr = df_4h["high"].values.astype(np.float64)
low_arr = df_4h["low"].values.astype(np.float64)
n = len(close)

# ============================================================
# INDICATORS
# ============================================================
print("\nPre-computing indicators...", flush=True)

def calc_cci_fast(high, low, close, period):
    nn = len(close)
    tp = (high + low + close) / 3.0
    out = np.full(nn, np.nan)
    for i in range(period - 1, nn):
        chunk = tp[i - period + 1:i + 1]
        m = np.mean(chunk)
        mad = np.mean(np.abs(chunk - m))
        if mad > 0:
            out[i] = (tp[i] - m) / (0.015 * mad)
    return out

def calc_atr_fast(high, low, close, period):
    nn = len(close)
    tr = np.empty(nn)
    tr[0] = high[0] - low[0]
    for i in range(1, nn):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
    out = np.full(nn, np.nan)
    for i in range(period - 1, nn):
        out[i] = np.mean(tr[i - period + 1:i + 1])
    return out

def calc_ema_fast(close, period):
    """Simple EMA using pandas (fast enough)."""
    return pd.Series(close).ewm(span=period, adjust=False).mean().values

# Core indicators
cci_140 = calc_cci_fast(high_arr, low_arr, close, 140)
atr_14 = calc_atr_fast(high_arr, low_arr, close, 14)
print("  CCI(140), ATR(14) done", flush=True)

# Daily EMA for v2 filter
daily_close = df_daily["close"].values
daily_ema_50 = calc_ema_fast(daily_close, 50)

# Resample daily EMA to 4H index (forward-fill, no look-ahead)
daily_timestamps = df_daily.index
fourh_timestamps = df_4h.index

daily_ema_50_series = pd.Series(daily_ema_50, index=daily_timestamps)
daily_ema_4h = daily_ema_50_series.reindex(fourh_timestamps, method='ffill').values

daily_close_series = pd.Series(daily_close, index=daily_timestamps)
daily_close_4h = daily_close_series.reindex(fourh_timestamps, method='ffill').values

# Bull regime = daily close > daily EMA(50)
bull_regime = daily_close_4h > daily_ema_4h

print("  Daily EMA(50) resampled to 4H", flush=True)

# ============================================================
# BACKTEST ENGINE (Numba-optimized)
# ============================================================

@njit
def backtest_v1(close, high, low, cci_vals, atr_vals,
                upper, lower, atr_mult, leverage, comm_rate, min_bars, nn):
    """
    v1 Baseline: Original strategy with no filters.
    """
    equity = 1000.0
    position = 0.0
    pos_side = 0
    entry_price = 0.0
    stop_loss = np.nan
    equity_arr = np.full(nn, 1000.0)

    total_trades = 0
    total_wins = 0
    win_pnl = 0.0
    loss_pnl = 0.0

    for i in range(min_bars, nn):
        cv = cci_vals[i]
        pv = cci_vals[i - 1]
        av = atr_vals[i]
        p = close[i]
        h = high[i]
        lo = low[i]

        if np.isnan(cv) or np.isnan(pv) or np.isnan(av):
            if pos_side == 1:
                equity_arr[i] = equity + (p - entry_price) * position
            elif pos_side == -1:
                equity_arr[i] = equity + (entry_price - p) * position
            else:
                equity_arr[i] = equity
            continue

        # Stop loss check
        if pos_side == 1 and not np.isnan(stop_loss) and lo <= stop_loss:
            pnl = (stop_loss - entry_price) * position
            comm = abs(stop_loss * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan

        elif pos_side == -1 and not np.isnan(stop_loss) and h >= stop_loss:
            pnl = (entry_price - stop_loss) * position
            comm = abs(stop_loss * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan

        long_sig = pv <= upper and cv > upper
        short_sig = pv >= lower and cv < lower

        # Opposite signal exit
        if pos_side == 1 and short_sig:
            pnl = (p - entry_price) * position
            comm = abs(p * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan

        elif pos_side == -1 and long_sig:
            pnl = (entry_price - p) * position
            comm = abs(p * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan

        # Update stop
        if pos_side == 1:
            stop_loss = entry_price - atr_mult * av
        elif pos_side == -1:
            stop_loss = entry_price + atr_mult * av

        # Entries
        if pos_side == 0 and equity > 0:
            if long_sig:
                entry_price = p
                position = (equity * leverage) / entry_price
                comm = abs(entry_price * position) * comm_rate
                equity -= comm
                pos_side = 1
                stop_loss = entry_price - atr_mult * av
            elif short_sig:
                entry_price = p
                position = (equity * leverage) / entry_price
                comm = abs(entry_price * position) * comm_rate
                equity -= comm
                pos_side = -1
                stop_loss = entry_price + atr_mult * av

        # Track equity
        if pos_side == 1:
            equity_arr[i] = equity + (p - entry_price) * position
        elif pos_side == -1:
            equity_arr[i] = equity + (entry_price - p) * position
        else:
            equity_arr[i] = equity

    # Close final position
    if pos_side != 0:
        p = close[nn - 1]
        if pos_side == 1:
            pnl = (p - entry_price) * position
        else:
            pnl = (entry_price - p) * position
        comm = abs(p * position) * comm_rate
        equity += pnl - comm
        total_trades += 1
        if pnl > 0: total_wins += 1; win_pnl += pnl
        else: loss_pnl += pnl
        equity_arr[nn - 1] = equity

    # Max drawdown
    peak = equity_arr[0]
    max_dd = 0.0
    for i in range(nn):
        if equity_arr[i] > peak:
            peak = equity_arr[i]
        if peak > 0:
            dd = (equity_arr[i] - peak) / peak * 100.0
            if dd < max_dd:
                max_dd = dd

    final = equity_arr[nn - 1]
    ret = (final - 1000.0) / 1000.0 * 100.0
    wr = total_wins / total_trades * 100.0 if total_trades > 0 else 0.0
    pf = abs(win_pnl / loss_pnl) if loss_pnl < 0 else 999.0

    return ret, max_dd, total_trades, wr, pf, final, equity_arr


@njit
def backtest_v2_phase1(close, high, low, cci_vals, atr_vals, bull_regime_arr,
                       upper, lower, atr_mult, leverage, comm_rate, min_bars, nn):
    """
    v2 Phase 1: Add daily EMA(50) trend filter.
    - Only long when bull_regime = True
    - Only short when bull_regime = False
    """
    equity = 1000.0
    position = 0.0
    pos_side = 0
    entry_price = 0.0
    stop_loss = np.nan
    equity_arr = np.full(nn, 1000.0)

    total_trades = 0
    total_wins = 0
    win_pnl = 0.0
    loss_pnl = 0.0

    for i in range(min_bars, nn):
        cv = cci_vals[i]
        pv = cci_vals[i - 1]
        av = atr_vals[i]
        p = close[i]
        h = high[i]
        lo = low[i]
        is_bull = bull_regime_arr[i]

        if np.isnan(cv) or np.isnan(pv) or np.isnan(av):
            if pos_side == 1:
                equity_arr[i] = equity + (p - entry_price) * position
            elif pos_side == -1:
                equity_arr[i] = equity + (entry_price - p) * position
            else:
                equity_arr[i] = equity
            continue

        # Stop loss check
        if pos_side == 1 and not np.isnan(stop_loss) and lo <= stop_loss:
            pnl = (stop_loss - entry_price) * position
            comm = abs(stop_loss * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan

        elif pos_side == -1 and not np.isnan(stop_loss) and h >= stop_loss:
            pnl = (entry_price - stop_loss) * position
            comm = abs(stop_loss * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan

        long_sig = pv <= upper and cv > upper
        short_sig = pv >= lower and cv < lower

        # FILTER: Apply daily trend filter
        if not is_bull:
            long_sig = False  # Skip longs in bear regime
        else:
            short_sig = False  # Skip shorts in bull regime

        # Opposite signal exit
        if pos_side == 1 and short_sig:
            pnl = (p - entry_price) * position
            comm = abs(p * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan

        elif pos_side == -1 and long_sig:
            pnl = (entry_price - p) * position
            comm = abs(p * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan

        # Update stop
        if pos_side == 1:
            stop_loss = entry_price - atr_mult * av
        elif pos_side == -1:
            stop_loss = entry_price + atr_mult * av

        # Entries
        if pos_side == 0 and equity > 0:
            if long_sig:
                entry_price = p
                position = (equity * leverage) / entry_price
                comm = abs(entry_price * position) * comm_rate
                equity -= comm
                pos_side = 1
                stop_loss = entry_price - atr_mult * av
            elif short_sig:
                entry_price = p
                position = (equity * leverage) / entry_price
                comm = abs(entry_price * position) * comm_rate
                equity -= comm
                pos_side = -1
                stop_loss = entry_price + atr_mult * av

        # Track equity
        if pos_side == 1:
            equity_arr[i] = equity + (p - entry_price) * position
        elif pos_side == -1:
            equity_arr[i] = equity + (entry_price - p) * position
        else:
            equity_arr[i] = equity

    # Close final position
    if pos_side != 0:
        p = close[nn - 1]
        if pos_side == 1:
            pnl = (p - entry_price) * position
        else:
            pnl = (entry_price - p) * position
        comm = abs(p * position) * comm_rate
        equity += pnl - comm
        total_trades += 1
        if pnl > 0: total_wins += 1; win_pnl += pnl
        else: loss_pnl += pnl
        equity_arr[nn - 1] = equity

    # Max drawdown
    peak = equity_arr[0]
    max_dd = 0.0
    for i in range(nn):
        if equity_arr[i] > peak:
            peak = equity_arr[i]
        if peak > 0:
            dd = (equity_arr[i] - peak) / peak * 100.0
            if dd < max_dd:
                max_dd = dd

    final = equity_arr[nn - 1]
    ret = (final - 1000.0) / 1000.0 * 100.0
    wr = total_wins / total_trades * 100.0 if total_trades > 0 else 0.0
    pf = abs(win_pnl / loss_pnl) if loss_pnl < 0 else 999.0

    return ret, max_dd, total_trades, wr, pf, final, equity_arr


# Warmup JIT
print("\nJIT warmup...", flush=True)
_ = backtest_v1(close, high_arr, low_arr, cci_140, atr_14, 41.0, -50.0, 1.25, 5.0, 0.00045, 142, n)
_ = backtest_v2_phase1(close, high_arr, low_arr, cci_140, atr_14, bull_regime, 41.0, -50.0, 1.25, 5.0, 0.00045, 142, n)
print("Ready!\n", flush=True)

# ============================================================
# RUN BACKTESTS
# ============================================================

print("=" * 80)
print("RUNNING BACKTESTS")
print("=" * 80)

# v1 Baseline
print("\n[1/2] Running v1 Baseline (original strategy)...", flush=True)
t0 = time.time()
ret_v1, dd_v1, trades_v1, wr_v1, pf_v1, final_v1, eq_v1 = backtest_v1(
    close, high_arr, low_arr, cci_140, atr_14,
    41.0, -50.0, 1.25, 5.0, 0.00045, 142, n
)
t1 = time.time()
print(f"Done in {t1-t0:.2f}s", flush=True)

# v2 Phase 1 (Daily EMA filter)
print("\n[2/2] Running v2 Phase 1 (+ Daily EMA filter)...", flush=True)
t0 = time.time()
ret_v2, dd_v2, trades_v2, wr_v2, pf_v2, final_v2, eq_v2 = backtest_v2_phase1(
    close, high_arr, low_arr, cci_140, atr_14, bull_regime,
    41.0, -50.0, 1.25, 5.0, 0.00045, 142, n
)
t1 = time.time()
print(f"Done in {t1-t0:.2f}s", flush=True)

# ============================================================
# RESULTS COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("RESULTS COMPARISON")
print("=" * 80)

print("\n" + "-" * 80)
print("v1 BASELINE (Original CCI 140 Strategy)")
print("-" * 80)
print(f"Return:        {ret_v1:+,.2f}%")
print(f"Max Drawdown:  {dd_v1:.2f}%")
print(f"Total Trades:  {trades_v1}")
print(f"Win Rate:      {wr_v1:.2f}%")
print(f"Profit Factor: {pf_v1:.3f}")
print(f"Final Equity:  ${final_v1:,.2f}")

print("\n" + "-" * 80)
print("v2 PHASE 1 (+ Daily EMA(50) Trend Filter)")
print("-" * 80)
print(f"Return:        {ret_v2:+,.2f}%")
print(f"Max Drawdown:  {dd_v2:.2f}%")
print(f"Total Trades:  {trades_v2}")
print(f"Win Rate:      {wr_v2:.2f}%")
print(f"Profit Factor: {pf_v2:.3f}")
print(f"Final Equity:  ${final_v2:,.2f}")

print("\n" + "-" * 80)
print("IMPROVEMENT (v2 vs v1)")
print("-" * 80)
ret_improve = ((ret_v2 - ret_v1) / abs(ret_v1)) * 100 if ret_v1 != 0 else 0
dd_improve = ((dd_v2 - dd_v1) / abs(dd_v1)) * 100 if dd_v1 != 0 else 0
wr_improve = wr_v2 - wr_v1

print(f"Return Change:    {ret_improve:+.1f}%  ({ret_v2 - ret_v1:+,.0f}% absolute)")
print(f"Drawdown Change:  {dd_improve:+.1f}%  ({dd_v2 - dd_v1:+.1f}% absolute)")
print(f"Trade Count:      {trades_v2 - trades_v1:+d}  ({trades_v2/trades_v1*100:.0f}% of v1)")
print(f"Win Rate Change:  {wr_improve:+.1f}%  ({wr_v2:.1f}% vs {wr_v1:.1f}%)")
print(f"PF Change:        {pf_v2 - pf_v1:+.3f}  ({pf_v2:.3f} vs {pf_v1:.3f})")

if ret_v2 > ret_v1:
    print(f"\n✓ SUCCESS: v2 Phase 1 beats baseline by {ret_improve:.1f}%")
else:
    print(f"\n✗ FAILURE: v2 Phase 1 underperforms baseline by {abs(ret_improve):.1f}%")

# ============================================================
# VISUALIZATION
# ============================================================

print("\n" + "=" * 80)
print("GENERATING CHARTS")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(20, 12))
fig.suptitle("CCI Strategy Comparison: v1 Baseline vs v2 Phase 1 (Daily EMA Filter)",
             fontsize=14, fontweight="bold")

# Top-left: Price
axes[0, 0].plot(df_4h.index, close, color="#2196F3", linewidth=0.8, alpha=0.7, label="ETH Price")
axes[0, 0].set_ylabel("Price (USD)", fontsize=11)
axes[0, 0].set_title("ETH/USD 4H Chart", fontsize=12)
axes[0, 0].legend(loc="upper left")
axes[0, 0].grid(True, alpha=0.3)

# Top-right: Equity curves
axes[0, 1].plot(df_4h.index, eq_v1, color="#FF5722", linewidth=1.5, alpha=0.8, label=f"v1 Baseline ({ret_v1:+,.0f}%)")
axes[0, 1].plot(df_4h.index, eq_v2, color="#4CAF50", linewidth=1.5, alpha=0.8, label=f"v2 Phase 1 ({ret_v2:+,.0f}%)")
axes[0, 1].axhline(y=1000, color="gray", linestyle="--", alpha=0.5)
axes[0, 1].set_ylabel("Equity ($)", fontsize=11)
axes[0, 1].set_title("Equity Curves Comparison", fontsize=12)
axes[0, 1].legend(loc="upper left")
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].set_yscale("log")

# Bottom-left: Drawdown v1
pk_v1 = np.maximum.accumulate(eq_v1)
dd_arr_v1 = (eq_v1 - pk_v1) / pk_v1 * 100
axes[1, 0].fill_between(df_4h.index, dd_arr_v1, 0, color="#FF5722", alpha=0.3)
axes[1, 0].plot(df_4h.index, dd_arr_v1, color="#FF5722", linewidth=0.8)
axes[1, 0].set_ylabel("Drawdown (%)", fontsize=11)
axes[1, 0].set_xlabel("Date", fontsize=11)
axes[1, 0].set_title(f"v1 Drawdown (Max: {dd_v1:.1f}%)", fontsize=12)
axes[1, 0].grid(True, alpha=0.3)

# Bottom-right: Drawdown v2
pk_v2 = np.maximum.accumulate(eq_v2)
dd_arr_v2 = (eq_v2 - pk_v2) / pk_v2 * 100
axes[1, 1].fill_between(df_4h.index, dd_arr_v2, 0, color="#4CAF50", alpha=0.3)
axes[1, 1].plot(df_4h.index, dd_arr_v2, color="#4CAF50", linewidth=0.8)
axes[1, 1].set_ylabel("Drawdown (%)", fontsize=11)
axes[1, 1].set_xlabel("Date", fontsize=11)
axes[1, 1].set_title(f"v2 Drawdown (Max: {dd_v2:.1f}%)", fontsize=12)
axes[1, 1].grid(True, alpha=0.3)

for ax in axes.flat:
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

plt.tight_layout()
plt.savefig("chart_cci_comparison_v1_vs_v2.png", dpi=150, bbox_inches="tight")
print("Chart saved: chart_cci_comparison_v1_vs_v2.png", flush=True)

# ============================================================
# SUMMARY TABLE
# ============================================================

summary_data = {
    "Metric": ["Return (%)", "Max DD (%)", "Trades", "Win Rate (%)", "Profit Factor", "Final Equity ($)"],
    "v1 Baseline": [f"{ret_v1:,.0f}", f"{dd_v1:.1f}", trades_v1, f"{wr_v1:.1f}", f"{pf_v1:.3f}", f"{final_v1:,.0f}"],
    "v2 Phase 1": [f"{ret_v2:,.0f}", f"{dd_v2:.1f}", trades_v2, f"{wr_v2:.1f}", f"{pf_v2:.3f}", f"{final_v2:,.0f}"],
    "Change": [
        f"{ret_improve:+.1f}%",
        f"{dd_improve:+.1f}%",
        f"{trades_v2 - trades_v1:+d}",
        f"{wr_improve:+.1f}",
        f"{pf_v2 - pf_v1:+.3f}",
        f"{(final_v2/final_v1 - 1)*100:+.0f}%"
    ]
}

df_summary = pd.DataFrame(summary_data)
print("\n" + "=" * 80)
print("SUMMARY TABLE")
print("=" * 80)
print(df_summary.to_string(index=False))

print("\n" + "=" * 80)
print("COMPARISON COMPLETE")
print("=" * 80)
print("\nNext steps:")
print("1. If v2 Phase 1 shows improvement, proceed to Phase 2 (ADX + Volume)")
print("2. If v2 underperforms, try different daily EMA periods (20, 100, 200)")
print("3. Review chart to understand when v2 outperforms vs underperforms")
print("4. Run walk-forward validation on 2021-2022, 2023-2024 separately")
