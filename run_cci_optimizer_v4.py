"""
CCI Trend Reactor Optimizer V4 — Fixed margin/leverage model
Matches TradingView: margin-based position sizing where risk is bounded.

TV model: with 20% margin, you control 5x your equity in position size.
  - Entry: position_value = equity * (100/margin_pct) = equity * 5
  - Stop loss: you lose (entry - stop) * position_units
  - The loss is deducted from equity, NOT from margin
  - You can lose MORE than your margin on a single trade if gap occurs
  - But stop loss limits loss to: atr_mult * atr / entry_price * leverage * equity
"""

import sys, itertools, time, math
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
print("Loading data...", flush=True)
df = load_csv("data/INDEX_ETHUSD, 240.csv", start="2018-01-01")
print(f"Loaded {len(df)} candles: {df.index[0]} -> {df.index[-1]}", flush=True)

close = df["close"].values.astype(np.float64)
high_arr = df["high"].values.astype(np.float64)
low_arr = df["low"].values.astype(np.float64)
n = len(close)

# ============================================================
# INDICATORS
# ============================================================
print("Pre-computing indicators...", flush=True)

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

cci_lens = [40, 60, 80, 100, 120, 130, 135, 140, 145, 150, 160, 180, 200]
atr_lens = [7, 10, 14, 20, 30]

cci_cache = {}
for cl in cci_lens:
    cci_cache[cl] = calc_cci_fast(high_arr, low_arr, close, cl)
    print(f"  CCI({cl})", flush=True)

atr_cache = {}
for al in atr_lens:
    atr_cache[al] = calc_atr_fast(high_arr, low_arr, close, al)
    print(f"  ATR({al})", flush=True)

ll_20 = np.full(n, np.nan)
hh_20 = np.full(n, np.nan)
for i in range(19, n):
    ll_20[i] = np.min(low_arr[i-19:i+1])
    hh_20[i] = np.max(high_arr[i-19:i+1])
print("Done!\n", flush=True)

# ============================================================
# NUMBA BACKTEST — Fixed margin model
# ============================================================

@njit
def backtest_core(close, high, low, cci_vals, atr_vals, ll_vals, hh_vals,
                  upper, lower, atr_mult,
                  use_opp_exit,
                  enable_longs, enable_shorts,
                  leverage, comm_rate, min_bars, nn):
    """
    Margin-based backtester matching TradingView behavior.
    Position size = equity * leverage / price
    Commission = % of position value
    Stop loss = entry +/- atr_mult * ATR (checked on bar high/low)
    """
    # Trend
    trend = np.full(nn, np.nan)
    ct = np.nan
    for j in range(1, nn):
        cv = cci_vals[j]
        pv = cci_vals[j - 1]
        if not np.isnan(cv) and not np.isnan(pv):
            if pv <= upper and cv > upper:
                ct = 1.0
            elif pv >= lower and cv < lower:
                ct = 0.0
        trend[j] = ct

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

        # Stop loss on bar high/low
        if pos_side == 1 and not np.isnan(stop_loss) and lo <= stop_loss:
            pnl = (stop_loss - entry_price) * position
            comm = abs(stop_loss * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan
            if equity <= 0:
                equity = 0.0
                for k in range(i, nn):
                    equity_arr[k] = 0.0
                break

        elif pos_side == -1 and not np.isnan(stop_loss) and h >= stop_loss:
            pnl = (entry_price - stop_loss) * position
            comm = abs(stop_loss * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan
            if equity <= 0:
                equity = 0.0
                for k in range(i, nn):
                    equity_arr[k] = 0.0
                break

        long_sig = pv <= upper and cv > upper
        short_sig = pv >= lower and cv < lower

        # Exits on opposite signal
        if pos_side == 1 and use_opp_exit and short_sig:
            pnl = (p - entry_price) * position
            comm = abs(p * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan

        elif pos_side == -1 and use_opp_exit and long_sig:
            pnl = (entry_price - p) * position
            comm = abs(p * position) * comm_rate
            equity += pnl - comm
            total_trades += 1
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan

        # Update stop loss each bar
        if pos_side == 1:
            stop_loss = entry_price - atr_mult * av
        elif pos_side == -1:
            stop_loss = entry_price + atr_mult * av

        # Entries
        if pos_side == 0 and equity > 0:
            if long_sig and enable_longs:
                entry_price = p
                position = (equity * leverage) / entry_price
                comm = abs(entry_price * position) * comm_rate
                equity -= comm
                pos_side = 1
                stop_loss = entry_price - atr_mult * av
            elif short_sig and enable_shorts:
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

    # Close open position
    if pos_side != 0 and equity > 0:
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


# Warmup
print("JIT warmup...", flush=True)
_ = backtest_core(close, high_arr, low_arr, cci_cache[140], atr_cache[14], ll_20, hh_20,
                  41.0, -50.0, 1.25, False, True, True, 5.0, 0.00045, 142, n)
print("Ready!\n", flush=True)

# ============================================================
# TV REFERENCE
# ============================================================
print("=" * 60, flush=True)
print("  YOUR TRADINGVIEW SETTINGS", flush=True)
print("=" * 60, flush=True)

ret, dd, trades, wr, pf, final, eq = backtest_core(
    close, high_arr, low_arr, cci_cache[140], atr_cache[14], ll_20, hh_20,
    41.0, -50.0, 1.25, False, True, True, 5.0, 0.00045, 142, n)

print(f"  Return:        {ret:+.2f}%", flush=True)
print(f"  Max Drawdown:  {dd:.2f}%", flush=True)
print(f"  Trades:        {trades}", flush=True)
print(f"  Win Rate:      {wr:.2f}%", flush=True)
print(f"  Profit Factor: {pf:.3f}", flush=True)
print(f"  Final Equity:  ${final:,.2f}", flush=True)

# ============================================================
# OPTIMIZATION
# ============================================================
print("\n" + "=" * 60, flush=True)
print("  OPTIMIZATION (Numba, fixed margin model)", flush=True)
print("=" * 60, flush=True)

param_grid = {
    "cci_len":  [80, 100, 120, 130, 135, 140, 145, 150, 160, 180, 200],
    "upper":    [25, 30, 35, 40, 45, 50, 60, 75, 100],
    "lower":    [-25, -30, -40, -50, -60, -75, -100],
    "atr_len":  [7, 10, 14, 20, 30],
    "atr_mult": [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
    "use_opp":  [False, True],
}

keys = list(param_grid.keys())
vals = list(param_grid.values())
combos = list(itertools.product(*vals))
total = len(combos)
print(f"Testing {total} combos x 3 modes\n", flush=True)

res_both = []
res_long = []
res_short = []
start = time.time()

for idx, combo in enumerate(combos):
    p = dict(zip(keys, combo))
    cl = p["cci_len"]; al = p["atr_len"]
    min_b = max(cl, al) + 2

    base = {"cci_len": cl, "upper": p["upper"], "lower": p["lower"],
            "atr_len": al, "atr_mult": p["atr_mult"], "opp_exit": p["use_opp"]}

    for el_f, es_f, store in [(True, True, res_both), (True, False, res_long), (False, True, res_short)]:
        ret, dd, trades, wr, pf, final, _ = backtest_core(
            close, high_arr, low_arr, cci_cache[cl], atr_cache[al], ll_20, hh_20,
            float(p["upper"]), float(p["lower"]), float(p["atr_mult"]),
            p["use_opp"], el_f, es_f, 5.0, 0.00045, min_b, n)

        if trades >= 10 and final > 0:
            dd_adj = min(dd, -5.0)
            score = (ret / abs(dd_adj)) * math.sqrt(max(wr, 1)) * math.log(max(pf, 1.01))
            store.append({**base, "return": ret, "max_dd": dd, "trades": trades,
                          "win_rate": wr, "profit_factor": pf, "score": score,
                          "final_equity": final})

    if (idx + 1) % 500 == 0 or idx == total - 1:
        el2 = time.time() - start
        pct = (idx + 1) / total * 100
        rem = el2 / (idx + 1) * (total - idx - 1)
        print(f"  [{idx+1}/{total}] {pct:.0f}% — {el2:.0f}s — ~{rem:.0f}s left", flush=True)

print(f"\nDone in {time.time()-start:.0f}s — {len(res_both)} both, {len(res_long)} long, {len(res_short)} short", flush=True)

# ============================================================
# RESULTS
# ============================================================

def show_top(results, title, sort_by="score", n=15):
    if not results:
        print(f"\n{title}: No results.", flush=True); return None
    df_r = pd.DataFrame(results)
    # Filter for tradeable results
    df_f = df_r[(df_r["trades"] >= 20) & (df_r["return"] > 100) & (df_r["max_dd"] > -50)]
    if len(df_f) < 5:
        df_f = df_r[(df_r["trades"] >= 15) & (df_r["return"] > 0) & (df_r["max_dd"] > -70)]
    if len(df_f) < 3:
        df_f = df_r[(df_r["return"] > 0)]
    if df_f.empty:
        df_f = df_r
    df_s = df_f.sort_values(sort_by, ascending=False).head(n)
    print(f"\n{'='*115}", flush=True)
    print(f"  {title}  (sorted by {sort_by})", flush=True)
    print(f"{'='*115}", flush=True)
    cols = ["cci_len", "upper", "lower", "atr_len", "atr_mult", "opp_exit",
            "return", "max_dd", "trades", "win_rate", "profit_factor", "score"]
    avail = [c for c in cols if c in df_s.columns]
    print(df_s[avail].to_string(index=False, float_format="%.2f"), flush=True)
    return df_s.iloc[0].to_dict()


print("\n" + "#" * 115, flush=True)
print("#  FINAL RESULTS", flush=True)
print("#" * 115, flush=True)

best_both = show_top(res_both, "BOTH L&S — SCORE")
best_long = show_top(res_long, "LONG ONLY — SCORE")
best_short = show_top(res_short, "SHORT ONLY — SCORE")

show_top(res_both, "BOTH L&S — RETURN", sort_by="return")
show_top(res_long, "LONG ONLY — RETURN", sort_by="return")
show_top(res_short, "SHORT ONLY — RETURN", sort_by="return")

show_top(res_both, "BOTH L&S — WIN RATE", sort_by="win_rate")
show_top(res_long, "LONG ONLY — WIN RATE", sort_by="win_rate")
show_top(res_short, "SHORT ONLY — WIN RATE", sort_by="win_rate")

show_top(res_both, "BOTH L&S — PROFIT FACTOR", sort_by="profit_factor")
show_top(res_long, "LONG ONLY — PROFIT FACTOR", sort_by="profit_factor")
show_top(res_short, "SHORT ONLY — PROFIT FACTOR", sort_by="profit_factor")


# ============================================================
# CHART
# ============================================================

def chart_best(bp, title, fname, el_f, es_f):
    if not bp: return
    cl = int(bp["cci_len"]); al = int(bp["atr_len"])
    if cl not in cci_cache or al not in atr_cache: return
    min_b = max(cl, al) + 2
    opp = bool(bp.get("opp_exit", False))

    ret, dd, trades, wr, pf, final, eq = backtest_core(
        close, high_arr, low_arr, cci_cache[cl], atr_cache[al], ll_20, hh_20,
        float(bp["upper"]), float(bp["lower"]), float(bp["atr_mult"]),
        opp, el_f, es_f, 5.0, 0.00045, min_b, n)

    print(f"\n{'='*65}", flush=True)
    print(f"  BEST {title}", flush=True)
    print(f"{'='*65}", flush=True)
    for k in ["cci_len","upper","lower","atr_len","atr_mult","opp_exit"]:
        if k in bp: print(f"  {k}: {bp[k]}", flush=True)
    print(f"  Return:        {ret:+.2f}%", flush=True)
    print(f"  Max Drawdown:  {dd:.2f}%", flush=True)
    print(f"  Trades:        {trades}", flush=True)
    print(f"  Win Rate:      {wr:.1f}%", flush=True)
    print(f"  Profit Factor: {pf:.3f}", flush=True)
    print(f"  Final Equity:  ${final:,.2f}", flush=True)

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True,
                              gridspec_kw={"height_ratios": [2, 1, 1]})
    fig.suptitle(f"ETH/USD 4H — {title}\n"
                 f"Return: {ret:+.1f}% | DD: {dd:.1f}% | Trades: {trades} | "
                 f"WR: {wr:.0f}% | PF: {pf:.2f}",
                 fontsize=11, fontweight="bold")
    axes[0].plot(df.index, close, color="#2196F3", linewidth=0.8, label="ETH")
    axes[0].set_ylabel("Price"); axes[0].legend(loc="upper left"); axes[0].grid(True, alpha=0.3)
    axes[1].plot(df.index, eq, color="#4CAF50", linewidth=1.2, label="Equity")
    axes[1].axhline(y=1000, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_ylabel("Equity ($)"); axes[1].legend(loc="upper left"); axes[1].grid(True, alpha=0.3)
    pk = np.maximum.accumulate(eq)
    dd_a = (eq - pk) / pk * 100
    axes[2].fill_between(df.index, dd_a, 0, color="red", alpha=0.3)
    axes[2].plot(df.index, dd_a, color="red", linewidth=0.6)
    axes[2].set_ylabel("Drawdown (%)"); axes[2].set_xlabel("Date"); axes[2].grid(True, alpha=0.3)
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=45); plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Chart saved to {fname}", flush=True)


chart_best(best_both, "BOTH L&S", "chart_v4_best_both.png", True, True)
chart_best(best_long, "LONG ONLY", "chart_v4_best_long.png", True, False)
chart_best(best_short, "SHORT ONLY", "chart_v4_best_short.png", False, True)

# TV ref
tv_bp = {"cci_len": 140, "upper": 41, "lower": -50, "atr_len": 14, "atr_mult": 1.25, "opp_exit": False}
chart_best(tv_bp, "YOUR TV SETTINGS", "chart_v4_tv_ref.png", True, True)

print("\n" + "=" * 60, flush=True)
print("  V4 COMPLETE!", flush=True)
print("=" * 60, flush=True)
