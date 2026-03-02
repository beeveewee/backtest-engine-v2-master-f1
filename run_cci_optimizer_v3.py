"""
CCI Trend Reactor Optimizer V3 — Numba-accelerated
Matches TradingView: 5x leverage, 0.045% commission, ATR stop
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
# FAST INDICATOR COMPUTATION
# ============================================================
print("Pre-computing indicators...", flush=True)

def calc_cci_fast(high, low, close, period):
    n = len(close)
    tp = (high + low + close) / 3.0
    cci_out = np.full(n, np.nan)
    for i in range(period - 1, n):
        chunk = tp[i - period + 1:i + 1]
        mean_tp = np.mean(chunk)
        mad = np.mean(np.abs(chunk - mean_tp))
        if mad > 0:
            cci_out[i] = (tp[i] - mean_tp) / (0.015 * mad)
    return cci_out

def calc_atr_fast(high, low, close, period):
    n = len(close)
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
    atr_out = np.full(n, np.nan)
    for i in range(period - 1, n):
        atr_out[i] = np.mean(tr[i - period + 1:i + 1])
    return atr_out

def calc_lowest(low, period):
    n = len(low)
    out = np.full(n, np.nan)
    for i in range(period - 1, n):
        out[i] = np.min(low[i - period + 1:i + 1])
    return out

def calc_highest(high, period):
    n = len(high)
    out = np.full(n, np.nan)
    for i in range(period - 1, n):
        out[i] = np.max(high[i - period + 1:i + 1])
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

ll_20 = calc_lowest(low_arr, 20)
hh_20 = calc_highest(high_arr, 20)
print("Done!\n", flush=True)

# ============================================================
# NUMBA-COMPILED BACKTEST
# ============================================================

@njit
def backtest_core(close, high, low, cci_vals, atr_vals, ll_vals, hh_vals,
                  upper, lower, atr_mult,
                  use_opp_exit,
                  enable_longs, enable_shorts,
                  leverage, comm_rate, slip_rate, min_bars, n):

    # Trend
    trend = np.full(n, np.nan)
    ct = np.nan
    for j in range(1, n):
        cv = cci_vals[j]
        pv = cci_vals[j - 1]
        if not np.isnan(cv) and not np.isnan(pv):
            if pv <= upper and cv > upper:
                ct = 1.0
            elif pv >= lower and cv < lower:
                ct = 0.0
        trend[j] = ct

    capital = 1000.0
    position = 0.0
    pos_side = 0  # 0=flat, 1=long, -1=short
    entry_price = 0.0
    stop_loss = np.nan
    equity = np.full(n, 1000.0)

    total_trades = 0
    total_wins = 0
    total_pnl = 0.0
    win_pnl = 0.0
    loss_pnl = 0.0
    long_pnl = 0.0
    short_pnl = 0.0

    for i in range(min_bars, n):
        cv = cci_vals[i]
        pv = cci_vals[i - 1]
        av = atr_vals[i]
        p = close[i]
        h = high[i]
        lo = low[i]

        if np.isnan(cv) or np.isnan(pv) or np.isnan(av):
            if pos_side == 1:
                equity[i] = capital + (p - entry_price) * position
            elif pos_side == -1:
                equity[i] = capital + (entry_price - p) * position
            else:
                equity[i] = capital
            continue

        # Stop loss
        if pos_side == 1 and not np.isnan(stop_loss) and lo <= stop_loss:
            exit_p = stop_loss * (1.0 - slip_rate)
            pnl = (exit_p - entry_price) * position
            capital += pnl - exit_p * position * comm_rate
            total_trades += 1; total_pnl += pnl
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            long_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan
        elif pos_side == -1 and not np.isnan(stop_loss) and h >= stop_loss:
            exit_p = stop_loss * (1.0 + slip_rate)
            pnl = (entry_price - exit_p) * position
            capital += pnl - exit_p * position * comm_rate
            total_trades += 1; total_pnl += pnl
            if pnl > 0: total_wins += 1; win_pnl += pnl
            else: loss_pnl += pnl
            short_pnl += pnl
            position = 0.0; pos_side = 0; stop_loss = np.nan

        long_sig = pv <= upper and cv > upper
        short_sig = pv >= lower and cv < lower

        # Exits
        if pos_side == 1:
            do_exit = False
            if use_opp_exit and short_sig:
                do_exit = True
            if do_exit:
                exit_p = p * (1.0 - slip_rate)
                pnl = (exit_p - entry_price) * position
                capital += pnl - exit_p * position * comm_rate
                total_trades += 1; total_pnl += pnl
                if pnl > 0: total_wins += 1; win_pnl += pnl
                else: loss_pnl += pnl
                long_pnl += pnl
                position = 0.0; pos_side = 0; stop_loss = np.nan
            else:
                stop_loss = entry_price - atr_mult * av

        elif pos_side == -1:
            do_exit = False
            if use_opp_exit and long_sig:
                do_exit = True
            if do_exit:
                exit_p = p * (1.0 + slip_rate)
                pnl = (entry_price - exit_p) * position
                capital += pnl - exit_p * position * comm_rate
                total_trades += 1; total_pnl += pnl
                if pnl > 0: total_wins += 1; win_pnl += pnl
                else: loss_pnl += pnl
                short_pnl += pnl
                position = 0.0; pos_side = 0; stop_loss = np.nan
            else:
                stop_loss = entry_price + atr_mult * av

        # Entries
        if pos_side == 0:
            if long_sig and enable_longs:
                entry_price = p * (1.0 + slip_rate)
                position = (capital * leverage) / entry_price
                capital -= entry_price * position * comm_rate
                pos_side = 1
                stop_loss = entry_price - atr_mult * av
            elif short_sig and enable_shorts:
                entry_price = p * (1.0 - slip_rate)
                position = (capital * leverage) / entry_price
                capital -= entry_price * position * comm_rate
                pos_side = -1
                stop_loss = entry_price + atr_mult * av

        if pos_side == 1:
            equity[i] = capital + (p - entry_price) * position
        elif pos_side == -1:
            equity[i] = capital + (entry_price - p) * position
        else:
            equity[i] = capital

    # Close open
    if pos_side != 0:
        p = close[n - 1]
        if pos_side == 1:
            pnl = (p * (1.0 - slip_rate) - entry_price) * position
            long_pnl += pnl
        else:
            pnl = (entry_price - p * (1.0 + slip_rate)) * position
            short_pnl += pnl
        capital += pnl - abs(p) * position * comm_rate
        total_trades += 1; total_pnl += pnl
        if pnl > 0: total_wins += 1; win_pnl += pnl
        else: loss_pnl += pnl
        equity[n - 1] = capital

    # Metrics
    peak = np.empty(n)
    peak[0] = equity[0]
    for i in range(1, n):
        peak[i] = max(peak[i-1], equity[i])
    max_dd = 0.0
    for i in range(n):
        if peak[i] > 0:
            dd = (equity[i] - peak[i]) / peak[i] * 100.0
            if dd < max_dd:
                max_dd = dd

    final = equity[n - 1]
    ret = (final - 1000.0) / 1000.0 * 100.0
    wr = total_wins / total_trades * 100.0 if total_trades > 0 else 0.0
    pf = abs(win_pnl / loss_pnl) if loss_pnl < 0 else 999.0

    return ret, max_dd, total_trades, wr, pf, final, long_pnl, short_pnl, equity


# Warmup numba
print("Warming up JIT compiler...", flush=True)
_ = backtest_core(close, high_arr, low_arr, cci_cache[140], atr_cache[14], ll_20, hh_20,
                  41.0, -50.0, 1.25, False, True, True, 5.0, 0.00045, 0.0001, 142, n)
print("JIT ready!\n", flush=True)

# ============================================================
# REPLICATE TV RESULT
# ============================================================
print("=" * 60, flush=True)
print("  YOUR TRADINGVIEW SETTINGS (reference)", flush=True)
print("=" * 60, flush=True)

ret, dd, trades, wr, pf, final, lp, sp, eq = backtest_core(
    close, high_arr, low_arr, cci_cache[140], atr_cache[14], ll_20, hh_20,
    41.0, -50.0, 1.25, False, True, True, 5.0, 0.00045, 0.0001, 142, n)

print(f"  Return:         {ret:+.2f}%", flush=True)
print(f"  Max Drawdown:   {dd:.2f}%", flush=True)
print(f"  Trades:         {trades}", flush=True)
print(f"  Win Rate:       {wr:.2f}%", flush=True)
print(f"  Profit Factor:  {pf:.3f}", flush=True)
print(f"  Long PnL:       ${lp:+,.2f}", flush=True)
print(f"  Short PnL:      ${sp:+,.2f}", flush=True)
print(f"  Final Equity:   ${final:,.2f}", flush=True)

# ============================================================
# OPTIMIZATION
# ============================================================
print("\n" + "=" * 60, flush=True)
print("  RUNNING OPTIMIZATION (Numba-accelerated)", flush=True)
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
print(f"Testing {total} combos x 3 modes = {total * 3} backtests\n", flush=True)

res_both = []
res_long = []
res_short = []
start = time.time()

for idx, combo in enumerate(combos):
    p = dict(zip(keys, combo))
    cl = p["cci_len"]
    al = p["atr_len"]
    min_b = max(cl, al) + 2

    cci_v = cci_cache[cl]
    atr_v = atr_cache[al]
    upper = float(p["upper"])
    lower = float(p["lower"])
    am = float(p["atr_mult"])
    opp = p["use_opp"]

    base = {"cci_len": cl, "upper": p["upper"], "lower": p["lower"],
            "atr_len": al, "atr_mult": am, "opp_exit": opp}

    for el_f, es_f, store in [(True, True, res_both), (True, False, res_long), (False, True, res_short)]:
        ret, dd, trades, wr, pf, final, lp, sp, _ = backtest_core(
            close, high_arr, low_arr, cci_v, atr_v, ll_20, hh_20,
            upper, lower, am, opp, el_f, es_f, 5.0, 0.00045, 0.0001, min_b, n)

        if trades >= 10 and ret > -90:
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

el_t = time.time() - start
print(f"\nDone in {el_t:.0f}s — {len(res_both)} both, {len(res_long)} long, {len(res_short)} short", flush=True)

# ============================================================
# RESULTS
# ============================================================

def show_top(results, title, sort_by="score", n=15):
    if not results:
        print(f"\n{title}: No results.", flush=True); return None
    df_r = pd.DataFrame(results)
    df_f = df_r[(df_r["trades"] >= 15) & (df_r["return"] > 0) & (df_r["max_dd"] > -60)]
    if len(df_f) < 5:
        df_f = df_r[(df_r["trades"] >= 10) & (df_r["return"] > 0)]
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

show_top(res_both, "BOTH L&S — RAW RETURN", sort_by="return")
show_top(res_long, "LONG ONLY — RAW RETURN", sort_by="return")
show_top(res_short, "SHORT ONLY — RAW RETURN", sort_by="return")

show_top(res_both, "BOTH L&S — PROFIT FACTOR", sort_by="profit_factor")
show_top(res_long, "LONG ONLY — PROFIT FACTOR", sort_by="profit_factor")
show_top(res_short, "SHORT ONLY — PROFIT FACTOR", sort_by="profit_factor")

show_top(res_both, "BOTH L&S — WIN RATE", sort_by="win_rate")
show_top(res_long, "LONG ONLY — WIN RATE", sort_by="win_rate")
show_top(res_short, "SHORT ONLY — WIN RATE", sort_by="win_rate")

# ============================================================
# CHART TOP RESULTS
# ============================================================

def chart_best(bp, title, fname, el_f, es_f):
    if not bp: return
    cl = int(bp["cci_len"]); al = int(bp["atr_len"])
    if cl not in cci_cache or al not in atr_cache: return
    min_b = max(cl, al) + 2
    opp = bool(bp.get("opp_exit", False))

    ret, dd, trades, wr, pf, final, lp, sp, eq = backtest_core(
        close, high_arr, low_arr, cci_cache[cl], atr_cache[al], ll_20, hh_20,
        float(bp["upper"]), float(bp["lower"]), float(bp["atr_mult"]),
        opp, el_f, es_f, 5.0, 0.00045, 0.0001, min_b, n)

    print(f"\n{'='*65}", flush=True)
    print(f"  BEST {title}", flush=True)
    print(f"{'='*65}", flush=True)
    for k in ["cci_len","upper","lower","atr_len","atr_mult","opp_exit"]:
        if k in bp: print(f"  {k}: {bp[k]}", flush=True)
    print(f"  Return:         {ret:+.2f}%", flush=True)
    print(f"  Max Drawdown:   {dd:.2f}%", flush=True)
    print(f"  Trades:         {trades}", flush=True)
    print(f"  Win Rate:       {wr:.1f}%", flush=True)
    print(f"  Profit Factor:  {pf:.3f}", flush=True)
    print(f"  Final Equity:   ${final:,.2f}", flush=True)
    print(f"  Long PnL:       ${lp:+,.2f}", flush=True)
    print(f"  Short PnL:      ${sp:+,.2f}", flush=True)

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True,
                              gridspec_kw={"height_ratios": [2, 1, 1]})
    fig.suptitle(f"ETH/USD 4H — {title}\n"
                 f"Return: {ret:+.1f}% | DD: {dd:.1f}% | "
                 f"Trades: {trades} | WR: {wr:.0f}% | PF: {pf:.2f}",
                 fontsize=11, fontweight="bold")

    axes[0].plot(df.index, close, color="#2196F3", linewidth=0.8, label="ETH Price")
    axes[0].set_ylabel("Price (USD)"); axes[0].legend(loc="upper left"); axes[0].grid(True, alpha=0.3)
    axes[1].plot(df.index, eq, color="#4CAF50", linewidth=1.2, label="Equity")
    axes[1].axhline(y=1000, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_ylabel("Equity ($)"); axes[1].legend(loc="upper left"); axes[1].grid(True, alpha=0.3)
    pk = np.maximum.accumulate(eq)
    dd_arr = (eq - pk) / pk * 100
    axes[2].fill_between(df.index, dd_arr, 0, color="red", alpha=0.3)
    axes[2].plot(df.index, dd_arr, color="red", linewidth=0.6)
    axes[2].set_ylabel("Drawdown (%)"); axes[2].set_xlabel("Date"); axes[2].grid(True, alpha=0.3)
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=45); plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Chart saved to {fname}", flush=True)


chart_best(best_both, "BOTH L&S (Score)", "chart_v3_best_both.png", True, True)
chart_best(best_long, "LONG ONLY (Score)", "chart_v3_best_long.png", True, False)
chart_best(best_short, "SHORT ONLY (Score)", "chart_v3_best_short.png", False, True)

# TV reference chart
tv_bp = {"cci_len": 140, "upper": 41, "lower": -50, "atr_len": 14, "atr_mult": 1.25, "opp_exit": False}
chart_best(tv_bp, "YOUR TV SETTINGS", "chart_v3_tv_ref.png", True, True)

print("\n" + "=" * 60, flush=True)
print("  V3 OPTIMIZATION COMPLETE!", flush=True)
print("=" * 60, flush=True)
