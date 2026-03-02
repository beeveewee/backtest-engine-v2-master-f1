"""
CCI Trend Reactor Optimizer — Vectorized + Cached Indicators
Uses INDEX_ETHUSD 4H CSV data (from 2018-01-01).
"""

import sys
import itertools
import time
import pandas as pd
import numpy as np
sys.path.insert(0, ".")

from engine.data_loader import load_csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ============================================================
# LOAD DATA
# ============================================================
print("=" * 60)
print("  LOADING INDEX_ETHUSD 4H DATA (from 2018-01-01)")
print("=" * 60)

df = load_csv("data/INDEX_ETHUSD, 240.csv", start="2018-01-01")

print(f"Loaded {len(df)} candles: {df.index[0]} -> {df.index[-1]}")
print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")

close = df["close"].values
high_arr = df["high"].values
low_arr = df["low"].values
n = len(close)

# ============================================================
# PRE-COMPUTE ALL INDICATOR VARIANTS (cached)
# ============================================================
print("\nPre-computing indicators...")

cci_lens = [14, 20, 25, 30, 40]
atr_lens = [10, 14, 20]
trail_lens = [10, 15, 20, 30]

# CCI cache
cci_cache = {}
for cl in cci_lens:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    sma = tp.rolling(window=cl).mean()
    mad = tp.rolling(window=cl).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    cci_cache[cl] = ((tp - sma) / (0.015 * mad)).values
    print(f"  CCI({cl}) computed")

# ATR cache
atr_cache = {}
for al in atr_lens:
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr_cache[al] = tr.rolling(window=al).mean().values
    print(f"  ATR({al}) computed")

# Trail cache (lowest low / highest high)
ll_cache = {}
hh_cache = {}
for tl in trail_lens:
    ll_cache[tl] = df["low"].rolling(window=tl).min().values
    hh_cache[tl] = df["high"].rolling(window=tl).max().values
    print(f"  Trail({tl}) computed")

print("All indicators pre-computed!\n")

# ============================================================
# FAST BACKTEST FUNCTION (uses cached indicators)
# ============================================================

def fast_backtest(cci_vals, atr_vals, ll_vals, hh_vals,
                  upper, lower, atr_mult,
                  use_trail_exit=True, use_extreme_exit=False,
                  extreme_upper=200, extreme_lower=-200,
                  enable_longs=True, enable_shorts=True,
                  initial_capital=1000.0, comm_rate=0.0005, slip_rate=0.0001,
                  min_bars=42):
    """Ultra-fast backtest using pre-computed numpy arrays."""

    # Pre-compute trend
    trend = np.full(n, np.nan)
    ct = np.nan
    for j in range(1, n):
        cv = cci_vals[j]
        pv = cci_vals[j - 1]
        if not np.isnan(cv) and not np.isnan(pv):
            if pv <= upper < cv:
                ct = 1.0
            elif pv >= lower > cv:
                ct = 0.0
        trend[j] = ct

    # Trail line
    trail = np.where(trend == 1.0, ll_vals, np.where(trend == 0.0, hh_vals, np.nan))

    capital = initial_capital
    position = 0.0
    pos_side = 0
    entry_price = 0.0
    stop_loss = np.nan
    trades = []
    equity = np.full(n, initial_capital)

    for i in range(min_bars, n):
        cv = cci_vals[i]
        pv = cci_vals[i - 1]
        tr = trail[i]
        av = atr_vals[i]
        p = close[i]
        h = high_arr[i]
        lo = low_arr[i]

        if np.isnan(cv) or np.isnan(pv) or np.isnan(tr) or np.isnan(av):
            if pos_side == 1:
                equity[i] = capital + (p - entry_price) * position
            elif pos_side == -1:
                equity[i] = capital + (entry_price - p) * position
            else:
                equity[i] = capital
            continue

        # Stop loss check
        if pos_side == 1 and not np.isnan(stop_loss) and lo <= stop_loss:
            exit_p = stop_loss * (1 - slip_rate)
            pnl = (exit_p - entry_price) * position
            capital += pnl - exit_p * position * comm_rate
            trades.append((1, pnl, "ATR Stop"))
            position = 0.0; pos_side = 0; stop_loss = np.nan
        elif pos_side == -1 and not np.isnan(stop_loss) and h >= stop_loss:
            exit_p = stop_loss * (1 + slip_rate)
            pnl = (entry_price - exit_p) * position
            capital += pnl - exit_p * position * comm_rate
            trades.append((-1, pnl, "ATR Stop"))
            position = 0.0; pos_side = 0; stop_loss = np.nan

        long_sig = pv <= upper and cv > upper
        short_sig = pv >= lower and cv < lower
        ext_bull = cv > extreme_upper
        ext_bear = cv < extreme_lower

        # Exits
        if pos_side == 1:
            do_exit = False
            if use_trail_exit and p < tr:
                do_exit = True; reason = "Trail"
            elif use_extreme_exit and ext_bull:
                do_exit = True; reason = "ExtCCI"
            elif short_sig:
                do_exit = True; reason = "Opposite"
            if do_exit:
                exit_p = p * (1 - slip_rate)
                pnl = (exit_p - entry_price) * position
                capital += pnl - exit_p * position * comm_rate
                trades.append((1, pnl, reason))
                position = 0.0; pos_side = 0; stop_loss = np.nan
            else:
                stop_loss = entry_price - atr_mult * av

        elif pos_side == -1:
            do_exit = False
            if use_trail_exit and p > tr:
                do_exit = True; reason = "Trail"
            elif use_extreme_exit and ext_bear:
                do_exit = True; reason = "ExtCCI"
            elif long_sig:
                do_exit = True; reason = "Opposite"
            if do_exit:
                exit_p = p * (1 + slip_rate)
                pnl = (entry_price - exit_p) * position
                capital += pnl - exit_p * position * comm_rate
                trades.append((-1, pnl, reason))
                position = 0.0; pos_side = 0; stop_loss = np.nan
            else:
                stop_loss = entry_price + atr_mult * av

        # Entries
        if pos_side == 0:
            if long_sig and enable_longs:
                entry_price = p * (1 + slip_rate)
                position = capital / entry_price
                capital -= entry_price * position * comm_rate
                pos_side = 1
                stop_loss = entry_price - atr_mult * av
            elif short_sig and enable_shorts:
                entry_price = p * (1 - slip_rate)
                position = capital / entry_price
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
        p = close[-1]
        if pos_side == 1:
            pnl = (p * (1 - slip_rate) - entry_price) * position
        else:
            pnl = (entry_price - p * (1 + slip_rate)) * position
        capital += pnl - abs(p) * position * comm_rate
        trades.append((pos_side, pnl, "end"))
        equity[-1] = capital

    if not trades:
        return None

    pnls = [t[1] for t in trades]
    winners = [x for x in pnls if x > 0]
    losers = [x for x in pnls if x < 0]
    peak = np.maximum.accumulate(equity)
    dd = np.min((equity - peak) / peak * 100)
    final = equity[-1]
    ret = (final - initial_capital) / initial_capital * 100
    wr = len(winners) / len(trades) * 100
    pf = abs(sum(winners) / sum(losers)) if losers else 999
    long_pnl = sum(t[1] for t in trades if t[0] == 1)
    short_pnl = sum(t[1] for t in trades if t[0] == -1)

    return {
        "return": ret, "max_dd": dd, "trades": len(trades),
        "win_rate": wr, "profit_factor": pf, "final_equity": final,
        "long_pnl": long_pnl, "short_pnl": short_pnl,
        "equity": equity, "trade_list": trades,
    }


# ============================================================
# BASELINE
# ============================================================
print("=" * 60)
print("  BASELINE — Pine Script Defaults")
print("=" * 60)

bl = fast_backtest(cci_cache[25], atr_cache[14], ll_cache[20], hh_cache[20],
                   upper=50, lower=-50, atr_mult=2.5)
if bl:
    print(f"  Return:        {bl['return']:+.2f}%")
    print(f"  Max Drawdown:  {bl['max_dd']:.2f}%")
    print(f"  Trades:        {bl['trades']}")
    print(f"  Win Rate:      {bl['win_rate']:.1f}%")
    print(f"  Profit Factor: {bl['profit_factor']:.2f}")
    print(f"  Long PnL:      ${bl['long_pnl']:+,.2f}")
    print(f"  Short PnL:     ${bl['short_pnl']:+,.2f}")

# ============================================================
# OPTIMIZATION
# ============================================================
print("\n" + "=" * 60)
print("  RUNNING PARAMETER OPTIMIZATION...")
print("=" * 60)

param_grid = {
    "cci_len":  [14, 20, 25, 30, 40],
    "upper":    [30, 50, 75, 100],
    "trail_len": [10, 15, 20, 30],
    "atr_len":  [10, 14, 20],
    "atr_mult": [1.5, 2.0, 2.5, 3.0, 3.5],
    "ext_exit": [False, True],
}

keys = list(param_grid.keys())
vals = list(param_grid.values())
combos = list(itertools.product(*vals))
total = len(combos)
print(f"Testing {total} combos x 3 modes = {total*3} backtests...\n")

res_both = []
res_long = []
res_short = []
start = time.time()

for idx, combo in enumerate(combos):
    p = dict(zip(keys, combo))
    lower_val = -p["upper"]
    min_b = max(p["cci_len"], p["trail_len"], p["atr_len"]) + 2

    cci_v = cci_cache[p["cci_len"]]
    atr_v = atr_cache[p["atr_len"]]
    ll_v = ll_cache[p["trail_len"]]
    hh_v = hh_cache[p["trail_len"]]

    base = {"cci_len": p["cci_len"], "upper": p["upper"], "lower": lower_val,
            "trail_len": p["trail_len"], "atr_len": p["atr_len"],
            "atr_mult": p["atr_mult"], "ext_exit": p["ext_exit"]}

    for el, es, store in [(True, True, res_both), (True, False, res_long), (False, True, res_short)]:
        r = fast_backtest(cci_v, atr_v, ll_v, hh_v,
                          upper=p["upper"], lower=lower_val, atr_mult=p["atr_mult"],
                          use_extreme_exit=p["ext_exit"],
                          enable_longs=el, enable_shorts=es, min_bars=min_b)
        if r:
            store.append({**base, "return": r["return"], "max_dd": r["max_dd"],
                          "trades": r["trades"], "win_rate": r["win_rate"],
                          "profit_factor": r["profit_factor"], "final_equity": r["final_equity"]})

    if (idx + 1) % 100 == 0 or idx == total - 1:
        el = time.time() - start
        pct = (idx + 1) / total * 100
        rem = el / (idx + 1) * (total - idx - 1)
        print(f"  [{idx+1}/{total}] {pct:.0f}% — {el:.0f}s elapsed — ~{rem:.0f}s remaining")

el = time.time() - start
print(f"\nDone in {el:.0f}s — {len(res_both)} both, {len(res_long)} long, {len(res_short)} short")

# ============================================================
# TOP 10 RESULTS
# ============================================================

def show_top(results, title, n=10):
    if not results:
        print(f"\n{title}: No results."); return None
    df_r = pd.DataFrame(results)
    df_f = df_r[(df_r["trades"] >= 10) & (df_r["max_dd"] > -80)]
    if df_f.empty: df_f = df_r[df_r["trades"] >= 5]
    if df_f.empty: df_f = df_r
    df_s = df_f.sort_values("return", ascending=False).head(n)
    print(f"\n{'='*90}")
    print(f"  {title}")
    print(f"{'='*90}")
    cols = ["cci_len", "upper", "lower", "trail_len", "atr_len", "atr_mult",
            "ext_exit", "return", "max_dd", "trades", "win_rate", "profit_factor"]
    print(df_s[cols].to_string(index=False, float_format="%.2f"))
    return df_s.iloc[0].to_dict()


best_both = show_top(res_both, "TOP 10 — BOTH LONG & SHORT")
best_long = show_top(res_long, "TOP 10 — LONG ONLY")
best_short = show_top(res_short, "TOP 10 — SHORT ONLY")

# ============================================================
# CHART BEST RESULTS
# ============================================================

def chart_best(bp, title, fname, el, es):
    if not bp: return
    cci_v = cci_cache[int(bp["cci_len"])]
    atr_v = atr_cache[int(bp["atr_len"])]
    ll_v = ll_cache[int(bp["trail_len"])]
    hh_v = hh_cache[int(bp["trail_len"])]
    min_b = max(int(bp["cci_len"]), int(bp["trail_len"]), int(bp["atr_len"])) + 2

    r = fast_backtest(cci_v, atr_v, ll_v, hh_v,
                      upper=int(bp["upper"]), lower=int(bp["lower"]),
                      atr_mult=bp["atr_mult"], use_extreme_exit=bool(bp["ext_exit"]),
                      enable_longs=el, enable_shorts=es, min_bars=min_b)
    if not r: return

    print(f"\n{'='*60}")
    print(f"  BEST {title}")
    print(f"{'='*60}")
    for k in ["cci_len","upper","lower","trail_len","atr_len","atr_mult","ext_exit"]:
        print(f"  {k}: {bp[k]}")
    print(f"  Return:        {r['return']:+.2f}%")
    print(f"  Max Drawdown:  {r['max_dd']:.2f}%")
    print(f"  Trades:        {r['trades']}")
    print(f"  Win Rate:      {r['win_rate']:.1f}%")
    print(f"  Profit Factor: {r['profit_factor']:.2f}")
    print(f"  Final Equity:  ${r['final_equity']:,.2f}")

    # Exit reasons
    reasons = {}
    for t in r["trade_list"]:
        reasons[t[2]] = reasons.get(t[2], 0) + 1
    print(f"  Exit reasons:  {reasons}")

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True,
                              gridspec_kw={"height_ratios": [2, 1, 1]})
    fig.suptitle(f"ETH/USD 4H — {title}\nReturn: {r['return']:+.1f}% | DD: {r['max_dd']:.1f}% | "
                 f"Trades: {r['trades']} | WR: {r['win_rate']:.0f}% | PF: {r['profit_factor']:.2f}",
                 fontsize=12, fontweight="bold")

    axes[0].plot(df.index, close, color="#2196F3", linewidth=0.8, label="ETH Price")
    axes[0].set_ylabel("Price (USD)"); axes[0].legend(loc="upper left"); axes[0].grid(True, alpha=0.3)

    axes[1].plot(df.index, r["equity"], color="#4CAF50", linewidth=1.2, label="Equity")
    axes[1].axhline(y=1000, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_ylabel("Equity ($)"); axes[1].legend(loc="upper left"); axes[1].grid(True, alpha=0.3)

    pk = np.maximum.accumulate(r["equity"])
    dd = (r["equity"] - pk) / pk * 100
    axes[2].fill_between(df.index, dd, 0, color="red", alpha=0.3)
    axes[2].plot(df.index, dd, color="red", linewidth=0.6)
    axes[2].set_ylabel("Drawdown (%)"); axes[2].set_xlabel("Date"); axes[2].grid(True, alpha=0.3)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))

    plt.xticks(rotation=45); plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Chart saved to {fname}")


chart_best(best_both, "BOTH LONG & SHORT", "chart_best_both.png", True, True)
chart_best(best_long, "LONG ONLY", "chart_best_long.png", True, False)
chart_best(best_short, "SHORT ONLY", "chart_best_short.png", False, True)

print("\n" + "=" * 60)
print("  ALL DONE!")
print("=" * 60)
