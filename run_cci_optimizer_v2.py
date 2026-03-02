"""
CCI Trend Reactor Optimizer V2 — Better metrics, wider grid, asymmetric thresholds.
Optimizes for RISK-ADJUSTED returns, not just raw return.
Scoring: return / max_drawdown * sqrt(win_rate) * log(profit_factor)
"""

import sys
import itertools
import time
import math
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

close = df["close"].values
high_arr = df["high"].values
low_arr = df["low"].values
n = len(close)

# ============================================================
# PRE-COMPUTE INDICATORS
# ============================================================
print("\nPre-computing indicators...")

cci_lens = [10, 14, 18, 20, 25, 30, 35, 40, 50]
atr_lens = [7, 10, 14, 20, 25]
trail_lens = [5, 8, 10, 15, 20, 25, 30, 40]

cci_cache = {}
for cl in cci_lens:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    sma = tp.rolling(window=cl).mean()
    mad = tp.rolling(window=cl).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    cci_cache[cl] = ((tp - sma) / (0.015 * mad)).values

atr_cache = {}
for al in atr_lens:
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr_cache[al] = tr.rolling(window=al).mean().values

ll_cache = {}
hh_cache = {}
for tl in trail_lens:
    ll_cache[tl] = df["low"].rolling(window=tl).min().values
    hh_cache[tl] = df["high"].rolling(window=tl).max().values

print(f"  CCI: {len(cci_cache)} variants, ATR: {len(atr_cache)}, Trail: {len(ll_cache)}")
print("Done!\n")

# ============================================================
# BACKTEST FUNCTION
# ============================================================

def fast_backtest(cci_vals, atr_vals, ll_vals, hh_vals,
                  upper, lower, atr_mult,
                  use_trail_exit=True, use_extreme_exit=False,
                  extreme_upper=200, extreme_lower=-200,
                  enable_longs=True, enable_shorts=True,
                  initial_capital=1000.0, comm_rate=0.0005, slip_rate=0.0001,
                  min_bars=52):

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

        # Stop loss
        if pos_side == 1 and not np.isnan(stop_loss) and lo <= stop_loss:
            exit_p = stop_loss * (1 - slip_rate)
            pnl = (exit_p - entry_price) * position
            capital += pnl - exit_p * position * comm_rate
            trades.append((1, pnl, "SL"))
            position = 0.0; pos_side = 0; stop_loss = np.nan
        elif pos_side == -1 and not np.isnan(stop_loss) and h >= stop_loss:
            exit_p = stop_loss * (1 + slip_rate)
            pnl = (entry_price - exit_p) * position
            capital += pnl - exit_p * position * comm_rate
            trades.append((-1, pnl, "SL"))
            position = 0.0; pos_side = 0; stop_loss = np.nan

        long_sig = pv <= upper and cv > upper
        short_sig = pv >= lower and cv < lower
        ext_bull = cv > extreme_upper
        ext_bear = cv < extreme_lower

        if pos_side == 1:
            do_exit = False
            if use_trail_exit and p < tr:
                do_exit = True; reason = "Trail"
            elif use_extreme_exit and ext_bull:
                do_exit = True; reason = "Ext"
            elif short_sig:
                do_exit = True; reason = "Opp"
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
                do_exit = True; reason = "Ext"
            elif long_sig:
                do_exit = True; reason = "Opp"
            if do_exit:
                exit_p = p * (1 + slip_rate)
                pnl = (entry_price - exit_p) * position
                capital += pnl - exit_p * position * comm_rate
                trades.append((-1, pnl, reason))
                position = 0.0; pos_side = 0; stop_loss = np.nan
            else:
                stop_loss = entry_price + atr_mult * av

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

    # Sharpe (4H bars, 6 per day, 365 days)
    eq_series = pd.Series(equity)
    rets = eq_series.pct_change().dropna()
    sharpe = (rets.mean() / rets.std() * np.sqrt(6 * 365)) if rets.std() > 0 else 0

    # Score: risk-adjusted (higher = better)
    # Penalize heavy drawdown, reward win rate + profit factor
    if dd > -5:
        dd_adj = -5  # avoid division by tiny dd
    else:
        dd_adj = dd
    score = (ret / abs(dd_adj)) * math.sqrt(max(wr, 1)) * math.log(max(pf, 1.01))

    return {
        "return": ret, "max_dd": dd, "trades": len(trades),
        "win_rate": wr, "profit_factor": pf, "final_equity": final,
        "long_pnl": long_pnl, "short_pnl": short_pnl,
        "sharpe": sharpe, "score": score,
        "equity": equity, "trade_list": trades,
    }


# ============================================================
# OPTIMIZATION — EXPANDED GRID
# ============================================================
print("=" * 60)
print("  RUNNING V2 OPTIMIZATION (wider grid, risk-adjusted)")
print("=" * 60)

# Asymmetric thresholds: upper and lower can differ
param_grid = {
    "cci_len":  [10, 14, 18, 20, 25, 30, 35, 40, 50],
    "upper":    [25, 50, 75, 100, 125, 150],
    "lower":    [-25, -50, -75, -100, -125, -150],
    "trail_len": [5, 8, 10, 15, 20, 25, 30, 40],
    "atr_len":  [7, 10, 14, 20, 25],
    "atr_mult": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
    "ext_exit": [False, True],
}

# Full grid is too large (~1.1M combos). Sample intelligently.
# First pass: coarse grid
coarse_grid = {
    "cci_len":  [14, 20, 25, 30, 40],
    "upper":    [25, 50, 75, 100, 150],
    "lower":    [-25, -50, -75, -100, -150],
    "trail_len": [5, 10, 15, 20, 30],
    "atr_len":  [7, 10, 14, 20],
    "atr_mult": [1.0, 1.5, 2.0, 3.0, 5.0],
    "ext_exit": [False],
}

keys = list(coarse_grid.keys())
vals = list(coarse_grid.values())
combos = list(itertools.product(*vals))
total = len(combos)
print(f"COARSE PASS: {total} combos x 3 modes = {total*3} backtests...\n")

res_both = []
res_long = []
res_short = []
start = time.time()

for idx, combo in enumerate(combos):
    p = dict(zip(keys, combo))
    min_b = max(p["cci_len"], p["trail_len"], p["atr_len"]) + 2

    cci_v = cci_cache[p["cci_len"]]
    atr_v = atr_cache[p["atr_len"]]
    ll_v = ll_cache[p["trail_len"]]
    hh_v = hh_cache[p["trail_len"]]

    base = {k: p[k] for k in keys}

    for el_flag, es_flag, store in [(True, True, res_both), (True, False, res_long), (False, True, res_short)]:
        r = fast_backtest(cci_v, atr_v, ll_v, hh_v,
                          upper=p["upper"], lower=p["lower"], atr_mult=p["atr_mult"],
                          use_extreme_exit=p["ext_exit"],
                          enable_longs=el_flag, enable_shorts=es_flag, min_bars=min_b)
        if r and r["trades"] >= 10:
            store.append({**base, "return": r["return"], "max_dd": r["max_dd"],
                          "trades": r["trades"], "win_rate": r["win_rate"],
                          "profit_factor": r["profit_factor"], "sharpe": r["sharpe"],
                          "score": r["score"], "final_equity": r["final_equity"]})

    if (idx + 1) % 200 == 0 or idx == total - 1:
        el2 = time.time() - start
        pct = (idx + 1) / total * 100
        rem = el2 / (idx + 1) * (total - idx - 1)
        print(f"  [{idx+1}/{total}] {pct:.0f}% — {el2:.0f}s — ~{rem:.0f}s left")

el_total = time.time() - start
print(f"\nCoarse pass done in {el_total:.0f}s")

# ============================================================
# FINE PASS: refine around best coarse results
# ============================================================
print("\n" + "=" * 60)
print("  FINE PASS — refining best parameters")
print("=" * 60)

def get_top_params(results, n=5):
    """Get top N unique parameter sets by score."""
    if not results:
        return []
    df_r = pd.DataFrame(results)
    df_r = df_r[df_r["max_dd"] > -70]  # filter extreme drawdowns
    df_s = df_r.sort_values("score", ascending=False).head(n)
    return df_s.to_dict("records")


def refine_around(base_params, results_store, el_flag, es_flag, label):
    """Generate fine grid around best params and test."""
    fine_combos = []
    for bp in base_params:
        cl = bp["cci_len"]
        up = bp["upper"]
        lo = bp["lower"]
        tl = bp["trail_len"]
        al = bp["atr_len"]
        am = bp["atr_mult"]

        # Nearby values for each parameter
        for cci_l in [x for x in [cl-3, cl-2, cl, cl+2, cl+3, cl+5] if x in cci_cache]:
            for u in [x for x in [up-15, up-10, up, up+10, up+15, up+25] if x > 0]:
                for l in [x for x in [lo-25, lo-15, lo, lo+15, lo+25] if x < 0]:
                    for t in [x for x in [tl-3, tl, tl+3, tl+5] if x in ll_cache]:
                        for a in [x for x in [al] if x in atr_cache]:  # keep ATR fixed
                            for m in [max(0.5, am-0.5), am-0.25, am, am+0.25, am+0.5]:
                                for ee in [False, True]:
                                    fine_combos.append((cci_l, u, l, t, a, m, ee))

    # Deduplicate
    fine_combos = list(set(fine_combos))
    print(f"  {label}: testing {len(fine_combos)} fine combos...")

    count = 0
    for (cl, u, l, t, a, m, ee) in fine_combos:
        if cl not in cci_cache or a not in atr_cache or t not in ll_cache:
            continue
        min_b = max(cl, t, a) + 2
        r = fast_backtest(cci_cache[cl], atr_cache[a], ll_cache[t], hh_cache[t],
                          upper=u, lower=l, atr_mult=m,
                          use_extreme_exit=ee,
                          enable_longs=el_flag, enable_shorts=es_flag, min_bars=min_b)
        if r and r["trades"] >= 10:
            results_store.append({
                "cci_len": cl, "upper": u, "lower": l,
                "trail_len": t, "atr_len": a, "atr_mult": m, "ext_exit": ee,
                "return": r["return"], "max_dd": r["max_dd"],
                "trades": r["trades"], "win_rate": r["win_rate"],
                "profit_factor": r["profit_factor"], "sharpe": r["sharpe"],
                "score": r["score"], "final_equity": r["final_equity"],
            })
        count += 1
    print(f"    Tested {count}, total results: {len(results_store)}")


top_both_params = get_top_params(res_both, 5)
top_long_params = get_top_params(res_long, 5)
top_short_params = get_top_params(res_short, 5)

refine_around(top_both_params, res_both, True, True, "BOTH")
refine_around(top_long_params, res_long, True, False, "LONG")
refine_around(top_short_params, res_short, False, True, "SHORT")

# ============================================================
# FINAL RESULTS — sorted by SCORE (risk-adjusted)
# ============================================================

def show_top(results, title, sort_by="score", n=15):
    if not results:
        print(f"\n{title}: No results."); return None
    df_r = pd.DataFrame(results)

    # Filter: decent drawdown, enough trades, positive return
    df_f = df_r[(df_r["max_dd"] > -60) & (df_r["trades"] >= 15) & (df_r["return"] > 0)]
    if len(df_f) < 5:
        df_f = df_r[(df_r["max_dd"] > -70) & (df_r["trades"] >= 10) & (df_r["return"] > 0)]
    if df_f.empty:
        df_f = df_r

    df_s = df_f.sort_values(sort_by, ascending=False).head(n)

    print(f"\n{'='*110}")
    print(f"  {title}  (sorted by {sort_by})")
    print(f"{'='*110}")
    cols = ["cci_len", "upper", "lower", "trail_len", "atr_len", "atr_mult",
            "ext_exit", "return", "max_dd", "trades", "win_rate", "profit_factor", "sharpe", "score"]
    print(df_s[cols].to_string(index=False, float_format="%.2f"))
    return df_s.iloc[0].to_dict()


print("\n" + "#" * 110)
print("#  FINAL RESULTS — RISK-ADJUSTED RANKING")
print("#" * 110)

best_both = show_top(res_both, "TOP 15 — BOTH LONG & SHORT")
best_long = show_top(res_long, "TOP 15 — LONG ONLY")
best_short = show_top(res_short, "TOP 15 — SHORT ONLY")

# Also show sorted by win_rate for comparison
show_top(res_both, "TOP 15 — BOTH L&S (by win_rate)", sort_by="win_rate")
show_top(res_long, "TOP 15 — LONG ONLY (by win_rate)", sort_by="win_rate")
show_top(res_short, "TOP 15 — SHORT ONLY (by win_rate)", sort_by="win_rate")

# Also by profit factor
show_top(res_both, "TOP 15 — BOTH L&S (by profit_factor)", sort_by="profit_factor")
show_top(res_long, "TOP 15 — LONG ONLY (by profit_factor)", sort_by="profit_factor")
show_top(res_short, "TOP 15 — SHORT ONLY (by profit_factor)", sort_by="profit_factor")


# ============================================================
# CHART BEST RESULTS
# ============================================================

def chart_best(bp, title, fname, el_flag, es_flag):
    if not bp: return
    cl = int(bp["cci_len"])
    al = int(bp["atr_len"])
    tl = int(bp["trail_len"])
    if cl not in cci_cache or al not in atr_cache or tl not in ll_cache:
        print(f"  Skipping chart for {title} — params not in cache")
        return
    min_b = max(cl, tl, al) + 2

    r = fast_backtest(cci_cache[cl], atr_cache[al], ll_cache[tl], hh_cache[tl],
                      upper=int(bp["upper"]), lower=int(bp["lower"]),
                      atr_mult=bp["atr_mult"], use_extreme_exit=bool(bp["ext_exit"]),
                      enable_longs=el_flag, enable_shorts=es_flag, min_bars=min_b)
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
    print(f"  Sharpe:        {r['sharpe']:.2f}")
    print(f"  Final Equity:  ${r['final_equity']:,.2f}")

    reasons = {}
    for t in r["trade_list"]:
        reasons[t[2]] = reasons.get(t[2], 0) + 1
    print(f"  Exit reasons:  {reasons}")

    # Avg win / avg loss
    wins = [t[1] for t in r["trade_list"] if t[1] > 0]
    losses = [t[1] for t in r["trade_list"] if t[1] < 0]
    if wins:
        print(f"  Avg Win:       ${np.mean(wins):,.2f}")
    if losses:
        print(f"  Avg Loss:      ${np.mean(losses):,.2f}")

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True,
                              gridspec_kw={"height_ratios": [2, 1, 1]})
    fig.suptitle(f"ETH/USD 4H — {title}\n"
                 f"Return: {r['return']:+.1f}% | DD: {r['max_dd']:.1f}% | "
                 f"Trades: {r['trades']} | WR: {r['win_rate']:.0f}% | "
                 f"PF: {r['profit_factor']:.2f} | Sharpe: {r['sharpe']:.2f}",
                 fontsize=11, fontweight="bold")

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


chart_best(best_both, "BOTH L&S (Risk-Adjusted)", "chart_v2_best_both.png", True, True)
chart_best(best_long, "LONG ONLY (Risk-Adjusted)", "chart_v2_best_long.png", True, False)
chart_best(best_short, "SHORT ONLY (Risk-Adjusted)", "chart_v2_best_short.png", False, True)

print("\n" + "=" * 60)
print("  V2 OPTIMIZATION COMPLETE!")
print("=" * 60)
