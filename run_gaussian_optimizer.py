"""
Gaussian Channel Strategy Optimizer — Multi-Phase Risk-Adjusted Optimization
=============================================================================
Optimizes parameters in 4 phases to avoid combinatorial explosion:
  Phase 1: Gaussian core (period, poles, tr_mult, lag mode) — no filters
  Phase 2: Best core + EMA filter variations
  Phase 3: Best from P2 + RSI filter variations
  Phase 4: Best from P3 + ATR SL/TP/Trail optimization

Scoring: risk-adjusted metric combining return, drawdown, win rate, profit factor.
Data: INDEX_ETHUSD 4H from 2018-01-01.
"""

import sys
import itertools
import time
import math
import csv
import pandas as pd
import numpy as np
sys.path.insert(0, ".")

from engine.data_loader import load_csv
from engine.backtester_v2 import BacktesterV2
from strategies.gaussian_channel import make_strategy

# ============================================================
# CONFIG
# ============================================================
INITIAL_CAPITAL = 100.0
COMMISSION_PCT = 0.045
SLIPPAGE_PCT = 0.01
MIN_TRADES = 15
MAX_DRAWDOWN_LIMIT = -60.0  # skip results worse than -60%
TOP_N = 5  # carry forward top N from each phase

# ============================================================
# LOAD DATA
# ============================================================
print("=" * 70)
print("  GAUSSIAN CHANNEL OPTIMIZER — ETHUSD 4H")
print("=" * 70)

df = load_csv("data/INDEX_ETHUSD, 240.csv", start="2018-01-01")

print(f"Loaded {len(df)} candles: {df.index[0]} -> {df.index[-1]}")
print()

# ============================================================
# SCORING FUNCTION
# ============================================================
def score_result(result):
    """Risk-adjusted score: higher is better."""
    ret = result.get("total_return", 0)
    dd = abs(result.get("max_drawdown", -100))
    wr = result.get("win_rate", 0) / 100.0
    pf = result.get("profit_factor", 0)
    trades = result.get("total_trades", 0)

    if trades < MIN_TRADES or dd == 0 or pf < 1.0:
        return -999
    if result.get("max_drawdown", -100) < MAX_DRAWDOWN_LIMIT:
        return -999

    return (ret / max(dd, 5)) * math.sqrt(max(wr, 0.01)) * math.log(max(pf, 1.01))


# ============================================================
# BACKTEST HELPER
# ============================================================
def run_single_backtest(params):
    """Run one backtest with given params. Returns result dict or None."""
    try:
        strat = make_strategy(**params)
        bt = BacktesterV2(
            df,
            initial_capital=INITIAL_CAPITAL,
            commission_pct=COMMISSION_PCT,
            slippage_pct=SLIPPAGE_PCT,
            history_window=512,
        )
        bt.run(strat, silent=True)

        if not bt.trades:
            return None

        # Compute metrics
        total_trades = len(bt.trades)
        winners = [t for t in bt.trades if t.pnl > 0]
        losers = [t for t in bt.trades if t.pnl <= 0]
        win_rate = len(winners) / total_trades * 100 if total_trades > 0 else 0

        equity = bt.equity_df["equity"]
        peak = equity.cummax()
        drawdown_pct = ((equity - peak) / peak * 100)
        max_dd = drawdown_pct.min()

        final_eq = equity.iloc[-1]
        total_return = (final_eq - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100

        loss_sum = sum(t.pnl for t in losers)
        win_sum = sum(t.pnl for t in winners)
        profit_factor = abs(win_sum / loss_sum) if loss_sum != 0 else float("inf")

        returns = equity.pct_change().dropna()
        sharpe = (returns.mean() / returns.std() * np.sqrt(365 * 6)) if returns.std() > 0 else 0.0

        result = {
            "total_return": total_return,
            "max_drawdown": max_dd,
            "total_trades": total_trades,
            "win_rate": win_rate,
            "profit_factor": min(profit_factor, 99.9),
            "sharpe": sharpe,
            "final_equity": final_eq,
        }
        result["score"] = score_result(result)
        return result

    except Exception as e:
        return None


def print_results_table(results, title):
    """Print a formatted results table."""
    print(f"\n{'=' * 90}")
    print(f"  {title}")
    print(f"{'=' * 90}")
    print(f"  {'#':>3}  {'Return%':>10}  {'MaxDD%':>8}  {'Trades':>7}  {'WinR%':>7}  {'PF':>6}  {'Sharpe':>7}  {'Score':>8}")
    print(f"  {'-'*3}  {'-'*10}  {'-'*8}  {'-'*7}  {'-'*7}  {'-'*6}  {'-'*7}  {'-'*8}")

    for idx, (params, result) in enumerate(results[:10]):
        r = result
        print(f"  {idx+1:>3}  {r['total_return']:>+10.1f}  {r['max_drawdown']:>8.1f}  "
              f"{r['total_trades']:>7}  {r['win_rate']:>7.1f}  {r['profit_factor']:>6.2f}  "
              f"{r['sharpe']:>7.2f}  {r['score']:>8.2f}")

    return results


# ============================================================
# PHASE 1: Gaussian Core Parameters (no filters)
# ============================================================
print("\n" + "=" * 70)
print("  PHASE 1: Optimizing Gaussian Core Parameters")
print("=" * 70)

phase1_grid = {
    "sampling_period": [72, 100, 120, 144, 180, 200, 250, 300, 400, 545],
    "poles": [2, 3, 4, 5],
    "tr_multiplier": [0.8, 1.0, 1.414, 2.0, 3.0, 4.0, 5.828],
    "reduced_lag": [True, False],
}

phase1_combos = list(itertools.product(
    phase1_grid["sampling_period"],
    phase1_grid["poles"],
    phase1_grid["tr_multiplier"],
    phase1_grid["reduced_lag"],
))

total_p1 = len(phase1_combos)
print(f"  Testing {total_p1} parameter combinations...")

phase1_results = []
start_time = time.time()

for idx, (period, poles, tr_mult, lag) in enumerate(phase1_combos):
    if (idx + 1) % 50 == 0 or idx == 0:
        elapsed = time.time() - start_time
        eta = (elapsed / max(idx, 1)) * (total_p1 - idx) / 60
        print(f"  [{idx+1}/{total_p1}] elapsed {elapsed:.0f}s, ETA ~{eta:.1f}min")

    params = {
        "sampling_period": period,
        "poles": poles,
        "tr_multiplier": tr_mult,
        "reduced_lag": lag,
        "fast_response": False,
        "use_ema_filter": False,
        "use_rsi_filter": False,
        "use_atr_stops": False,
        "use_trailing_stop": False,
    }

    result = run_single_backtest(params)
    if result and result["score"] > -900:
        phase1_results.append((params.copy(), result))

phase1_results.sort(key=lambda x: x[1]["score"], reverse=True)
print_results_table(phase1_results, "PHASE 1 RESULTS — Gaussian Core (Top 10)")

# Print best params for Phase 1
if phase1_results:
    best_p1 = phase1_results[0]
    print(f"\n  Best P1: period={best_p1[0]['sampling_period']}, poles={best_p1[0]['poles']}, "
          f"tr_mult={best_p1[0]['tr_multiplier']}, lag={best_p1[0]['reduced_lag']}")

# ============================================================
# PHASE 2: Add EMA Filter to Top N from Phase 1
# ============================================================
print("\n" + "=" * 70)
print("  PHASE 2: Adding EMA Trend Filter")
print("=" * 70)

ema_options = [
    {"use_ema_filter": False},
    {"use_ema_filter": True, "ema_length": 100},
    {"use_ema_filter": True, "ema_length": 150},
    {"use_ema_filter": True, "ema_length": 200},
    {"use_ema_filter": True, "ema_length": 250},
]

phase2_results = []
top_p1 = phase1_results[:TOP_N]
total_p2 = len(top_p1) * len(ema_options)
print(f"  Testing {total_p2} combinations (top {TOP_N} cores × {len(ema_options)} EMA options)...")

count = 0
for base_params, _ in top_p1:
    for ema_opt in ema_options:
        count += 1
        if count % 5 == 0:
            print(f"  [{count}/{total_p2}]")

        params = base_params.copy()
        params.update(ema_opt)

        result = run_single_backtest(params)
        if result and result["score"] > -900:
            phase2_results.append((params.copy(), result))

phase2_results.sort(key=lambda x: x[1]["score"], reverse=True)
print_results_table(phase2_results, "PHASE 2 RESULTS — With EMA Filter (Top 10)")

# ============================================================
# PHASE 3: Add RSI Filter to Top N from Phase 2
# ============================================================
print("\n" + "=" * 70)
print("  PHASE 3: Adding RSI Filter")
print("=" * 70)

rsi_options = [
    {"use_rsi_filter": False},
    {"use_rsi_filter": True, "rsi_length": 14, "rsi_ob": 70, "rsi_os": 30},
    {"use_rsi_filter": True, "rsi_length": 14, "rsi_ob": 75, "rsi_os": 25},
    {"use_rsi_filter": True, "rsi_length": 14, "rsi_ob": 65, "rsi_os": 35},
    {"use_rsi_filter": True, "rsi_length": 21, "rsi_ob": 70, "rsi_os": 30},
]

phase3_results = []
top_p2 = phase2_results[:TOP_N]
total_p3 = len(top_p2) * len(rsi_options)
print(f"  Testing {total_p3} combinations...")

count = 0
for base_params, _ in top_p2:
    for rsi_opt in rsi_options:
        count += 1
        params = base_params.copy()
        params.update(rsi_opt)

        result = run_single_backtest(params)
        if result and result["score"] > -900:
            phase3_results.append((params.copy(), result))

phase3_results.sort(key=lambda x: x[1]["score"], reverse=True)
print_results_table(phase3_results, "PHASE 3 RESULTS — With RSI Filter (Top 10)")

# ============================================================
# PHASE 4: Add ATR SL/TP/Trail to Top N from Phase 3
# ============================================================
print("\n" + "=" * 70)
print("  PHASE 4: Adding ATR Stop Loss / Take Profit / Trailing Stop")
print("=" * 70)

atr_options = [
    {"use_atr_stops": False, "use_trailing_stop": False},
    {"use_atr_stops": True, "atr_length": 14, "sl_mult": 2.0, "tp_mult": 4.0, "use_trailing_stop": False},
    {"use_atr_stops": True, "atr_length": 14, "sl_mult": 2.5, "tp_mult": 5.0, "use_trailing_stop": False},
    {"use_atr_stops": True, "atr_length": 14, "sl_mult": 3.0, "tp_mult": 5.0, "use_trailing_stop": False},
    {"use_atr_stops": True, "atr_length": 14, "sl_mult": 3.0, "tp_mult": 6.0, "use_trailing_stop": False},
    {"use_atr_stops": True, "atr_length": 14, "sl_mult": 2.0, "tp_mult": 4.0, "use_trailing_stop": True, "trail_mult": 2.5},
    {"use_atr_stops": True, "atr_length": 14, "sl_mult": 2.5, "tp_mult": 5.0, "use_trailing_stop": True, "trail_mult": 3.0},
    {"use_atr_stops": True, "atr_length": 14, "sl_mult": 3.0, "tp_mult": 6.0, "use_trailing_stop": True, "trail_mult": 3.0},
    {"use_atr_stops": False, "use_trailing_stop": True, "trail_mult": 2.5},
    {"use_atr_stops": False, "use_trailing_stop": True, "trail_mult": 3.0},
    {"use_atr_stops": False, "use_trailing_stop": True, "trail_mult": 4.0},
]

phase4_results = []
top_p3 = phase3_results[:TOP_N]
total_p4 = len(top_p3) * len(atr_options)
print(f"  Testing {total_p4} combinations...")

count = 0
for base_params, _ in top_p3:
    for atr_opt in atr_options:
        count += 1
        if count % 10 == 0:
            print(f"  [{count}/{total_p4}]")

        params = base_params.copy()
        params.update(atr_opt)

        result = run_single_backtest(params)
        if result and result["score"] > -900:
            phase4_results.append((params.copy(), result))

phase4_results.sort(key=lambda x: x[1]["score"], reverse=True)
print_results_table(phase4_results, "PHASE 4 RESULTS — Full Strategy (Top 10)")

# ============================================================
# FINAL BEST RESULT
# ============================================================
print("\n" + "=" * 70)
print("  🏆 BEST OVERALL PARAMETERS")
print("=" * 70)

if phase4_results:
    best_params, best_result = phase4_results[0]

    print(f"\n  --- Gaussian Channel ---")
    print(f"  Sampling Period:    {best_params.get('sampling_period', 144)}")
    print(f"  Poles:              {best_params.get('poles', 4)}")
    print(f"  TR Multiplier:      {best_params.get('tr_multiplier', 1.414)}")
    print(f"  Reduced Lag:        {best_params.get('reduced_lag', False)}")
    print(f"  Fast Response:      {best_params.get('fast_response', False)}")

    print(f"\n  --- EMA Filter ---")
    print(f"  Enabled:            {best_params.get('use_ema_filter', False)}")
    if best_params.get('use_ema_filter'):
        print(f"  EMA Length:         {best_params.get('ema_length', 200)}")

    print(f"\n  --- RSI Filter ---")
    print(f"  Enabled:            {best_params.get('use_rsi_filter', False)}")
    if best_params.get('use_rsi_filter'):
        print(f"  RSI Length:         {best_params.get('rsi_length', 14)}")
        print(f"  Overbought:        {best_params.get('rsi_ob', 70)}")
        print(f"  Oversold:          {best_params.get('rsi_os', 30)}")

    print(f"\n  --- ATR Stops ---")
    print(f"  SL/TP Enabled:      {best_params.get('use_atr_stops', False)}")
    if best_params.get('use_atr_stops'):
        print(f"  ATR Length:         {best_params.get('atr_length', 14)}")
        print(f"  SL Multiplier:     {best_params.get('sl_mult', 2.0)}")
        print(f"  TP Multiplier:     {best_params.get('tp_mult', 4.0)}")
    print(f"  Trailing Enabled:   {best_params.get('use_trailing_stop', False)}")
    if best_params.get('use_trailing_stop'):
        print(f"  Trail Multiplier:  {best_params.get('trail_mult', 2.5)}")

    print(f"\n  --- Performance ---")
    print(f"  Total Return:       {best_result['total_return']:+.1f}%")
    print(f"  Max Drawdown:       {best_result['max_drawdown']:.1f}%")
    print(f"  Total Trades:       {best_result['total_trades']}")
    print(f"  Win Rate:           {best_result['win_rate']:.1f}%")
    print(f"  Profit Factor:      {best_result['profit_factor']:.2f}")
    print(f"  Sharpe Ratio:       {best_result['sharpe']:.2f}")
    print(f"  Score:              {best_result['score']:.2f}")

    # Save all Phase 4 results to CSV
    csv_file = "gaussian_optimization_results.csv"
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["rank", "period", "poles", "tr_mult", "reduced_lag",
                  "ema_filter", "ema_len", "rsi_filter", "rsi_ob", "rsi_os",
                  "atr_stops", "sl_mult", "tp_mult", "trailing", "trail_mult",
                  "return_pct", "max_dd_pct", "trades", "win_rate", "pf", "sharpe", "score"]
        writer.writerow(header)

        for rank, (p, r) in enumerate(phase4_results, 1):
            writer.writerow([
                rank,
                p.get("sampling_period", ""), p.get("poles", ""), p.get("tr_multiplier", ""),
                p.get("reduced_lag", ""),
                p.get("use_ema_filter", ""), p.get("ema_length", ""),
                p.get("use_rsi_filter", ""), p.get("rsi_ob", ""), p.get("rsi_os", ""),
                p.get("use_atr_stops", ""), p.get("sl_mult", ""), p.get("tp_mult", ""),
                p.get("use_trailing_stop", ""), p.get("trail_mult", ""),
                f"{r['total_return']:.1f}", f"{r['max_drawdown']:.1f}",
                r["total_trades"], f"{r['win_rate']:.1f}",
                f"{r['profit_factor']:.2f}", f"{r['sharpe']:.2f}", f"{r['score']:.2f}",
            ])

    print(f"\n  Results saved to: {csv_file}")

else:
    print("  No valid results found!")

elapsed_total = time.time() - start_time
print(f"\n  Total optimization time: {elapsed_total:.0f}s ({elapsed_total/60:.1f} min)")
print("=" * 70)
