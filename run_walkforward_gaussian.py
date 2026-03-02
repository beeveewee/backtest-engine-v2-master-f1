"""
Walk-forward validation for Gaussian Channel strategy.

Usage:
  python run_walkforward_gaussian.py

This performs rolling train/test windows and selects best params on train,
then evaluates out-of-sample on test.
"""

import itertools
import math
import sys

import numpy as np

sys.path.insert(0, ".")

from engine.backtester_v2 import BacktesterV2
from engine.data_loader import load_csv
from engine.metrics import compute_metrics
from engine.walkforward import (
    WalkForwardResult,
    default_score,
    format_window_result,
    rolling_windows,
    summarize_results,
)
from strategies.gaussian_channel import make_strategy


def run_backtest(df, params):
    strat = make_strategy(**params)
    bt = BacktesterV2(
        df,
        initial_capital=100.0,
        commission_pct=0.045,
        slippage_pct=0.0,
        slippage_ticks=3,
        tick_size=0.01,
        history_window=512,
    )
    bt.run(strat, silent=True)
    return compute_metrics(bt)


def main():
    df = load_csv("data/INDEX_ETHUSD, 240.csv", start="2018-01-01")

    # ~1.8 years train, ~6 months test on 4h bars
    train_size = 4000
    test_size = 1000

    windows = rolling_windows(len(df), train_size=train_size, test_size=test_size, step_size=test_size)
    if not windows:
        raise RuntimeError("Not enough data for requested train/test sizes")

    param_grid = {
        "sampling_period": [100, 144, 200],
        "poles": [2, 4],
        "tr_multiplier": [1.0, 1.414, 2.0],
        "reduced_lag": [False, True],
        "fast_response": [False, True],
        "use_ema_filter": [False, True],
        "ema_length": [150, 200],
        "use_rsi_filter": [False, True],
        "rsi_length": [14],
        "rsi_ob": [70],
        "rsi_os": [30, 40],
        "use_atr_stops": [True],
        "atr_length": [14],
        "sl_mult": [2.0, 2.5],
        "tp_mult": [3.0, 4.0],
        "use_trailing_stop": [False, True],
        "trail_mult": [2.5, 3.0],
    }

    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]
    combos = [dict(zip(keys, c)) for c in itertools.product(*values)]

    # Filter invalid combos (EMA/RSI params should not vary when filters disabled)
    filtered = []
    for p in combos:
        if not p["use_ema_filter"] and p["ema_length"] != 150:
            continue
        if not p["use_rsi_filter"] and (p["rsi_os"] != 30):
            continue
        filtered.append(p)
    combos = filtered

    print(f"Loaded {len(df)} rows, windows={len(windows)}, grid={len(combos)}")

    results = []
    for idx, w in enumerate(windows, start=1):
        train_df = df.iloc[w.train_start:w.train_end].copy()
        test_df = df.iloc[w.test_start:w.test_end].copy()

        best_params = None
        best_train = None
        best_score = -999.0

        for params in combos:
            train_metrics = run_backtest(train_df, params)
            score = default_score(train_metrics)
            if score > best_score:
                best_score = score
                best_params = params
                best_train = train_metrics

        test_metrics = run_backtest(test_df, best_params)
        wf_result = WalkForwardResult(
            window=w,
            best_params=best_params,
            train_metrics=best_train,
            test_metrics=test_metrics,
        )
        results.append(wf_result)

        print(f"[{idx}/{len(windows)}] {format_window_result(df.index, wf_result)}")

    summary = summarize_results(results)
    print("\n=== WALK-FORWARD SUMMARY ===")
    print(f"windows: {summary['windows']}")
    print(f"avg_test_return: {summary['avg_test_return']:+.2f}%")
    print(f"median_test_return: {summary['median_test_return']:+.2f}%")
    print(f"min/max_test_return: {summary['min_test_return']:+.2f}% / {summary['max_test_return']:+.2f}%")
    print(f"avg_test_drawdown: {summary['avg_test_drawdown']:.2f}%")
    print(f"worst_test_drawdown: {summary['worst_test_drawdown']:.2f}%")
    print(f"avg_test_profit_factor: {summary['avg_test_profit_factor']:.3f}")
    print(f"avg_test_win_rate: {summary['avg_test_win_rate']:.2f}%")
    print(f"profitable_windows: {summary['profitable_windows']}/{summary['windows']}")


if __name__ == "__main__":
    main()
