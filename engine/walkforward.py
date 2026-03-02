"""
Walk-forward validation helpers.

This module provides simple utilities for rolling train/test splits and
aggregate reporting for strategy robustness checks.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class WalkForwardWindow:
    train_start: int
    train_end: int
    test_start: int
    test_end: int


@dataclass
class WalkForwardResult:
    window: WalkForwardWindow
    best_params: Dict
    train_metrics: Dict
    test_metrics: Dict


def rolling_windows(n_rows: int, train_size: int, test_size: int, step_size: int = None) -> List[WalkForwardWindow]:
    """
    Create rolling train/test windows over bar indices.

    Example:
        [train][test]
            [train][test]
                [train][test]
    """
    if train_size <= 0 or test_size <= 0:
        raise ValueError("train_size and test_size must be > 0")

    if step_size is None:
        step_size = test_size
    if step_size <= 0:
        raise ValueError("step_size must be > 0")

    windows: List[WalkForwardWindow] = []
    start = 0
    while True:
        train_start = start
        train_end = train_start + train_size
        test_start = train_end
        test_end = test_start + test_size

        if test_end > n_rows:
            break

        windows.append(
            WalkForwardWindow(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        start += step_size

    return windows


def default_score(metrics: Dict) -> float:
    """Risk-adjusted score used to rank parameter sets."""
    ret = float(metrics.get("total_return", 0.0))
    dd = abs(float(metrics.get("max_drawdown", -100.0)))
    wr = float(metrics.get("win_rate", 0.0)) / 100.0
    pf = float(metrics.get("profit_factor", 0.0))
    trades = int(metrics.get("total_trades", 0))

    if trades < 5 or ret <= 0:
        return -999.0

    dd = max(dd, 5.0)
    return (ret / dd) * np.sqrt(max(wr, 0.01)) * np.log(max(pf, 1.01))


def summarize_results(results: Iterable[WalkForwardResult]) -> Dict:
    results = list(results)
    if not results:
        return {"windows": 0}

    test_returns = [float(r.test_metrics.get("total_return", 0.0)) for r in results]
    test_dd = [float(r.test_metrics.get("max_drawdown", 0.0)) for r in results]
    test_pf = [float(r.test_metrics.get("profit_factor", 0.0)) for r in results]
    test_wr = [float(r.test_metrics.get("win_rate", 0.0)) for r in results]

    return {
        "windows": len(results),
        "avg_test_return": float(np.mean(test_returns)),
        "median_test_return": float(np.median(test_returns)),
        "min_test_return": float(np.min(test_returns)),
        "max_test_return": float(np.max(test_returns)),
        "avg_test_drawdown": float(np.mean(test_dd)),
        "worst_test_drawdown": float(np.min(test_dd)),
        "avg_test_profit_factor": float(np.mean(test_pf)),
        "avg_test_win_rate": float(np.mean(test_wr)),
        "profitable_windows": int(sum(1 for x in test_returns if x > 0)),
    }


def format_window_result(index: pd.Index, result: WalkForwardResult) -> str:
    w = result.window
    t0 = index[w.train_start]
    t1 = index[w.train_end - 1]
    o0 = index[w.test_start]
    o1 = index[w.test_end - 1]

    tr = result.train_metrics
    te = result.test_metrics

    return (
        f"Train {t0} -> {t1} | Test {o0} -> {o1} | "
        f"Train ret {tr.get('total_return', 0):+.2f}% / DD {tr.get('max_drawdown', 0):.2f}% | "
        f"OOS ret {te.get('total_return', 0):+.2f}% / DD {te.get('max_drawdown', 0):.2f}%"
    )
