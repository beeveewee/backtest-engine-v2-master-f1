"""
Shared metrics computation for backtest results.

Used by optimizer and walk-forward scripts to extract standardized metrics
from a BacktesterV2 instance.
"""


def compute_metrics(bt):
    """
    Extract key performance metrics from a completed BacktesterV2 run.

    Returns a dict with: total_return, max_drawdown, win_rate,
    profit_factor, total_trades.
    """
    if not bt.trades:
        return {
            "total_return": 0.0,
            "max_drawdown": -100.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "total_trades": 0,
        }

    equity = bt.equity_df["equity"]
    peak = equity.cummax()
    dd_pct = (equity - peak) / peak * 100

    winners = [t for t in bt.trades if t.pnl > 0]
    losers = [t for t in bt.trades if t.pnl <= 0]

    final_eq = float(equity.iloc[-1])
    total_return = (final_eq - bt.initial_capital) / bt.initial_capital * 100
    max_dd = float(dd_pct.min())

    total_trades = len(bt.trades)
    win_rate = len(winners) / total_trades * 100 if total_trades else 0.0

    loss_sum = sum(t.pnl for t in losers)
    win_sum = sum(t.pnl for t in winners)
    pf = abs(win_sum / loss_sum) if loss_sum != 0 else 99.9

    return {
        "total_return": float(total_return),
        "max_drawdown": float(max_dd),
        "win_rate": float(win_rate),
        "profit_factor": float(min(pf, 99.9)),
        "total_trades": int(total_trades),
    }
