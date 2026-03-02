"""
Backtester Core - Simulates trades on historical data.
"""

import pandas as pd
import numpy as np


class Trade:
    """Represents a single completed trade."""

    def __init__(self, entry_date, entry_price, exit_date, exit_price, side, size):
        self.entry_date = entry_date
        self.entry_price = entry_price
        self.exit_date = exit_date
        self.exit_price = exit_price
        self.side = side  # "long" or "short"
        self.size = size

        if side == "long":
            self.pnl = (exit_price - entry_price) * size
            self.pnl_pct = (exit_price - entry_price) / entry_price * 100
        else:
            self.pnl = (entry_price - exit_price) * size
            self.pnl_pct = (entry_price - exit_price) / entry_price * 100

    def __repr__(self):
        return (
            f"Trade({self.side} {self.entry_date.date()} @ {self.entry_price:.2f} -> "
            f"{self.exit_date.date()} @ {self.exit_price:.2f} | "
            f"PnL: {self.pnl:+.2f} ({self.pnl_pct:+.2f}%))"
        )


class Backtester:
    """
    Event-driven backtester that steps through candles and executes strategy signals.

    Usage:
        bt = Backtester(data, initial_capital=10000)
        bt.run(strategy_func)
        bt.report()
    """

    def __init__(self, data, initial_capital=10000.0, commission_pct=0.1, history_window=256):
        self.data = data.copy()
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct / 100  # convert to decimal
        self.history_window = history_window

        # State
        self.capital = initial_capital
        self.position = 0.0       # current position size (units)
        self.position_side = None  # "long", "short", or None
        self.entry_price = 0.0
        self.entry_date = None

        # Results
        self.trades = []
        self.equity_curve = []

    def buy(self, price, size=None):
        """Open a long position or close a short."""
        if self.position_side == "short":
            self._close_position(price)

        if self.position == 0:
            if size is None:
                size = self.capital / price  # go all-in
            commission = price * size * self.commission_pct
            self.capital -= commission
            self.position = size
            self.position_side = "long"
            self.entry_price = price
            self.entry_date = self._current_date

    def sell(self, price, size=None):
        """Open a short position or close a long."""
        if self.position_side == "long":
            self._close_position(price)

        if self.position == 0:
            if size is None:
                size = self.capital / price
            commission = price * size * self.commission_pct
            self.capital -= commission
            self.position = size
            self.position_side = "short"
            self.entry_price = price
            self.entry_date = self._current_date

    def close(self, price):
        """Close current position."""
        if self.position > 0:
            self._close_position(price)

    def _close_position(self, price):
        """Internal: close position and record the trade."""
        commission = price * self.position * self.commission_pct

        trade = Trade(
            entry_date=self.entry_date,
            entry_price=self.entry_price,
            exit_date=self._current_date,
            exit_price=price,
            side=self.position_side,
            size=self.position,
        )
        self.trades.append(trade)

        # Update capital
        self.capital += trade.pnl - commission
        self.position = 0.0
        self.position_side = None

    def _get_equity(self, current_price):
        """Calculate total equity (capital + open position value)."""
        if self.position_side == "long":
            return self.capital + (current_price - self.entry_price) * self.position
        elif self.position_side == "short":
            return self.capital + (self.entry_price - current_price) * self.position
        return self.capital

    def run(self, strategy_func, history_window=None):
        """
        Run the backtest.

        strategy_func(row_index, row, data_up_to_now, backtester) is called for each candle.
        The strategy calls bt.buy(), bt.sell(), or bt.close() to place trades.

        history_window:
            - None: use self.history_window
            - <= 0: pass full history each bar
            - > 0: pass rolling window of this size each bar
        """
        print(f"Running backtest on {len(self.data)} candles...")
        print(f"Initial capital: ${self.initial_capital:,.2f}")
        print(f"Commission: {self.commission_pct * 100:.2f}%")
        print("-" * 50)

        hw = self.history_window if history_window is None else history_window

        for i in range(len(self.data)):
            self._current_date = self.data.index[i]
            row = self.data.iloc[i]

            if hw is None or hw <= 0:
                history = self.data.iloc[: i + 1]
            else:
                start = max(0, i - int(hw) + 1)
                history = self.data.iloc[start : i + 1]

            strategy_func(i, row, history, self)

            equity = self._get_equity(row["close"])
            self.equity_curve.append({"timestamp": self._current_date, "equity": equity})

        # Close any open position at the end
        if self.position > 0:
            self.close(self.data.iloc[-1]["close"])

        self.equity_df = pd.DataFrame(self.equity_curve).set_index("timestamp")
        return self

    def report(self):
        """Print performance summary."""
        if not self.trades:
            print("No trades executed.")
            return {}

        total_trades = len(self.trades)
        winners = [t for t in self.trades if t.pnl > 0]
        losers = [t for t in self.trades if t.pnl <= 0]
        win_rate = len(winners) / total_trades * 100

        total_pnl = sum(t.pnl for t in self.trades)
        avg_pnl = total_pnl / total_trades

        # Max drawdown
        equity = self.equity_df["equity"]
        peak = equity.cummax()
        drawdown = (equity - peak) / peak * 100
        max_drawdown = drawdown.min()

        # Sharpe ratio (annualized, assuming daily)
        returns = equity.pct_change().dropna()
        if returns.std() > 0:
            sharpe = returns.mean() / returns.std() * np.sqrt(365)
        else:
            sharpe = 0.0

        final_equity = self.equity_df["equity"].iloc[-1]
        total_return = (final_equity - self.initial_capital) / self.initial_capital * 100

        # Best and worst trades
        best_trade = max(self.trades, key=lambda t: t.pnl_pct)
        worst_trade = min(self.trades, key=lambda t: t.pnl_pct)

        avg_winner = np.mean([t.pnl for t in winners]) if winners else 0
        avg_loser = np.mean([t.pnl for t in losers]) if losers else 0
        profit_factor = abs(sum(t.pnl for t in winners) / sum(t.pnl for t in losers)) if losers else float("inf")

        print("=" * 50)
        print("         BACKTEST RESULTS")
        print("=" * 50)
        print(f"  Period:          {self.data.index[0].date()} -> {self.data.index[-1].date()}")
        print(f"  Initial Capital: ${self.initial_capital:,.2f}")
        print(f"  Final Equity:    ${final_equity:,.2f}")
        print(f"  Total Return:    {total_return:+.2f}%")
        print(f"  Max Drawdown:    {max_drawdown:.2f}%")
        print(f"  Sharpe Ratio:    {sharpe:.2f}")
        print("-" * 50)
        print(f"  Total Trades:    {total_trades}")
        print(f"  Winners:         {len(winners)} ({win_rate:.1f}%)")
        print(f"  Losers:          {len(losers)}")
        print(f"  Profit Factor:   {profit_factor:.2f}")
        print("-" * 50)
        print(f"  Total PnL:       ${total_pnl:+,.2f}")
        print(f"  Avg PnL/Trade:   ${avg_pnl:+,.2f}")
        print(f"  Avg Winner:      ${avg_winner:+,.2f}")
        print(f"  Avg Loser:       ${avg_loser:+,.2f}")
        print(f"  Best Trade:      {best_trade.pnl_pct:+.2f}%")
        print(f"  Worst Trade:     {worst_trade.pnl_pct:+.2f}%")
        print("=" * 50)

        return {
            "total_return": total_return,
            "max_drawdown": max_drawdown,
            "sharpe": sharpe,
            "total_trades": total_trades,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "total_pnl": total_pnl,
            "final_equity": final_equity,
        }
