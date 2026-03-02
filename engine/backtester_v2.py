"""
Backtester V2 - Enhanced execution engine.

Improvements in this branch:
- Robust intrabar risk checks (stop-loss + take-profit on bar high/low)
- Optional pyramiding (multiple entries in same direction)
- Optional bounded history window in run() to avoid O(n^2) memory churn
- Backward-compatible API for existing strategies (buy/sell/close/set_stop_loss)
"""

import pandas as pd
import numpy as np


class Trade:
    def __init__(self, entry_date, entry_price, exit_date, exit_price, side, size, exit_reason="signal"):
        self.entry_date = entry_date
        self.entry_price = entry_price
        self.exit_date = exit_date
        self.exit_price = exit_price
        self.side = side
        self.size = size
        self.exit_reason = exit_reason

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
            f"{self.exit_reason} | PnL: {self.pnl:+.2f} ({self.pnl_pct:+.2f}%))"
        )


class BacktesterV2:
    """
    Enhanced backtester with:
    - Intrabar stop-loss / take-profit checks via bar high/low
    - Proper long and short support
    - Commission + slippage modeling
    - Optional pyramiding
    - Detailed trade logging with exit reasons
    """

    def __init__(
        self,
        data,
        initial_capital=1000.0,
        commission_pct=0.05,
        slippage_pct=0.01,
        leverage=1.0,
        slippage_ticks=0,
        tick_size=0.01,
        max_pyramiding=1,
        history_window=256,
    ):
        self.data = data.copy()
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct / 100
        self.slippage_pct = slippage_pct / 100
        self.leverage = leverage
        self.slippage_ticks = slippage_ticks
        self.tick_size = tick_size
        self.max_pyramiding = max(1, int(max_pyramiding))
        self.history_window = history_window

        # State
        self.capital = float(initial_capital)
        self.position = 0.0
        self.position_side = None
        self.entry_price = 0.0  # blended average entry for current open position
        self.entry_date = None   # first entry date for current open position
        self.stop_loss = None
        self.take_profit = None

        # Keep per-leg entries for pyramiding accounting
        self.open_entries = []
        self.open_trades_count = 0

        # Results
        self.trades = []
        self.equity_curve = []

    def _apply_slippage(self, price, direction):
        """Apply slippage: direction=1 for buys, -1 for sells."""
        if self.slippage_ticks > 0:
            return price + direction * self.slippage_ticks * self.tick_size
        return price * (1 + direction * self.slippage_pct)

    def _sync_position_from_entries(self):
        """Recompute aggregate position fields from open_entries."""
        if not self.open_entries:
            self.position = 0.0
            self.position_side = None
            self.entry_price = 0.0
            self.entry_date = None
            self.open_trades_count = 0
            return

        self.position = sum(e["size"] for e in self.open_entries)
        notional = sum(e["size"] * e["price"] for e in self.open_entries)
        self.entry_price = notional / self.position if self.position > 0 else 0.0
        self.entry_date = self.open_entries[0]["date"]
        self.open_trades_count = len(self.open_entries)

    def _open_position_leg(self, side, price):
        """Open one position leg in the given direction."""
        direction = 1 if side == "long" else -1
        slipped_price = self._apply_slippage(price, direction)

        # Divide capital by max_pyramiding so total exposure stays within leverage.
        # With max_pyramiding=1 this is identical to the old formula.
        per_leg_capital = self.capital * self.leverage / self.max_pyramiding
        size = per_leg_capital / slipped_price
        if size <= 0:
            return  # Not enough capital to open a leg
        commission = slipped_price * size * self.commission_pct
        self.capital -= commission

        self.open_entries.append(
            {
                "date": self._current_date,
                "price": slipped_price,
                "size": size,
                "side": side,
            }
        )
        self.position_side = side
        self._sync_position_from_entries()

        # Risk targets should be recomputed by strategy after entries.
        self.stop_loss = None
        self.take_profit = None

    def buy(self, price, reason="signal"):
        """Open long or close short."""
        if self.position_side == "short":
            self._close_position(price, reason)

        can_add = (self.position_side in (None, "long")) and (self.open_trades_count < self.max_pyramiding)
        if can_add:
            self._open_position_leg("long", price)

    def sell(self, price, reason="signal"):
        """Open short or close long."""
        if self.position_side == "long":
            self._close_position(price, reason)

        can_add = (self.position_side in (None, "short")) and (self.open_trades_count < self.max_pyramiding)
        if can_add:
            self._open_position_leg("short", price)

    def close(self, price, reason="signal"):
        if self.position > 0:
            self._close_position(price, reason)

    def set_stop_loss(self, price):
        self.stop_loss = float(price) if price is not None else None

    def set_take_profit(self, price):
        """Optional TP target checked intrabar against high/low."""
        self.take_profit = float(price) if price is not None else None

    def _close_position(self, price, reason="signal"):
        if self.position <= 0 or self.position_side is None:
            return

        if self.position_side == "long":
            slipped_price = self._apply_slippage(price, -1)
        else:
            slipped_price = self._apply_slippage(price, 1)

        commission = slipped_price * self.position * self.commission_pct

        trade = Trade(
            entry_date=self.entry_date,
            entry_price=self.entry_price,
            exit_date=self._current_date,
            exit_price=slipped_price,
            side=self.position_side,
            size=self.position,
            exit_reason=reason,
        )
        self.trades.append(trade)

        self.capital += trade.pnl - commission

        # Reset position state
        self.open_entries = []
        self._sync_position_from_entries()
        self.stop_loss = None
        self.take_profit = None

    def _check_risk_levels(self, row):
        """Check if stop-loss or take-profit was hit intrabar."""
        if self.position == 0 or self.position_side is None:
            return

        stop_hit = False
        tp_hit = False

        if self.position_side == "long":
            stop_hit = self.stop_loss is not None and row["low"] <= self.stop_loss
            tp_hit = self.take_profit is not None and row["high"] >= self.take_profit

            if stop_hit and tp_hit:
                # Conservative tie-break: stop takes priority.
                self._close_position(self.stop_loss, "Stop & TP hit same bar (stop-priority)")
            elif stop_hit:
                self._close_position(self.stop_loss, "ATR Stop")
            elif tp_hit:
                self._close_position(self.take_profit, "Take Profit")

        else:  # short
            stop_hit = self.stop_loss is not None and row["high"] >= self.stop_loss
            tp_hit = self.take_profit is not None and row["low"] <= self.take_profit

            if stop_hit and tp_hit:
                self._close_position(self.stop_loss, "Stop & TP hit same bar (stop-priority)")
            elif stop_hit:
                self._close_position(self.stop_loss, "ATR Stop")
            elif tp_hit:
                self._close_position(self.take_profit, "Take Profit")

    def _estimate_bars_per_year(self):
        """Estimate annualization factor from the data index frequency."""
        idx = self.data.index
        if len(idx) < 2:
            return 365  # fallback daily
        median_delta = pd.Series(idx).diff().dropna().median()
        if pd.isna(median_delta) or median_delta.total_seconds() <= 0:
            return 365
        seconds_per_year = 365.25 * 86400
        return max(1.0, seconds_per_year / median_delta.total_seconds())

    def _get_equity(self, current_price):
        if self.position_side == "long":
            return self.capital + (current_price - self.entry_price) * self.position
        elif self.position_side == "short":
            return self.capital + (self.entry_price - current_price) * self.position
        return self.capital

    def run(self, strategy_func, silent=False, history_window=None):
        """
        Execute strategy over dataset.

        history_window:
            - None: use self.history_window
            - <= 0: pass full history each bar
            - > 0: pass rolling window of this size each bar
        """
        if not silent:
            print(f"Running backtest on {len(self.data)} candles...")
            print(f"Initial capital: ${self.initial_capital:,.2f}")
            print(f"Commission: {self.commission_pct * 100:.3f}%")
            print(f"Max pyramiding: {self.max_pyramiding}")
            print("-" * 50)

        hw = self.history_window if history_window is None else history_window

        for i in range(len(self.data)):
            self._current_date = self.data.index[i]
            row = self.data.iloc[i]

            # Intra-bar risk checks happen before strategy logic.
            self._check_risk_levels(row)

            if hw is None or hw <= 0:
                history = self.data.iloc[: i + 1]
            else:
                start = max(0, i - int(hw) + 1)
                history = self.data.iloc[start : i + 1]

            strategy_func(i, row, history, self)

            equity = self._get_equity(row["close"])
            self.equity_curve.append({"timestamp": self._current_date, "equity": equity})

        # Close any open position at end
        if self.position > 0:
            self.close(self.data.iloc[-1]["close"], "end_of_data")

        self.equity_df = pd.DataFrame(self.equity_curve).set_index("timestamp")
        return self

    def report(self):
        if not self.trades:
            print("No trades executed.")
            return {}

        total_trades = len(self.trades)
        winners = [t for t in self.trades if t.pnl > 0]
        losers = [t for t in self.trades if t.pnl <= 0]
        win_rate = len(winners) / total_trades * 100

        long_trades = [t for t in self.trades if t.side == "long"]
        short_trades = [t for t in self.trades if t.side == "short"]
        long_pnl = sum(t.pnl for t in long_trades)
        short_pnl = sum(t.pnl for t in short_trades)

        total_pnl = sum(t.pnl for t in self.trades)
        avg_pnl = total_pnl / total_trades

        equity = self.equity_df["equity"]
        peak = equity.cummax()
        drawdown = (equity - peak) / peak * 100
        max_drawdown = drawdown.min()

        returns = equity.pct_change().dropna()
        bars_per_year = self._estimate_bars_per_year()
        sharpe = (returns.mean() / returns.std() * np.sqrt(bars_per_year)) if returns.std() > 0 else 0.0

        final_equity = equity.iloc[-1]
        total_return = (final_equity - self.initial_capital) / self.initial_capital * 100

        best_trade = max(self.trades, key=lambda t: t.pnl_pct)
        worst_trade = min(self.trades, key=lambda t: t.pnl_pct)

        avg_winner = np.mean([t.pnl for t in winners]) if winners else 0
        avg_loser = np.mean([t.pnl for t in losers]) if losers else 0
        loss_sum = sum(t.pnl for t in losers)
        profit_factor = abs(sum(t.pnl for t in winners) / loss_sum) if loss_sum != 0 else float("inf")

        # Exit reason breakdown
        exit_reasons = {}
        for t in self.trades:
            exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1

        print("=" * 55)
        print("            BACKTEST RESULTS")
        print("=" * 55)
        print(f"  Period:          {self.data.index[0]} -> {self.data.index[-1]}")
        print(f"  Initial Capital: ${self.initial_capital:,.2f}")
        print(f"  Final Equity:    ${final_equity:,.2f}")
        print(f"  Total Return:    {total_return:+.2f}%")
        print(f"  Max Drawdown:    {max_drawdown:.2f}%")
        print(f"  Sharpe Ratio:    {sharpe:.2f}")
        print("-" * 55)
        print(f"  Total Trades:    {total_trades}")
        print(f"  Winners:         {len(winners)} ({win_rate:.1f}%)")
        print(f"  Losers:          {len(losers)}")
        print(f"  Profit Factor:   {profit_factor:.2f}")
        print("-" * 55)
        print(f"  Long Trades:     {len(long_trades)}  |  PnL: ${long_pnl:+,.2f}")
        print(f"  Short Trades:    {len(short_trades)}  |  PnL: ${short_pnl:+,.2f}")
        print("-" * 55)
        print(f"  Total PnL:       ${total_pnl:+,.2f}")
        print(f"  Avg PnL/Trade:   ${avg_pnl:+,.2f}")
        print(f"  Avg Winner:      ${avg_winner:+,.2f}")
        print(f"  Avg Loser:       ${avg_loser:+,.2f}")
        print(f"  Best Trade:      {best_trade.pnl_pct:+.2f}%")
        print(f"  Worst Trade:     {worst_trade.pnl_pct:+.2f}%")
        print("-" * 55)
        print("  Exit Reasons:")
        for reason, count in sorted(exit_reasons.items()):
            print(f"    {reason}: {count}")
        print("=" * 55)

        return {
            "total_return": total_return,
            "max_drawdown": max_drawdown,
            "sharpe": sharpe,
            "total_trades": total_trades,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "total_pnl": total_pnl,
            "final_equity": final_equity,
            "long_pnl": long_pnl,
            "short_pnl": short_pnl,
            "long_trades": len(long_trades),
            "short_trades": len(short_trades),
        }
