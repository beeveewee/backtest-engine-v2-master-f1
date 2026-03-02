"""
RSI(2) Mean Reversion Strategy (Larry Connors)
================================================
Simple, proven strategy with 75%+ win rate documented over 25 years.

Rules:
- Trend Filter: Only long above SMA(200), only short below SMA(200)
- Long Entry:   RSI(2) < 10  (extreme oversold within uptrend)
- Long Exit:    Close > SMA(5) (quick profit on bounce)
- Short Entry:  RSI(2) > 90  (extreme overbought within downtrend)
- Short Exit:   Close < SMA(5)
- Stop Loss:    ATR-based safety net

Only 6 tunable parameters. Dead simple.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine.indicators import rsi, sma, atr


def make_strategy(
    rsi_period=2,
    rsi_long_threshold=10,
    rsi_short_threshold=90,
    trend_sma_period=200,
    exit_sma_period=5,
    use_atr_stop=True,
    atr_period=14,
    atr_stop_mult=3.0,
    enable_longs=True,
    enable_shorts=True,
):
    """
    Factory: returns a strategy closure for BacktesterV2.

    Parameters
    ----------
    rsi_period : int
        RSI lookback (default 2 — ultra-sensitive)
    rsi_long_threshold : int
        RSI below this = oversold entry for longs (default 10)
    rsi_short_threshold : int
        RSI above this = overbought entry for shorts (default 90)
    trend_sma_period : int
        SMA period for trend filter (default 200)
    exit_sma_period : int
        SMA period for exit signal (default 5)
    use_atr_stop : bool
        Enable ATR-based stop loss
    atr_period : int
        ATR lookback for stop calculation
    atr_stop_mult : float
        ATR multiplier for stop distance
    enable_longs : bool
        Allow long entries
    enable_shorts : bool
        Allow short entries
    """

    # Minimum bars needed before trading
    warmup = max(trend_sma_period, rsi_period, exit_sma_period, atr_period) + 5

    def strategy(i, row, history, bt):
        # --- Pre-compute indicators once (cache on first call) ---
        if not hasattr(strategy, "_cache") or strategy._cache is None or strategy._cache.get("_bt_id") is not id(bt):
            df = bt.data
            close = df["close"]

            strategy._cache = {
                "rsi_vals": rsi(close, rsi_period),
                "trend_sma": sma(close, trend_sma_period),
                "exit_sma": sma(close, exit_sma_period),
                "atr_vals": atr(df, atr_period) if use_atr_stop else None,
                "_bt_id": id(bt),
            }
            strategy._pending = []

        # --- Execute pending orders from previous bar (next-bar-open fill) ---
        if strategy._pending and i > 0:
            open_price = row["open"]
            for action in strategy._pending:
                if action == "entry_long" and enable_longs:
                    bt.buy(open_price, reason="RSI2_long")
                elif action == "entry_short" and enable_shorts:
                    bt.sell(open_price, reason="RSI2_short")
                elif action == "exit_long":
                    if bt.position_side == "long":
                        bt.close(open_price, reason="SMA_exit")
                elif action == "exit_short":
                    if bt.position_side == "short":
                        bt.close(open_price, reason="SMA_exit")
            strategy._pending = []

        # --- Wait for warmup ---
        if i < warmup:
            return

        # --- Read cached indicators ---
        cache = strategy._cache
        rsi_val = cache["rsi_vals"].iloc[i]
        trend = cache["trend_sma"].iloc[i]
        exit_sma_val = cache["exit_sma"].iloc[i]
        c_now = row["close"]

        # --- Set ATR stop loss if in position ---
        if use_atr_stop and bt.position != 0 and cache["atr_vals"] is not None:
            atr_val = cache["atr_vals"].iloc[i]
            if bt.position_side == "long":
                stop_price = bt.entry_price - atr_stop_mult * atr_val
                bt.set_stop_loss(stop_price)
            elif bt.position_side == "short":
                stop_price = bt.entry_price + atr_stop_mult * atr_val
                bt.set_stop_loss(stop_price)

        # --- EXIT LOGIC (check first) ---
        if bt.position_side == "long":
            # Exit long: close above exit SMA
            if c_now > exit_sma_val:
                strategy._pending.append("exit_long")
            return  # Don't enter new position same bar as exit signal

        if bt.position_side == "short":
            # Exit short: close below exit SMA
            if c_now < exit_sma_val:
                strategy._pending.append("exit_short")
            return

        # --- ENTRY LOGIC (only when flat) ---
        # Long: price above trend SMA + RSI(2) < threshold
        if enable_longs and c_now > trend and rsi_val < rsi_long_threshold:
            strategy._pending.append("entry_long")

        # Short: price below trend SMA + RSI(2) > threshold
        elif enable_shorts and c_now < trend and rsi_val > rsi_short_threshold:
            strategy._pending.append("entry_short")

    # Reset cache for fresh runs
    strategy._cache = None
    strategy._pending = []

    return strategy
