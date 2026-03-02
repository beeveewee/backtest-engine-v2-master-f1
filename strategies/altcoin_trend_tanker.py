"""
Altcoin Trend Tanker v1.2 (Donchian Breakout + EMA Exit)
=========================================================
Trend-following system for high-volatility Altcoins.

Entry: Close-confirmed Donchian breakout (N-day high for longs, N-day low for shorts).
Exit:  Close below/above EMA + optional ATR disaster stop.

Supports: Longs only, Shorts only, or Both directions.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from engine.indicators import ema, atr


def make_strategy(
    don_len=20,
    exit_ema_len=50,
    use_atr_stop=True,
    atr_len=14,
    atr_mult=3.0,
    enable_longs=True,
    enable_shorts=False,
):
    """Factory: returns a strategy closure for BacktesterV2."""

    def strategy(i, row, history, bt):
        # --- Cache indicators on first bar or when dataset changes ---
        if not hasattr(strategy, "_cache") or strategy._cache.get("_bt_id") is not id(bt):
            df = bt.data
            h = df["high"]
            l = df["low"]
            c = df["close"]

            strategy._cache = {
                "don_high": h.rolling(window=don_len).max(),
                "don_low": l.rolling(window=don_len).min(),
                "exit_ema": ema(c, exit_ema_len),
                "atr": atr(df, atr_len),
                "_bt_id": id(bt),
            }

        cache = strategy._cache

        # Need at least don_len + 1 bars for prev donchian
        if i < don_len + 1:
            return

        open_price = row["open"]
        close = row["close"]
        prev_don_high = cache["don_high"].iloc[i - 1]
        prev_don_low = cache["don_low"].iloc[i - 1]
        exit_ema_val = cache["exit_ema"].iloc[i]
        atr_val = cache["atr"].iloc[i]

        if pd.isna(prev_don_high) or pd.isna(exit_ema_val) or pd.isna(atr_val):
            return

        side = bt.position_side  # "long", "short", or None
        has_pos = bt.position > 0

        # --- Process pending signals (next-bar-open execution) ---
        if hasattr(strategy, "_pending") and strategy._pending:
            for action in strategy._pending:
                if action == "close_long" and side == "long":
                    bt.close(open_price, reason="EMA Exit")
                    side = None
                    has_pos = False
                elif action == "close_short" and side == "short":
                    bt.close(open_price, reason="EMA Exit")
                    side = None
                    has_pos = False
                elif action == "enter_long" and side != "long":
                    if side == "short":
                        bt.close(open_price, reason="Reverse to Long")
                    bt.buy(open_price, reason="Donchian Breakout Long")
                    side = "long"
                    has_pos = True
                    if use_atr_stop and not pd.isna(atr_val):
                        bt.set_stop_loss(open_price - atr_mult * atr_val)
                elif action == "enter_short" and side != "short":
                    if side == "long":
                        bt.close(open_price, reason="Reverse to Short")
                    bt.sell(open_price, reason="Donchian Breakout Short")
                    side = "short"
                    has_pos = True
                    if use_atr_stop and not pd.isna(atr_val):
                        bt.set_stop_loss(open_price + atr_mult * atr_val)
            strategy._pending = []

        # --- Generate signals for next bar ---
        strategy._pending = []

        # Long logic
        if enable_longs:
            if close > prev_don_high and side != "long":
                strategy._pending.append("enter_long")
            elif close < exit_ema_val and side == "long":
                strategy._pending.append("close_long")

        # Short logic
        if enable_shorts:
            if close < prev_don_low and side != "short":
                strategy._pending.append("enter_short")
            elif close > exit_ema_val and side == "short":
                strategy._pending.append("close_short")

        # Update ATR trailing stop for existing positions
        if use_atr_stop and has_pos and not pd.isna(atr_val):
            if side == "long":
                bt.set_stop_loss(close - atr_mult * atr_val)
            elif side == "short":
                bt.set_stop_loss(close + atr_mult * atr_val)

    return strategy
