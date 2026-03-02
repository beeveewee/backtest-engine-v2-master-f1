"""
Strategy: Commodity Trend Reactor [No Repaint] — LONG & SHORT
Converted from BigBeluga's Pine Script.

Optimized version: pre-computes all indicators once, then references them per bar.
"""

import numpy as np
import pandas as pd


def cci(close, high, low, period):
    """Commodity Channel Index."""
    tp = (high + low + close) / 3
    sma = tp.rolling(window=period).mean()
    mad = tp.rolling(window=period).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    return (tp - sma) / (0.015 * mad)


def atr(high, low, close, period):
    """Average True Range."""
    hl = high - low
    hc = (high - close.shift(1)).abs()
    lc = (low - close.shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()


def precompute(data, cci_len, upper, lower, trail_len, atr_len):
    """Pre-compute all indicators on the full dataset."""
    close = data["close"]
    high = data["high"]
    low = data["low"]

    cci_vals = cci(close, high, low, cci_len)
    atr_vals = atr(high, low, close, atr_len)
    lowest_low = low.rolling(window=trail_len).min()
    highest_high = high.rolling(window=trail_len).max()

    # Pre-compute trend state
    trend = pd.Series(np.nan, index=data.index)
    current_trend = np.nan
    for j in range(1, len(cci_vals)):
        cv = cci_vals.iloc[j]
        pv = cci_vals.iloc[j - 1]
        if not np.isnan(cv) and not np.isnan(pv):
            if pv <= upper < cv:
                current_trend = 1.0
            elif pv >= lower > cv:
                current_trend = 0.0
        trend.iloc[j] = current_trend

    trail_line = pd.Series(np.nan, index=data.index)
    for j in range(len(data)):
        if trend.iloc[j] == 1.0:
            trail_line.iloc[j] = lowest_low.iloc[j]
        elif trend.iloc[j] == 0.0:
            trail_line.iloc[j] = highest_high.iloc[j]

    return cci_vals, atr_vals, trend, trail_line


def make_strategy(cci_len=25, upper=50, lower=-50, extreme_upper=200, extreme_lower=-200,
                  trail_len=20, use_trail_exit=True, use_extreme_exit=False,
                  use_opposite_signal=True, use_atr_stop=True, atr_len=14, atr_mult=2.5,
                  enable_longs=True, enable_shorts=True):
    """Factory that returns a (precompute_func, strategy_func) with the given parameters."""

    # Store precomputed data in a mutable container
    cache = {"ready": False, "_bt_id": None}

    def strategy(i, row, history, bt):
        # Pre-compute on first call or when dataset changes
        if not cache["ready"] or cache["_bt_id"] is not id(bt):
            full_data = bt.data
            cci_vals, atr_vals, trend, trail_line = precompute(
                full_data, cci_len, upper, lower, trail_len, atr_len
            )
            cache["cci"] = cci_vals
            cache["atr"] = atr_vals
            cache["trend"] = trend
            cache["trail"] = trail_line
            cache["ready"] = True
            cache["_bt_id"] = id(bt)

        min_bars = max(cci_len, trail_len, atr_len) + 2
        if i < min_bars:
            return

        current_cci = cache["cci"].iloc[i]
        prev_cci = cache["cci"].iloc[i - 1]
        atr_val = cache["atr"].iloc[i]
        trail_val = cache["trail"].iloc[i]

        if np.isnan(current_cci) or np.isnan(prev_cci) or np.isnan(atr_val) or np.isnan(trail_val):
            return

        # Crossover detection
        long_signal = prev_cci <= upper and current_cci > upper
        short_signal = prev_cci >= lower and current_cci < lower

        extreme_bull = current_cci > extreme_upper
        extreme_bear = current_cci < extreme_lower

        price = row["close"]

        # --- EXIT LOGIC ---
        if bt.position_side == "long":
            trail_exit = use_trail_exit and price < trail_val
            extreme_exit = use_extreme_exit and extreme_bull
            opposite_exit = use_opposite_signal and short_signal

            if trail_exit:
                bt.close(price, "Trail Exit")
            elif extreme_exit:
                bt.close(price, "Extreme CCI")
            elif opposite_exit:
                bt.close(price, "Opposite Signal")

            if use_atr_stop and bt.position > 0:
                bt.set_stop_loss(bt.entry_price - atr_mult * atr_val)

        elif bt.position_side == "short":
            trail_exit = use_trail_exit and price > trail_val
            extreme_exit = use_extreme_exit and extreme_bear
            opposite_exit = use_opposite_signal and long_signal

            if trail_exit:
                bt.close(price, "Trail Exit")
            elif extreme_exit:
                bt.close(price, "Extreme CCI")
            elif opposite_exit:
                bt.close(price, "Opposite Signal")

            if use_atr_stop and bt.position > 0:
                bt.set_stop_loss(bt.entry_price + atr_mult * atr_val)

        # --- ENTRY LOGIC ---
        if long_signal and enable_longs and bt.position == 0:
            bt.buy(price, "CCI > " + str(upper))
            if use_atr_stop:
                bt.set_stop_loss(bt.entry_price - atr_mult * atr_val)

        elif short_signal and enable_shorts and bt.position == 0:
            bt.sell(price, "CCI < " + str(lower))
            if use_atr_stop:
                bt.set_stop_loss(bt.entry_price + atr_mult * atr_val)

    return strategy


# Default strategy with Pine Script default parameters
strategy = make_strategy()
