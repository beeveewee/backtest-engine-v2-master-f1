"""
Ichimoku Advanced Strategy
===========================
Multi-confirmation trend-following strategy using the Ichimoku Kinko Hyo system.

Entry signals:
  - TK Cross (Tenkan crosses Kijun) — primary trigger
  - Price vs Cloud position — trend confirmation
  - Cloud color (Senkou A vs B) — projected trend
  - Chikou Span confirmation — lagging momentum
  - Kijun slope — medium-term trend acceleration
  - Optional RSI filter — momentum confirmation
  - Optional ADX filter — trend strength

Exit signals (OR logic — any one triggers):
  - Opposite TK Cross
  - Price breaks through cloud
  - Kijun-sen break (trailing)
  - Kumo twist reversal
  - ATR trailing stop (safety net)
  - ATR take profit

Stop loss:
  - Kijun-sen trailing stop (Ichimoku-native)
  - ATR-based hard stop (safety net)

Supports: Longs only, Shorts only, or Both directions.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from engine.indicators import (
    ichimoku, rsi, atr, dmi, crossover, crossunder
)


def make_strategy(
    # === Ichimoku Periods ===
    tenkan_period=20,
    kijun_period=60,
    senkou_b_period=120,
    displacement=30,

    # === Entry Confirmation Toggles ===
    require_tk_cross=True,
    require_price_vs_cloud=True,
    require_cloud_color=True,
    require_chikou_confirm=True,
    require_kijun_slope=False,

    # === Optional Filters ===
    enable_rsi_filter=False,
    rsi_period=14,
    rsi_long_threshold=50,
    rsi_short_threshold=50,
    rsi_overbought=80,
    rsi_oversold=20,

    enable_adx_filter=False,
    adx_period=14,
    adx_threshold=20,

    # === Exit Toggles ===
    exit_on_tk_cross=True,
    exit_on_cloud_break=True,
    exit_on_kijun_break=False,
    exit_on_kumo_twist=False,

    # === Stop Loss / Take Profit ===
    use_kijun_stop=True,
    use_atr_stop=True,
    atr_period=14,
    atr_stop_mult=2.5,
    use_atr_tp=False,
    atr_tp_mult=3.0,

    # === Direction ===
    enable_longs=True,
    enable_shorts=True,
):
    """
    Factory: returns an Ichimoku Advanced strategy closure for BacktesterV2.

    The strategy enters when all enabled confirmation signals agree.
    Exits on any single exit condition (OR logic).
    """

    warmup = max(tenkan_period, kijun_period, senkou_b_period) + displacement + 10

    def strategy(i, row, history, bt):
        # --- Pre-compute indicators once ---
        if not hasattr(strategy, "_cache") or strategy._cache is None or strategy._cache.get("_bt_id") is not id(bt):
            df = bt.data
            close = df["close"]

            tenkan, kijun, senkou_a, senkou_b, chikou = ichimoku(
                df, tenkan_period, kijun_period, senkou_b_period, displacement
            )

            # RSI
            rsi_val = rsi(close, rsi_period) if enable_rsi_filter else None

            # ADX (from DMI)
            plus_di_val, minus_di_val, adx_val = dmi(df, adx_period) if enable_adx_filter else (None, None, None)

            # ATR
            atr_val = atr(df, atr_period)

            strategy._cache = {
                "close": close,
                "tenkan": tenkan,
                "kijun": kijun,
                "senkou_a": senkou_a,
                "senkou_b": senkou_b,
                "chikou": chikou,
                "rsi": rsi_val,
                "adx": adx_val,
                "atr": atr_val,
                "_bt_id": id(bt),
            }
            strategy._pending = []
            strategy._entry_price = None
            strategy._highest_since_entry = None
            strategy._lowest_since_entry = None

        # --- Execute pending orders from previous bar ---
        if strategy._pending and i > 0:
            open_price = row["open"]
            for action in strategy._pending:
                if action == "entry_long" and enable_longs:
                    if bt.position_side is None:
                        bt.buy(open_price, reason="Ichimoku_long")
                        strategy._entry_price = open_price
                        strategy._highest_since_entry = open_price
                        strategy._lowest_since_entry = open_price
                elif action == "entry_short" and enable_shorts:
                    if bt.position_side is None:
                        bt.sell(open_price, reason="Ichimoku_short")
                        strategy._entry_price = open_price
                        strategy._highest_since_entry = open_price
                        strategy._lowest_since_entry = open_price
                elif action == "exit_long":
                    if bt.position_side == "long":
                        bt.close(open_price, reason="Ichimoku_exit")
                        strategy._entry_price = None
                elif action == "exit_short":
                    if bt.position_side == "short":
                        bt.close(open_price, reason="Ichimoku_exit")
                        strategy._entry_price = None
            strategy._pending = []

        # --- Wait for warmup ---
        if i < warmup:
            return

        # --- Read cached values ---
        cache = strategy._cache
        c_now = row["close"]
        h_now = row["high"]
        l_now = row["low"]

        tenkan_now = cache["tenkan"].iloc[i]
        kijun_now = cache["kijun"].iloc[i]
        senkou_a_now = cache["senkou_a"].iloc[i]
        senkou_b_now = cache["senkou_b"].iloc[i]
        atr_now = cache["atr"].iloc[i]

        # Need previous bar values for crossover detection
        if i < 1:
            return
        tenkan_prev = cache["tenkan"].iloc[i - 1]
        kijun_prev = cache["kijun"].iloc[i - 1]

        # Skip if key values are NaN
        if any(np.isnan(x) for x in [tenkan_now, kijun_now, atr_now]):
            return
        if np.isnan(senkou_a_now) or np.isnan(senkou_b_now):
            return

        # Cloud edges
        cloud_top = max(senkou_a_now, senkou_b_now)
        cloud_bottom = min(senkou_a_now, senkou_b_now)

        # Track high/low since entry for trailing stops
        if strategy._highest_since_entry is not None:
            strategy._highest_since_entry = max(strategy._highest_since_entry, h_now)
        if strategy._lowest_since_entry is not None:
            strategy._lowest_since_entry = min(strategy._lowest_since_entry, l_now)

        # ============================================================
        # STOP LOSS MANAGEMENT (check every bar when in position)
        # ============================================================
        if bt.position != 0:
            if bt.position_side == "long":
                stops = []
                if use_kijun_stop and not np.isnan(kijun_now):
                    stops.append(kijun_now)
                if use_atr_stop and strategy._entry_price is not None:
                    if strategy._highest_since_entry is not None:
                        atr_stop = strategy._highest_since_entry - atr_stop_mult * atr_now
                    else:
                        atr_stop = strategy._entry_price - atr_stop_mult * atr_now
                    stops.append(atr_stop)
                if stops:
                    bt.set_stop_loss(max(stops))

            elif bt.position_side == "short":
                stops = []
                if use_kijun_stop and not np.isnan(kijun_now):
                    stops.append(kijun_now)
                if use_atr_stop and strategy._entry_price is not None:
                    if strategy._lowest_since_entry is not None:
                        atr_stop = strategy._lowest_since_entry + atr_stop_mult * atr_now
                    else:
                        atr_stop = strategy._entry_price + atr_stop_mult * atr_now
                    stops.append(atr_stop)
                if stops:
                    bt.set_stop_loss(min(stops))

        # ============================================================
        # EXIT LOGIC (OR — any one triggers)
        # ============================================================
        if bt.position_side == "long":
            exit_signal = False

            # TK Cross Bearish
            if exit_on_tk_cross:
                if tenkan_prev >= kijun_prev and tenkan_now < kijun_now:
                    exit_signal = True

            # Price breaks below cloud
            if exit_on_cloud_break:
                if c_now < cloud_bottom:
                    exit_signal = True

            # Price below Kijun
            if exit_on_kijun_break:
                if c_now < kijun_now:
                    exit_signal = True

            # Kumo twist bearish (Span A crosses below Span B)
            if exit_on_kumo_twist:
                senkou_a_prev = cache["senkou_a"].iloc[i - 1]
                senkou_b_prev = cache["senkou_b"].iloc[i - 1]
                if not np.isnan(senkou_a_prev) and not np.isnan(senkou_b_prev):
                    if senkou_a_prev >= senkou_b_prev and senkou_a_now < senkou_b_now:
                        exit_signal = True

            # ATR Take Profit
            if use_atr_tp and strategy._entry_price is not None:
                tp_price = strategy._entry_price + atr_tp_mult * atr_now
                if c_now >= tp_price:
                    exit_signal = True

            if exit_signal:
                strategy._pending.append("exit_long")
                return

        elif bt.position_side == "short":
            exit_signal = False

            # TK Cross Bullish
            if exit_on_tk_cross:
                if tenkan_prev <= kijun_prev and tenkan_now > kijun_now:
                    exit_signal = True

            # Price breaks above cloud
            if exit_on_cloud_break:
                if c_now > cloud_top:
                    exit_signal = True

            # Price above Kijun
            if exit_on_kijun_break:
                if c_now > kijun_now:
                    exit_signal = True

            # Kumo twist bullish
            if exit_on_kumo_twist:
                senkou_a_prev = cache["senkou_a"].iloc[i - 1]
                senkou_b_prev = cache["senkou_b"].iloc[i - 1]
                if not np.isnan(senkou_a_prev) and not np.isnan(senkou_b_prev):
                    if senkou_a_prev <= senkou_b_prev and senkou_a_now > senkou_b_now:
                        exit_signal = True

            # ATR Take Profit (short)
            if use_atr_tp and strategy._entry_price is not None:
                tp_price = strategy._entry_price - atr_tp_mult * atr_now
                if c_now <= tp_price:
                    exit_signal = True

            if exit_signal:
                strategy._pending.append("exit_short")
                return

        # ============================================================
        # ENTRY LOGIC (AND — all enabled conditions must be True)
        # ============================================================
        if bt.position_side is not None:
            return  # Already in a position

        # --- TK Cross detection ---
        tk_cross_bull = (tenkan_prev <= kijun_prev and tenkan_now > kijun_now)
        tk_cross_bear = (tenkan_prev >= kijun_prev and tenkan_now < kijun_now)

        # === LONG ENTRY ===
        if enable_longs:
            long_ok = True

            if require_tk_cross:
                if not tk_cross_bull:
                    long_ok = False

            if require_price_vs_cloud and long_ok:
                if c_now <= cloud_top:
                    long_ok = False

            if require_cloud_color and long_ok:
                if senkou_a_now <= senkou_b_now:
                    long_ok = False

            if require_chikou_confirm and long_ok:
                chikou_idx = i - displacement
                if chikou_idx >= 0:
                    c_back = cache["close"].iloc[chikou_idx]
                    if c_now <= c_back:
                        long_ok = False
                else:
                    long_ok = False

            if require_kijun_slope and long_ok:
                kijun_prev2 = cache["kijun"].iloc[i - 1]
                if np.isnan(kijun_prev2) or kijun_now <= kijun_prev2:
                    long_ok = False

            if enable_rsi_filter and long_ok and cache["rsi"] is not None:
                rsi_now = cache["rsi"].iloc[i]
                if np.isnan(rsi_now) or rsi_now < rsi_long_threshold or rsi_now > rsi_overbought:
                    long_ok = False

            if enable_adx_filter and long_ok and cache["adx"] is not None:
                adx_now = cache["adx"].iloc[i]
                if np.isnan(adx_now) or adx_now < adx_threshold:
                    long_ok = False

            if long_ok:
                strategy._pending.append("entry_long")
                return

        # === SHORT ENTRY ===
        if enable_shorts:
            short_ok = True

            if require_tk_cross:
                if not tk_cross_bear:
                    short_ok = False

            if require_price_vs_cloud and short_ok:
                if c_now >= cloud_bottom:
                    short_ok = False

            if require_cloud_color and short_ok:
                if senkou_a_now >= senkou_b_now:
                    short_ok = False

            if require_chikou_confirm and short_ok:
                chikou_idx = i - displacement
                if chikou_idx >= 0:
                    c_back = cache["close"].iloc[chikou_idx]
                    if c_now >= c_back:
                        short_ok = False
                else:
                    short_ok = False

            if require_kijun_slope and short_ok:
                kijun_prev2 = cache["kijun"].iloc[i - 1]
                if np.isnan(kijun_prev2) or kijun_now >= kijun_prev2:
                    short_ok = False

            if enable_rsi_filter and short_ok and cache["rsi"] is not None:
                rsi_now = cache["rsi"].iloc[i]
                if np.isnan(rsi_now) or rsi_now > rsi_short_threshold or rsi_now < rsi_oversold:
                    short_ok = False

            if enable_adx_filter and short_ok and cache["adx"] is not None:
                adx_now = cache["adx"].iloc[i]
                if np.isnan(adx_now) or adx_now < adx_threshold:
                    short_ok = False

            if short_ok:
                strategy._pending.append("entry_short")
                return

    # Reset cache
    strategy._cache = None
    strategy._pending = []
    strategy._entry_price = None
    strategy._highest_since_entry = None
    strategy._lowest_since_entry = None

    return strategy
