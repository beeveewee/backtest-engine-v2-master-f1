"""
Sweet v4.4.3 Strategy
======================
Multi-filter trend-following strategy with Supertrend entry and Gaussian/ZLAG exit.

Components:
- ENTRY: Supertrend stop-entry (only enters when all filters agree)
- EXIT: Gaussian Channel crossunder AND/OR ZLAG crossunder
- FILTERS: HMA, Choppiness, Momentum, TEMA, DMI (all configurable)
- RISK: Chandelier Exit stop loss

Pine Script reference: Sweet v4.4.3 SUI 4h LIVE
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from engine.indicators import (
    sma, ema, atr, hma, tema, dmi, supertrend,
    choppiness_index, super_smoother_3pole, zlag,
    chandelier_exit, crossover, crossunder, true_range
)


def make_strategy(
    # Entry: Supertrend
    st_length=22,
    st_multiplier=5.1813,

    # Exit: Gaussian Channel
    enable_gaussian_exit=True,
    gauss_period=144,
    gauss_poles=2,
    gauss_tr_mult=0.655,
    gauss_reduced_lag=True,

    # Exit: ZLAG
    enable_zlag_exit=False,
    zlag_period=541,
    zlag_source="low",

    # Filter: HMA
    use_hma_filter=True,
    hma_length=68,

    # Filter: Choppiness Index
    use_chop_filter=True,
    chop_length=7,
    chop_threshold=38.2,

    # Filter: Momentum
    use_mom_filter=False,
    mom_length=270,

    # Filter: SMA (OR logic with TEMA)
    use_sma_filter=False,
    sma_length=120,

    # Filter: TEMA (OR logic with SMA)
    use_tema_filter=True,
    tema_length=95,

    # Filter: DMI (AND logic)
    use_dmi_filter=True,
    dmi_length=56,

    # Risk: Chandelier Exit
    use_chandelier=True,
    ch_lookback=4,
    ch_multiplier=1.8788,

    # Direction
    enable_longs=True,
    enable_shorts=True,
):
    """
    Factory: returns a strategy closure for BacktesterV2.

    The Sweet strategy is primarily a trend-following long strategy:
    - Uses Supertrend as a stop-entry level
    - Multiple filters must agree for entry
    - Gaussian channel crossunder or ZLAG crossunder for exit
    - Chandelier Exit as trailing stop loss

    Short entries happen on Gaussian/ZLAG exit signals (counter-trend exits become short entries).
    """

    # Minimum bars needed before trading
    warmup = max(gauss_period, zlag_period if enable_zlag_exit else 0,
                 200 if use_sma_filter else 0, st_length + 50,
                 hma_length if use_hma_filter else 0,
                 tema_length if use_tema_filter else 0,
                 dmi_length if use_dmi_filter else 0,
                 mom_length if use_mom_filter else 0,
                 ch_lookback if use_chandelier else 0) + 20

    def strategy(i, row, history, bt):
        # --- Pre-compute indicators once (cache on first call) ---
        if not hasattr(strategy, "_cache") or strategy._cache is None or strategy._cache.get("_bt_id") is not id(bt):
            df = bt.data
            close = df["close"]
            high = df["high"]
            low = df["low"]

            # Supertrend
            st_line, st_dir = supertrend(df, period=st_length, multiplier=st_multiplier)

            # Gaussian Channel Exit (simplified: SMA + TR band)
            gauss_filt = None
            gauss_hband = None
            if enable_gaussian_exit:
                lag_i = int((gauss_period - 1) / (2 * gauss_poles))
                if gauss_reduced_lag:
                    src_lag = close + close - close.shift(lag_i)
                else:
                    src_lag = close
                gauss_filt = sma(src_lag, gauss_period)
                tr_vals = true_range(df)
                f_tr = sma(tr_vals, gauss_period)
                gauss_hband = gauss_filt + f_tr * gauss_tr_mult

            # ZLAG Exit
            zlag_val = None
            if enable_zlag_exit:
                zlag_src = low if zlag_source == "low" else close
                zlag_val = zlag(zlag_src, zlag_period)

            # HMA Filter
            hma_val = hma(close, hma_length) if use_hma_filter else None

            # Choppiness Index Filter
            chop_val = choppiness_index(df, chop_length) if use_chop_filter else None

            # Momentum Filter
            mom_val = (close - close.shift(mom_length)) if use_mom_filter else None

            # SMA Filter
            sma_val = sma(close, sma_length) if use_sma_filter else None

            # TEMA Filter
            tema_val = tema(close, tema_length) if use_tema_filter else None

            # DMI Filter
            plus_di, minus_di, adx_val = dmi(df, dmi_length) if use_dmi_filter else (None, None, None)

            # Chandelier Exit
            ch_long_stop = None
            ch_short_stop = None
            if use_chandelier:
                ch_long_stop, ch_short_stop = chandelier_exit(df, lookback=ch_lookback, multiplier=ch_multiplier)

            strategy._cache = {
                "st_line": st_line,
                "st_dir": st_dir,
                "gauss_hband": gauss_hband,
                "zlag_val": zlag_val,
                "hma_val": hma_val,
                "chop_val": chop_val,
                "mom_val": mom_val,
                "sma_val": sma_val,
                "tema_val": tema_val,
                "plus_di": plus_di,
                "minus_di": minus_di,
                "ch_long_stop": ch_long_stop,
                "ch_short_stop": ch_short_stop,
                "close": close,
                "_bt_id": id(bt),
            }
            strategy._pending = []

        # --- Execute pending orders from previous bar (next-bar-open fill) ---
        if strategy._pending and i > 0:
            open_price = row["open"]
            for action in strategy._pending:
                if action == "entry_long" and enable_longs:
                    # Supertrend stop entry: fill at max(open, supertrend line)
                    st_entry = strategy._cache["st_line"].iloc[i-1]
                    fill_price = max(open_price, st_entry)
                    bt.buy(fill_price, reason="Supertrend_long")
                elif action == "entry_short" and enable_shorts:
                    bt.sell(open_price, reason="Short_exit_signal")
                elif action == "exit_long":
                    if bt.position_side == "long":
                        bt.close(open_price, reason="Gauss_ZLAG_exit")
                elif action == "exit_short":
                    if bt.position_side == "short":
                        bt.close(open_price, reason="Chandelier_exit")
            strategy._pending = []

        # --- Wait for warmup ---
        if i < warmup:
            return

        # --- Read cached indicators ---
        cache = strategy._cache
        c_now = row["close"]
        h_now = row["high"]
        l_now = row["low"]

        st_dir_now = cache["st_dir"].iloc[i]
        st_line_now = cache["st_line"].iloc[i]

        # --- CHANDELIER STOP LOSS (check on every bar) ---
        if use_chandelier and bt.position != 0:
            if bt.position_side == "long" and cache["ch_long_stop"] is not None:
                ch_stop = cache["ch_long_stop"].iloc[i]
                if not np.isnan(ch_stop):
                    bt.set_stop_loss(ch_stop)
            elif bt.position_side == "short" and cache["ch_short_stop"] is not None:
                ch_stop = cache["ch_short_stop"].iloc[i]
                if not np.isnan(ch_stop):
                    bt.set_stop_loss(ch_stop)

        # --- EXIT LOGIC (check first) ---
        # Gaussian Exit: close crosses under upper band
        gauss_exit = False
        if enable_gaussian_exit and cache["gauss_hband"] is not None:
            hband_now = cache["gauss_hband"].iloc[i]
            hband_prev = cache["gauss_hband"].iloc[i-1] if i > 0 else hband_now
            c_prev = cache["close"].iloc[i-1] if i > 0 else c_now
            if c_prev >= hband_prev and c_now < hband_now:
                gauss_exit = True

        # ZLAG Exit: close crosses under ZLAG value
        zlag_exit = False
        if enable_zlag_exit and cache["zlag_val"] is not None:
            zlag_now = cache["zlag_val"].iloc[i]
            zlag_prev = cache["zlag_val"].iloc[i-1] if i > 0 else zlag_now
            c_prev = cache["close"].iloc[i-1] if i > 0 else c_now
            if not np.isnan(zlag_now) and not np.isnan(zlag_prev):
                if c_prev >= zlag_prev and c_now < zlag_now:
                    zlag_exit = True

        short_condition = gauss_exit or zlag_exit

        if short_condition:
            if bt.position_side == "long":
                strategy._pending.append("exit_long")
            # Also enter short on exit signal (matching Pine: strategy.entry("Short", strategy.short))
            if enable_shorts:
                strategy._pending.append("entry_short")
            return

        # --- FILTER LOGIC ---
        # HMA filter
        filter_hma = True
        if use_hma_filter and cache["hma_val"] is not None:
            hma_now = cache["hma_val"].iloc[i]
            filter_hma = c_now > hma_now if not np.isnan(hma_now) else True

        # Choppiness filter
        filter_chop = True
        if use_chop_filter and cache["chop_val"] is not None:
            chop_now = cache["chop_val"].iloc[i]
            filter_chop = chop_now < chop_threshold if not np.isnan(chop_now) else True

        # Momentum filter
        filter_mom = True
        if use_mom_filter and cache["mom_val"] is not None:
            mom_now = cache["mom_val"].iloc[i]
            filter_mom = mom_now > 0 if not np.isnan(mom_now) else True

        # SMA / TEMA filters (OR logic between them)
        filter_sma = True
        if use_sma_filter and cache["sma_val"] is not None:
            sma_now = cache["sma_val"].iloc[i]
            filter_sma = c_now > sma_now if not np.isnan(sma_now) else True

        filter_tema = True
        if use_tema_filter and cache["tema_val"] is not None:
            tema_now = cache["tema_val"].iloc[i]
            filter_tema = c_now > tema_now if not np.isnan(tema_now) else True

        # OR logic: at least one of SMA/TEMA must pass (if both enabled)
        if use_sma_filter or use_tema_filter:
            sma_ok = filter_sma if use_sma_filter else False
            tema_ok = filter_tema if use_tema_filter else False
            filter_sma_tema = sma_ok or tema_ok
        else:
            filter_sma_tema = True

        # DMI filter (AND logic)
        filter_dmi = True
        if use_dmi_filter and cache["plus_di"] is not None:
            plus_now = cache["plus_di"].iloc[i]
            minus_now = cache["minus_di"].iloc[i]
            if not np.isnan(plus_now) and not np.isnan(minus_now):
                filter_dmi = plus_now > minus_now

        # All filters must pass
        all_filters_ok = filter_hma and filter_chop and filter_mom and filter_sma_tema and filter_dmi

        # --- ENTRY LOGIC ---
        # Long: Supertrend is bullish + all filters pass + flat position
        # Pine uses strategy.entry("Long", strategy.long, stop=entryStop)
        # This means: place a stop-buy order at the Supertrend line level
        # For simplicity: if Supertrend direction is up and filters pass, enter at next bar open
        if enable_longs and all_filters_ok and bt.position_side is None:
            # Supertrend is in uptrend mode
            if st_dir_now == 1:
                strategy._pending.append("entry_long")

    # Reset cache for fresh runs
    strategy._cache = None
    strategy._pending = []

    return strategy
