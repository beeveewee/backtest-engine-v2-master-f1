"""
Ultimate Gaussian Channel Strategy — Mean Reversion Edition
============================================================

Philosophy: BUY LOW at support, SELL HIGH at resistance.

Key Differences from V4.0:
  V4.0: crossover(close, upper_band) = buy AFTER breakout (buying high!)
  Ultimate: crossover(close, lower_band) = buy when bouncing FROM support (buying low!)

Signal Logic:
  Long entry:  price crosses ABOVE lower band (oversold bounce from support)
  Short entry: price crosses BELOW upper band (overbought rejection from resistance)
  Long exit:   price reaches midline/upper band (take profit) OR ATR stop
  Short exit:  price reaches midline/lower band (take profit) OR ATR stop

Filters (all optional, grid-searchable):
  1. Trend Filter:  Gaussian midline slope (filt > filt[1] = uptrend)
  2. RSI Filter:    oversold (<40) for longs, overbought (>60) for shorts
  3. Channel Width: skip narrow channels (consolidation = whipsaw)
  4. ATR Stop Loss: dynamic stops checked intra-bar on high/low
  5. Exit Modes:    "midline" or "opposite_band"

Compatible with BacktesterV2 and web_app.py.
"""

import numpy as np
import pandas as pd
import math


# ─── Binomial coefficients for N-pole recursive Gaussian filter ───
def _binom(n, k):
    if k < 0 or k > n:
        return 0
    return math.factorial(n) // (math.factorial(k) * math.factorial(n - k))


def _compute_gaussian_filter(src_arr, N, period):
    """N-pole recursive Gaussian filter — exact match to Pine Script."""
    length = len(src_arr)
    beta = (1 - math.cos(4 * math.asin(1) / period)) / (math.pow(1.414, 2.0 / N) - 1)
    alpha = -beta + math.sqrt(beta ** 2 + 2 * beta)

    filt = np.zeros(length)
    for t in range(length):
        filt[t] = (alpha ** N) * src_arr[t]
        for k in range(1, N + 1):
            if t - k >= 0:
                sign = (-1) ** (k + 1)
                coeff = _binom(N, k)
                filt[t] += sign * coeff * ((1 - alpha) ** k) * filt[t - k]
    return filt


def _compute_one_pole_filter(src_arr, alpha):
    """1-pole filter for fast response mode."""
    length = len(src_arr)
    filt = np.zeros(length)
    for t in range(length):
        filt[t] = alpha * src_arr[t] + (1 - alpha) * (filt[t - 1] if t > 0 else 0)
    return filt


def _compute_rsi(close_arr, period):
    """RSI computation on numpy array, returns numpy array."""
    n = len(close_arr)
    rsi_vals = np.full(n, 50.0)  # default to neutral
    if n < period + 1:
        return rsi_vals

    deltas = np.diff(close_arr, prepend=close_arr[0])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = np.mean(gains[1:period + 1])
    avg_loss = np.mean(losses[1:period + 1])

    for t in range(period + 1, n):
        avg_gain = (avg_gain * (period - 1) + gains[t]) / period
        avg_loss = (avg_loss * (period - 1) + losses[t]) / period

        if avg_loss == 0:
            rsi_vals[t] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi_vals[t] = 100.0 - (100.0 / (1.0 + rs))

    return rsi_vals


def _compute_atr(high, low, close, period):
    """ATR computation on numpy arrays, returns numpy array."""
    n = len(close)
    tr = np.zeros(n)
    for t in range(n):
        if t == 0:
            tr[t] = high[t] - low[t]
        else:
            tr[t] = max(high[t] - low[t],
                        abs(high[t] - close[t - 1]),
                        abs(low[t] - close[t - 1]))

    atr_vals = np.full(n, np.nan)
    if n >= period:
        atr_vals[period - 1] = np.mean(tr[:period])
        for t in range(period, n):
            atr_vals[t] = (atr_vals[t - 1] * (period - 1) + tr[t]) / period

    return atr_vals


def make_strategy(
    # ── Gaussian Channel parameters ──
    source_type="hlc3",
    poles=4,
    sampling_period=144,
    tr_multiplier=1.414,
    reduced_lag=False,
    fast_response=False,

    # ── Trend Filter ──
    use_trend_filter=True,

    # ── RSI Filter ──
    use_rsi_filter=True,
    rsi_period=14,
    rsi_long_threshold=40,       # long only when RSI < this (oversold)
    rsi_short_threshold=60,      # short only when RSI > this (overbought)

    # ── Channel Width Filter ──
    use_channel_width_filter=True,
    min_channel_width_pct=2.0,   # minimum band width as % of price

    # ── ATR Stop Loss ──
    use_atr_stops=True,
    atr_period=14,
    atr_stop_multiplier=2.0,

    # ── Exit Strategy ──
    exit_target="opposite_band",  # "midline" or "opposite_band"

    # ── Direction ──
    enable_longs=True,
    enable_shorts=True,
):
    """
    Factory: Ultimate Gaussian Channel strategy (mean reversion).
    Returns a strategy function compatible with BacktesterV2.
    """

    def strategy(i, row, history, bt):
        # ── Pre-compute all indicators on first call or when dataset changes ──
        if not hasattr(strategy, '_cache') or strategy._cache.get('_bt_id') is not id(bt):
            df = bt.data
            o = df['open'].values
            h = df['high'].values
            l = df['low'].values
            c = df['close'].values
            n = len(c)

            # Source
            if source_type == 'close':
                src = c.copy()
            elif source_type == 'hl2':
                src = (h + l) / 2.0
            elif source_type == 'ohlc4':
                src = (o + h + l + c) / 4.0
            else:  # hlc3
                src = (h + l + c) / 3.0

            # True Range
            tr_arr = np.zeros(n)
            for t in range(n):
                if t == 0:
                    tr_arr[t] = h[t] - l[t]
                else:
                    tr_arr[t] = max(h[t] - l[t],
                                    abs(h[t] - c[t - 1]),
                                    abs(l[t] - c[t - 1]))

            N = poles
            per = sampling_period

            # Beta / Alpha
            beta_val = (1 - math.cos(4 * math.asin(1) / per)) / (math.pow(1.414, 2.0 / N) - 1)
            alpha_val = -beta_val + math.sqrt(beta_val ** 2 + 2 * beta_val)
            lag = int((per - 1) / (2 * N))

            # Lag-reduced source and TR
            if reduced_lag:
                srcdata = np.zeros(n)
                trdata = np.zeros(n)
                for t in range(n):
                    lag_idx = t - lag if t - lag >= 0 else 0
                    srcdata[t] = src[t] + (src[t] - src[lag_idx])
                    trdata[t] = tr_arr[t] + (tr_arr[t] - tr_arr[lag_idx])
            else:
                srcdata = src.copy()
                trdata = tr_arr.copy()

            # N-pole Gaussian filter
            filtn = _compute_gaussian_filter(srcdata, N, per)
            filtntr = _compute_gaussian_filter(trdata, N, per)

            # Fast response mode
            if fast_response:
                filt1 = _compute_one_pole_filter(srcdata, alpha_val)
                filt1tr = _compute_one_pole_filter(trdata, alpha_val)
                filt = (filtn + filt1) / 2.0
                filttr = (filtntr + filt1tr) / 2.0
            else:
                filt = filtn
                filttr = filtntr

            # Bands
            hband = filt + filttr * tr_multiplier
            lband = filt - filttr * tr_multiplier

            # Channel width (normalized)
            cw = np.zeros(n)
            for t in range(n):
                if filt[t] > 0:
                    cw[t] = (hband[t] - lband[t]) / filt[t] * 100.0
                else:
                    cw[t] = 0.0

            # Gaussian slope
            fslope = np.zeros(n)
            for t in range(1, n):
                fslope[t] = filt[t] - filt[t - 1]

            # RSI
            rsi_vals = _compute_rsi(c, rsi_period)

            # ATR
            atr_vals = _compute_atr(h, l, c, atr_period)

            strategy._cache = {
                'close': c,
                'filt': filt,
                'hband': hband,
                'lband': lband,
                'cw': cw,
                'fslope': fslope,
                'rsi': rsi_vals,
                'atr': atr_vals,
                '_bt_id': id(bt),
            }

        # ── Guard: warmup ──
        cache = strategy._cache
        min_bars = max(sampling_period, rsi_period, atr_period) + poles + 5
        if i < min_bars:
            return

        # ── Current bar values ──
        c_now = cache['close'][i]
        c_prev = cache['close'][i - 1]
        hband_now = cache['hband'][i]
        hband_prev = cache['hband'][i - 1]
        lband_now = cache['lband'][i]
        lband_prev = cache['lband'][i - 1]
        filt_now = cache['filt'][i]
        fslope = cache['fslope'][i]
        cw = cache['cw'][i]
        rsi_val = cache['rsi'][i]
        atr_val = cache['atr'][i]

        # ── Mean Reversion Crossovers ──
        # Long: price bounces UP from lower band (buy at support)
        cross_above_lband = (c_prev <= lband_prev) and (c_now > lband_now)
        # Short: price rejects DOWN from upper band (sell at resistance)
        cross_below_hband = (c_prev >= hband_prev) and (c_now < hband_now)

        long_signal = cross_above_lband
        short_signal = cross_below_hband

        # ── Filter 1: Trend (Gaussian slope) ──
        if use_trend_filter:
            if fslope <= 0:
                long_signal = False   # no longs in downtrend
            if fslope >= 0:
                short_signal = False  # no shorts in uptrend

        # ── Filter 2: RSI ──
        if use_rsi_filter:
            if rsi_val >= rsi_long_threshold:
                long_signal = False   # not oversold enough
            if rsi_val <= rsi_short_threshold:
                short_signal = False  # not overbought enough

        # ── Filter 3: Channel Width ──
        if use_channel_width_filter:
            if cw < min_channel_width_pct:
                long_signal = False
                short_signal = False

        # ──────────────────────────────────────
        #  EXIT LOGIC (evaluate first)
        # ──────────────────────────────────────
        if bt.position_side == "long":
            should_exit = False
            exit_reason = "signal"

            # Reversal signal → close and flip
            if short_signal and enable_shorts:
                should_exit = True
                exit_reason = "Reversal"

            # Take profit at target
            elif exit_target == "midline":
                if c_now >= filt_now:
                    should_exit = True
                    exit_reason = "Midline TP"
            elif exit_target == "opposite_band":
                if c_now >= hband_now:
                    should_exit = True
                    exit_reason = "Upper Band TP"

            if should_exit:
                bt.close(c_now, exit_reason)
                # If reversal, also enter short below
                if exit_reason == "Reversal":
                    bt.sell(c_now, "Sell at Resistance")
                    if use_atr_stops and not np.isnan(atr_val):
                        bt.set_stop_loss(bt.entry_price + atr_stop_multiplier * atr_val)
                    return
            else:
                # Update ATR trailing stop
                if use_atr_stops and not np.isnan(atr_val) and bt.position > 0:
                    stop_price = bt.entry_price - atr_stop_multiplier * atr_val
                    bt.set_stop_loss(stop_price)

        elif bt.position_side == "short":
            should_exit = False
            exit_reason = "signal"

            # Reversal signal → close and flip
            if long_signal and enable_longs:
                should_exit = True
                exit_reason = "Reversal"

            # Take profit at target
            elif exit_target == "midline":
                if c_now <= filt_now:
                    should_exit = True
                    exit_reason = "Midline TP"
            elif exit_target == "opposite_band":
                if c_now <= lband_now:
                    should_exit = True
                    exit_reason = "Lower Band TP"

            if should_exit:
                bt.close(c_now, exit_reason)
                if exit_reason == "Reversal":
                    bt.buy(c_now, "Buy at Support")
                    if use_atr_stops and not np.isnan(atr_val):
                        bt.set_stop_loss(bt.entry_price - atr_stop_multiplier * atr_val)
                    return
            else:
                if use_atr_stops and not np.isnan(atr_val) and bt.position > 0:
                    stop_price = bt.entry_price + atr_stop_multiplier * atr_val
                    bt.set_stop_loss(stop_price)

        # ──────────────────────────────────────
        #  ENTRY LOGIC (only if flat)
        # ──────────────────────────────────────
        if bt.position == 0:
            if long_signal and enable_longs:
                bt.buy(c_now, "Buy at Support")
                if use_atr_stops and not np.isnan(atr_val):
                    bt.set_stop_loss(bt.entry_price - atr_stop_multiplier * atr_val)

            elif short_signal and enable_shorts:
                bt.sell(c_now, "Sell at Resistance")
                if use_atr_stops and not np.isnan(atr_val):
                    bt.set_stop_loss(bt.entry_price + atr_stop_multiplier * atr_val)

    return strategy
