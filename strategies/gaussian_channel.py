"""
Strategy: Gaussian Channel [LagF]
Ported from Pine Script multi-pole recursive Gaussian filter.

The Gaussian Channel applies an N-pole recursive Gaussian filter to price
and True Range to create adaptive smoothed bands. Trend flips (filter rising
vs falling) generate long/short entries.

v2.0 enhancements:
- EMA trend filter (only long above EMA, short below)
- RSI overbought/oversold filter
- ATR-based stop loss, take profit, and trailing stop
- Reduced-lag and fast-response modes

The Gaussian filter is inherently recursive (each output depends on previous
outputs), so it MUST be computed iteratively bar-by-bar.
"""

import numpy as np
import pandas as pd
from math import cos, pi, sqrt, pow

from engine.indicators import ema, rsi, atr


# ---------------------------------------------------------------------------
# Binomial coefficients for N-pole Gaussian filter (hardcoded up to 9 poles)
# These correspond to the expansion of (1-alpha)^N via binomial theorem.
# coeff[k] is applied to filt[t-k] with alternating signs already baked in.
# ---------------------------------------------------------------------------

def _binomial_coefficients(n):
    """
    Return the binomial coefficients C(n, k) for k = 0..n.
    Used in the recursive Gaussian filter expansion.
    """
    coeffs = [0] * (n + 1)
    coeffs[0] = 1
    for i in range(1, n + 1):
        coeffs[i] = coeffs[i - 1] * (n - i + 1) // i
    return coeffs


# ---------------------------------------------------------------------------
# Core Gaussian filter (iterative, bar-by-bar)
# ---------------------------------------------------------------------------

def _compute_gaussian_filter(src, period, poles, reduced_lag=False, fast_response=False):
    """
    Compute N-pole recursive Gaussian filter on a numpy array.

    Parameters
    ----------
    src : np.ndarray
        Source price series (1-D).
    period : int
        Sampling period for the Gaussian filter.
    poles : int
        Number of poles (1-9). Higher = smoother.
    reduced_lag : bool
        If True, apply lag-reduction correction (2*filt - filt_of_filt).
    fast_response : bool
        If True, apply fast-response correction (filt + filt_delta * period/2).

    Returns
    -------
    np.ndarray
        Filtered series, same length as src. Leading values are NaN until
        the filter has warmed up.
    """
    n = len(src)
    poles = max(1, min(poles, 9))

    # --- Compute alpha ---
    # beta = (1 - cos(4*pi/period)) / (2^(2/poles) - 1)
    # alpha = -beta + sqrt(beta^2 + 2*beta)
    beta = (1.0 - cos(4.0 * pi / period)) / (pow(2.0, 2.0 / poles) - 1.0)
    alpha = -beta + sqrt(beta * beta + 2.0 * beta)

    # --- Binomial coefficients for (1 - alpha)^k terms ---
    binom = _binomial_coefficients(poles)

    # --- Iterative filter ---
    filt = np.full(n, np.nan)
    warmup = max(poles, period)

    # Find first valid (non-NaN) index in src
    first_valid = 0
    while first_valid < n and np.isnan(src[first_valid]):
        first_valid += 1
    if first_valid >= n:
        return filt

    start = max(first_valid, poles)

    # Seed the filter: use source value for first entries
    for j in range(first_valid, min(start + 1, n)):
        filt[j] = src[j]

    # Apply N-pole recursive Gaussian filter
    # Formula: filt[t] = alpha^N * src[t]
    #   + sum_{k=1}^{N} (-1)^(k+1) * C(N,k) * (1-alpha)^k * filt[t-k]
    alpha_n = pow(alpha, poles)

    for t in range(start + 1, n):
        if np.isnan(src[t]):
            filt[t] = filt[t - 1] if t > 0 and not np.isnan(filt[t - 1]) else np.nan
            continue

        val = alpha_n * src[t]
        for k in range(1, poles + 1):
            if t - k < 0 or np.isnan(filt[t - k]):
                # Not enough history yet; fall back to source
                val = src[t]
                break
            sign = (-1.0) ** (k + 1)
            val += sign * binom[k] * pow(1.0 - alpha, k) * filt[t - k]

        filt[t] = val

    # --- Reduced lag mode: 2 * filt - filt(filt) ---
    if reduced_lag:
        filt2 = _compute_gaussian_filter(filt, period, poles,
                                         reduced_lag=False, fast_response=False)
        for t in range(n):
            if not np.isnan(filt[t]) and not np.isnan(filt2[t]):
                filt[t] = 2.0 * filt[t] - filt2[t]

    # --- Fast response mode: filt + (filt - filt[1]) * period / 2 ---
    if fast_response:
        filt_copy = filt.copy()
        for t in range(1, n):
            if not np.isnan(filt_copy[t]) and not np.isnan(filt_copy[t - 1]):
                delta = filt_copy[t] - filt_copy[t - 1]
                filt[t] = filt_copy[t] + delta * (period / 2.0)

    return filt


# ---------------------------------------------------------------------------
# True Range computation (numpy)
# ---------------------------------------------------------------------------

def _true_range(high, low, close):
    """Compute True Range as numpy array."""
    n = len(close)
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    for t in range(1, n):
        hl = high[t] - low[t]
        hc = abs(high[t] - close[t - 1])
        lc = abs(low[t] - close[t - 1])
        tr[t] = max(hl, hc, lc)
    return tr


# ---------------------------------------------------------------------------
# Source selector
# ---------------------------------------------------------------------------

def _get_source(data, source_type):
    """
    Return a numpy array for the selected source type.

    Supported: 'close', 'open', 'high', 'low', 'hl2', 'hlc3', 'ohlc4'.
    """
    if source_type == "close":
        return data["close"].values.astype(np.float64)
    elif source_type == "open":
        return data["open"].values.astype(np.float64)
    elif source_type == "high":
        return data["high"].values.astype(np.float64)
    elif source_type == "low":
        return data["low"].values.astype(np.float64)
    elif source_type == "hl2":
        return ((data["high"] + data["low"]) / 2.0).values.astype(np.float64)
    elif source_type == "hlc3":
        return ((data["high"] + data["low"] + data["close"]) / 3.0).values.astype(np.float64)
    elif source_type == "ohlc4":
        return ((data["open"] + data["high"] + data["low"] + data["close"]) / 4.0).values.astype(np.float64)
    else:
        return data["close"].values.astype(np.float64)


# ---------------------------------------------------------------------------
# Pre-compute all indicators
# ---------------------------------------------------------------------------

def precompute(data, source_type, poles, sampling_period, tr_multiplier,
               reduced_lag, fast_response,
               use_ema_filter, ema_length,
               use_rsi_filter, rsi_length, rsi_ob, rsi_os,
               use_atr_stops, atr_length,
               use_trailing_stop):
    """
    Pre-compute the Gaussian channel and all auxiliary indicators on the
    full dataset. Returns a dict of numpy arrays / pandas Series.
    """
    close = data["close"]
    high_s = data["high"]
    low_s = data["low"]

    # --- Source and True Range as numpy arrays ---
    src = _get_source(data, source_type)
    high_np = data["high"].values.astype(np.float64)
    low_np = data["low"].values.astype(np.float64)
    close_np = data["close"].values.astype(np.float64)
    tr = _true_range(high_np, low_np, close_np)

    # --- Gaussian filter on source ---
    filt = _compute_gaussian_filter(src, sampling_period, poles,
                                    reduced_lag, fast_response)

    # --- Gaussian filter on True Range ---
    filt_tr = _compute_gaussian_filter(tr, sampling_period, poles,
                                       reduced_lag=False, fast_response=False)

    # --- Channel bands ---
    n = len(data)
    hband = np.full(n, np.nan)
    lband = np.full(n, np.nan)
    for t in range(n):
        if not np.isnan(filt[t]) and not np.isnan(filt_tr[t]):
            hband[t] = filt[t] + filt_tr[t] * tr_multiplier
            lband[t] = filt[t] - filt_tr[t] * tr_multiplier

    # --- Trend detection ---
    is_uptrend = np.full(n, False)
    is_downtrend = np.full(n, False)
    flip_to_green = np.full(n, False)
    flip_to_red = np.full(n, False)

    for t in range(1, n):
        if np.isnan(filt[t]) or np.isnan(filt[t - 1]):
            continue
        is_uptrend[t] = filt[t] > filt[t - 1]
        is_downtrend[t] = filt[t] < filt[t - 1]

    for t in range(1, n):
        flip_to_green[t] = is_uptrend[t] and not is_uptrend[t - 1]
        flip_to_red[t] = is_downtrend[t] and not is_downtrend[t - 1]

    indicators = {
        "filt": filt,
        "hband": hband,
        "lband": lband,
        "is_uptrend": is_uptrend,
        "is_downtrend": is_downtrend,
        "flip_to_green": flip_to_green,
        "flip_to_red": flip_to_red,
    }

    # --- EMA trend filter (from engine.indicators) ---
    if use_ema_filter:
        indicators["ema_filter"] = ema(close, ema_length)

    # --- RSI filter (from engine.indicators) ---
    if use_rsi_filter:
        indicators["rsi"] = rsi(close, rsi_length)

    # --- ATR for stops (from engine.indicators) ---
    if use_atr_stops or use_trailing_stop:
        indicators["atr"] = atr(data, atr_length)

    return indicators


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def make_strategy(
    # Gaussian filter parameters
    source_type="hlc3",
    poles=4,
    sampling_period=144,
    tr_multiplier=1.414,
    reduced_lag=False,
    fast_response=False,
    # EMA trend filter
    use_ema_filter=False,
    ema_length=200,
    # RSI filter
    use_rsi_filter=False,
    rsi_length=14,
    rsi_ob=70,
    rsi_os=30,
    # ATR stop loss / take profit
    use_atr_stops=False,
    atr_length=14,
    sl_mult=2.0,
    tp_mult=4.0,
    # Trailing stop
    use_trailing_stop=False,
    trail_mult=2.5,
    # Trade direction
    enable_longs=True,
    enable_shorts=True,
):
    """
    Factory for the Gaussian Channel strategy.

    Returns a strategy function compatible with BacktesterV2:
        strategy(i, row, history, bt)

    Parameters
    ----------
    source_type : str
        Price source: 'close', 'open', 'hl2', 'hlc3', 'ohlc4'.
    poles : int
        Number of Gaussian filter poles (1-9). Default 4.
    sampling_period : int
        Lookback period for Gaussian filter. Default 144.
    tr_multiplier : float
        Multiplier for the True Range channel width. Default 1.414.
    reduced_lag : bool
        Enable reduced-lag correction. Default False.
    fast_response : bool
        Enable fast-response mode. Default False.
    use_ema_filter : bool
        Enable EMA trend filter. Default False.
    ema_length : int
        EMA period for trend filter. Default 200.
    use_rsi_filter : bool
        Enable RSI overbought/oversold filter. Default False.
    rsi_length : int
        RSI period. Default 14.
    rsi_ob : int
        RSI overbought threshold (block longs above). Default 70.
    rsi_os : int
        RSI oversold threshold (block shorts below). Default 30.
    use_atr_stops : bool
        Enable ATR-based stop loss and take profit. Default False.
    atr_length : int
        ATR period for stops. Default 14.
    sl_mult : float
        ATR multiplier for stop loss distance. Default 2.0.
    tp_mult : float
        ATR multiplier for take profit distance. Default 4.0.
    use_trailing_stop : bool
        Enable ATR trailing stop. Default False.
    trail_mult : float
        ATR multiplier for trailing stop distance. Default 2.5.
    enable_longs : bool
        Allow long entries. Default True.
    enable_shorts : bool
        Allow short entries. Default True.
    """

    cache = {"ready": False, "_bt_id": None}

    def strategy(i, row, history, bt):
        # ----- Pre-compute on first call or when dataset changes -----
        if not cache["ready"] or cache["_bt_id"] is not id(bt):
            full_data = bt.data
            indicators = precompute(
                full_data, source_type, poles, sampling_period, tr_multiplier,
                reduced_lag, fast_response,
                use_ema_filter, ema_length,
                use_rsi_filter, rsi_length, rsi_ob, rsi_os,
                use_atr_stops, atr_length,
                use_trailing_stop,
            )
            cache.update(indicators)
            cache["ready"] = True
            cache["_bt_id"] = id(bt)

        # ----- Warmup guard -----
        min_bars = sampling_period + poles + 2
        if use_ema_filter:
            min_bars = max(min_bars, ema_length + 2)
        if use_rsi_filter:
            min_bars = max(min_bars, rsi_length + 2)
        if use_atr_stops or use_trailing_stop:
            min_bars = max(min_bars, atr_length + 2)
        if i < min_bars:
            return

        # ----- Read pre-computed signals -----
        long_signal = cache["flip_to_green"][i]
        short_signal = cache["flip_to_red"][i]

        # ----- EMA trend filter -----
        if use_ema_filter and "ema_filter" in cache:
            ema_val = cache["ema_filter"].iloc[i]
            if np.isnan(ema_val):
                return
            price_now = row["close"]
            if price_now < ema_val:
                long_signal = False   # Only long above EMA
            if price_now > ema_val:
                short_signal = False  # Only short below EMA

        # ----- RSI filter -----
        if use_rsi_filter and "rsi" in cache:
            rsi_val = cache["rsi"].iloc[i]
            if np.isnan(rsi_val):
                return
            if rsi_val > rsi_ob:
                long_signal = False   # Block overbought longs
            if rsi_val < rsi_os:
                short_signal = False  # Block oversold shorts

        price = row["close"]

        # ----- ATR value for stops -----
        atr_val = np.nan
        if (use_atr_stops or use_trailing_stop) and "atr" in cache:
            atr_val = cache["atr"].iloc[i]

        # ----- EXIT LOGIC -----
        if bt.position_side == "long":
            # Exit on opposite (bearish flip) signal
            if short_signal:
                bt.close(price, "Gaussian Flip Red")

            # Update stop / take-profit (backtester checks intrabar high/low)
            if bt.position > 0 and not np.isnan(atr_val):
                if use_trailing_stop:
                    trail_stop = price - trail_mult * atr_val
                    # Only move stop up, never down
                    if bt.stop_loss is None or trail_stop > bt.stop_loss:
                        bt.set_stop_loss(trail_stop)
                elif use_atr_stops:
                    bt.set_stop_loss(bt.entry_price - sl_mult * atr_val)

                if use_atr_stops:
                    bt.set_take_profit(bt.entry_price + tp_mult * atr_val)

        elif bt.position_side == "short":
            # Exit on opposite (bullish flip) signal
            if long_signal:
                bt.close(price, "Gaussian Flip Green")

            # Update stop / take-profit (backtester checks intrabar high/low)
            if bt.position > 0 and not np.isnan(atr_val):
                if use_trailing_stop:
                    trail_stop = price + trail_mult * atr_val
                    # Only move stop down (tighter), never up
                    if bt.stop_loss is None or trail_stop < bt.stop_loss:
                        bt.set_stop_loss(trail_stop)
                elif use_atr_stops:
                    bt.set_stop_loss(bt.entry_price + sl_mult * atr_val)

                if use_atr_stops:
                    bt.set_take_profit(bt.entry_price - tp_mult * atr_val)

        # ----- ENTRY LOGIC -----
        if long_signal and enable_longs and bt.position == 0:
            bt.buy(price, "Gaussian Flip Green")
            if (use_atr_stops or use_trailing_stop) and not np.isnan(atr_val):
                bt.set_stop_loss(bt.entry_price - sl_mult * atr_val)
            if use_atr_stops and not np.isnan(atr_val):
                bt.set_take_profit(bt.entry_price + tp_mult * atr_val)

        elif short_signal and enable_shorts and bt.position == 0:
            bt.sell(price, "Gaussian Flip Red")
            if (use_atr_stops or use_trailing_stop) and not np.isnan(atr_val):
                bt.set_stop_loss(bt.entry_price + sl_mult * atr_val)
            if use_atr_stops and not np.isnan(atr_val):
                bt.set_take_profit(bt.entry_price - tp_mult * atr_val)

    return strategy


# ---------------------------------------------------------------------------
# Default strategy instance (bare Gaussian channel, no filters)
# ---------------------------------------------------------------------------
strategy = make_strategy()
