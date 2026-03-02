"""
Live-Gaussian Channel Virtual4H v4.0 with Shorts and Pyramiding
Ported from Pine Script v6 to Python.

Signal logic (Pine Script):
  - longCondition:  crossover(close, hband) AND (position_size <= 0 OR opentrades < max_pyramiding)
  - shortCondition: crossunder(close, lband) AND (position_size >= 0 OR opentrades < max_pyramiding)
  - closeLong:      crossunder(close, hband)
  - closeShort:     crossover(close, lband)

  Pine uses 4 separate `if` blocks — all evaluated independently each bar.
  strategy.entry() auto-flips (closes opposite position + opens new).
  strategy.close() only closes the named position.

  With calc_on_order_fills=false, orders fill at NEXT bar's open.
"""

import numpy as np
import math


# ─── Binomial coefficients for N-pole recursive Gaussian filter ───
def _binom(n, k):
    if k < 0 or k > n:
        return 0
    return math.factorial(n) // (math.factorial(k) * math.factorial(n - k))


def _compute_gaussian_filter(src_arr, N, period):
    """
    Compute N-pole recursive Gaussian filter exactly matching Pine Script.
    Returns the filter array.
    """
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
    """Compute 1-pole filter with N-pole alpha for fast response mode."""
    length = len(src_arr)
    filt = np.zeros(length)
    for t in range(length):
        filt[t] = alpha * src_arr[t] + (1 - alpha) * (filt[t - 1] if t > 0 else 0)
    return filt


def make_strategy(
    # Gaussian filter parameters
    source_type="hlc3",
    poles=4,
    sampling_period=144,
    tr_multiplier=1.414,
    reduced_lag=False,
    fast_response=False,
    # Pyramiding
    max_pyramiding=1,
    # Trade direction
    enable_longs=True,
    enable_shorts=True,
):
    """
    Factory function for the Gaussian Channel V4.0 strategy.

    Returns a strategy function compatible with BacktesterV2.
    """

    def strategy(i, row, history, bt):
        # ── Pre-compute indicators on first call or when dataset changes ──
        if not hasattr(strategy, '_cache'):
            strategy._cache = {}

        if 'computed' not in strategy._cache or strategy._cache.get('_bt_id') is not id(bt):
            strategy._cache = {}
            strategy._pending = []
            df = bt.data  # Use FULL dataset for pre-computation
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

            # Lag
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

            # N-pole Gaussian filter on source
            filtn = _compute_gaussian_filter(srcdata, N, per)

            # N-pole Gaussian filter on TR
            filtntr = _compute_gaussian_filter(trdata, N, per)

            # 1-pole filter for fast response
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

            # Store
            strategy._cache['close'] = c
            strategy._cache['filt'] = filt
            strategy._cache['hband'] = hband
            strategy._cache['lband'] = lband
            strategy._cache['computed'] = True
            strategy._cache['_bt_id'] = id(bt)

        # ── Get cached values ──
        c = strategy._cache['close']
        hband = strategy._cache['hband']
        lband = strategy._cache['lband']

        if i < 2:
            return

        # ── Execute pending orders from PREVIOUS bar at THIS bar's open ──
        open_price = row['open']
        if not hasattr(strategy, '_pending'):
            strategy._pending = []

        if strategy._pending:
            actions = strategy._pending
            strategy._pending = []
            for action in actions:
                pos_now = bt.position_side
                if action == "entry_long":
                    bt.buy(open_price, "signal")
                elif action == "entry_short":
                    bt.sell(open_price, "signal")
                elif action == "close_long" and pos_now == "long":
                    bt.close(open_price, "signal")
                elif action == "close_short" and pos_now == "short":
                    bt.close(open_price, "signal")

        # ── Detect signals on THIS bar's close (queue for next bar) ──
        close_now = c[i]
        close_prev = c[i - 1]
        hband_now = hband[i]
        hband_prev = hband[i - 1]
        lband_now = lband[i]
        lband_prev = lband[i - 1]

        # Crossover/crossunder detection
        cross_over_hband = close_prev <= hband_prev and close_now > hband_now
        cross_under_lband = close_prev >= lband_prev and close_now < lband_now
        cross_under_hband = close_prev >= hband_prev and close_now < hband_now
        cross_over_lband = close_prev <= lband_prev and close_now > lband_now

        # Current position state (after any pending execution above)
        pos = bt.position_side
        open_trades = getattr(bt, "open_trades_count", (1 if pos is not None else 0))

        # Pine Script uses 4 SEPARATE if blocks — all evaluated independently.
        pending = []

        # Pine: if longCondition => strategy.entry("Long", strategy.long)
        if enable_longs and cross_over_hband:
            if pos != "long" or open_trades < max_pyramiding:
                pending.append("entry_long")

        # Pine: if shortCondition => strategy.entry("Short", strategy.short)
        if enable_shorts and cross_under_lband:
            if pos != "short" or open_trades < max_pyramiding:
                pending.append("entry_short")

        # Pine: if closeLongCondition => strategy.close("Long")
        if cross_under_hband:
            if pos == "long":
                pending.append("close_long")

        # Pine: if closeShortCondition => strategy.close("Short")
        if cross_over_lband:
            if pos == "short":
                pending.append("close_short")

        if pending:
            strategy._pending = pending

    return strategy
