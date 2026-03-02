"""
Technical Indicators - Pure pandas/numpy implementations.
No external TA library needed.
"""

import numpy as np
import pandas as pd


def sma(series, period):
    """Simple Moving Average."""
    return series.rolling(window=period).mean()


def ema(series, period):
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def rsi(series, period=14):
    """Relative Strength Index."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd(series, fast=12, slow=26, signal=9):
    """MACD - returns (macd_line, signal_line, histogram)."""
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def bollinger_bands(series, period=20, std_dev=2):
    """Bollinger Bands - returns (upper, middle, lower)."""
    middle = sma(series, period)
    std = series.rolling(window=period).std()
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    return upper, middle, lower


def atr(df, period=14):
    """Average True Range."""
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(window=period).mean()


def stochastic(df, k_period=14, d_period=3):
    """Stochastic Oscillator - returns (%K, %D)."""
    lowest_low = df["low"].rolling(window=k_period).min()
    highest_high = df["high"].rolling(window=k_period).max()
    k = 100 * (df["close"] - lowest_low) / (highest_high - lowest_low)
    d = k.rolling(window=d_period).mean()
    return k, d


def crossover(series_a, series_b):
    """Returns True where series_a crosses above series_b."""
    return (series_a > series_b) & (series_a.shift(1) <= series_b.shift(1))


def crossunder(series_a, series_b):
    """Returns True where series_a crosses below series_b."""
    return (series_a < series_b) & (series_a.shift(1) >= series_b.shift(1))


def true_range(df):
    """True Range series."""
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    return pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)


def hma(series, period):
    """Hull Moving Average — faster trend following with reduced lag."""
    import math
    half_period = max(1, int(period / 2))
    sqrt_period = max(1, int(math.sqrt(period)))
    wma_half = series.rolling(window=half_period).mean()
    wma_full = series.rolling(window=period).mean()
    diff = 2 * wma_half - wma_full
    return diff.rolling(window=sqrt_period).mean()


def tema(series, period):
    """Triple Exponential Moving Average."""
    ema1 = ema(series, period)
    ema2 = ema(ema1, period)
    ema3 = ema(ema2, period)
    return 3 * (ema1 - ema2) + ema3


def dmi(df, period=14):
    """Directional Movement Index — returns (+DI, -DI, ADX)."""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

    tr = true_range(df)

    atr_val = tr.ewm(alpha=1/period, min_periods=period).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr_val
    minus_di = 100 * minus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr_val

    dx = (plus_di - minus_di).abs() / (plus_di + minus_di) * 100
    adx = dx.ewm(alpha=1/period, min_periods=period).mean()

    return plus_di, minus_di, adx


def supertrend(df, period=10, multiplier=3.0):
    """
    Supertrend indicator — returns (supertrend_line, direction).
    direction: 1 = uptrend (bullish), -1 = downtrend (bearish)
    Matches TradingView's ta.supertrend().
    """
    hl2 = (df["high"] + df["low"]) / 2
    tr = true_range(df)
    atr_val = tr.ewm(alpha=1/period, min_periods=period).mean()

    up = hl2 - multiplier * atr_val
    dn = hl2 + multiplier * atr_val

    close = df["close"]
    n = len(df)
    st = np.zeros(n)
    direction = np.ones(n)  # 1 = up, -1 = down

    final_up = np.zeros(n)
    final_dn = np.zeros(n)

    for i in range(n):
        if i == 0:
            final_up[i] = up.iloc[i]
            final_dn[i] = dn.iloc[i]
            st[i] = final_up[i]
            direction[i] = 1
            continue

        # Ratchet up / dn bands
        if up.iloc[i] > final_up[i-1] or close.iloc[i-1] < final_up[i-1]:
            final_up[i] = up.iloc[i]
        else:
            final_up[i] = final_up[i-1]

        if dn.iloc[i] < final_dn[i-1] or close.iloc[i-1] > final_dn[i-1]:
            final_dn[i] = dn.iloc[i]
        else:
            final_dn[i] = final_dn[i-1]

        # Direction logic
        if direction[i-1] == 1:  # was uptrend
            if close.iloc[i] < final_up[i]:
                direction[i] = -1
                st[i] = final_dn[i]
            else:
                direction[i] = 1
                st[i] = final_up[i]
        else:  # was downtrend
            if close.iloc[i] > final_dn[i]:
                direction[i] = 1
                st[i] = final_up[i]
            else:
                direction[i] = -1
                st[i] = final_dn[i]

    st_series = pd.Series(st, index=df.index)
    dir_series = pd.Series(direction, index=df.index)
    return st_series, dir_series


def choppiness_index(df, period=14):
    """
    Choppiness Index — measures whether market is trending or choppy.
    Low values (<38.2) = trending. High values (>61.8) = choppy.
    Matches the Sweet v4.4.3 formula: 100 * log(SMA(TR, n) / TR[n]) / log(n)
    """
    tr = true_range(df)
    tr_sma = sma(tr, period)
    tr_lag = tr.shift(period)
    chop = 100 * np.log(tr_sma / tr_lag) / np.log(period)
    return chop


def super_smoother_3pole(series, length):
    """
    Super Smoother Filter (3-pole) — from Ehlers.
    Used in ZLAG exit calculation.
    """
    arg = np.pi / length
    a1 = np.exp(-arg)
    b1 = 2 * a1 * np.cos(1.738 * arg)
    c1 = a1 ** 2
    coef4 = c1 ** 2
    coef3 = -(c1 + b1 * c1)
    coef2 = b1 + c1
    coef1 = 1 - coef2 - coef3 - coef4

    vals = series.values.copy().astype(float)
    ssf = np.full(len(vals), np.nan)

    for i in range(len(vals)):
        if np.isnan(vals[i]):
            continue
        s1 = ssf[i-1] if i >= 1 and not np.isnan(ssf[i-1]) else vals[i]
        s2 = ssf[i-2] if i >= 2 and not np.isnan(ssf[i-2]) else (ssf[i-1] if i >= 1 and not np.isnan(ssf[i-1]) else vals[i])
        s3 = ssf[i-3] if i >= 3 and not np.isnan(ssf[i-3]) else (ssf[i-2] if i >= 2 and not np.isnan(ssf[i-2]) else vals[i])
        ssf[i] = coef1 * vals[i] + coef2 * s1 + coef3 * s2 + coef4 * s3

    return pd.Series(ssf, index=series.index)


def zlag(series, period):
    """
    Zero-Lag filter using double Super Smoother.
    ZLAG = 2 * SSF3(src, period) - SSF3(SSF3(src, period), period)
    """
    avg1 = super_smoother_3pole(series, period)
    avg2 = super_smoother_3pole(avg1, period)
    return 2.0 * avg1 - avg2


def chandelier_exit(df, lookback=22, multiplier=3.0):
    """
    Chandelier Exit — returns (long_stop, short_stop).
    long_stop = highest_high - mult * range
    short_stop = lowest_low + mult * range
    """
    hi = df["high"].rolling(window=lookback).max()
    lo = df["low"].rolling(window=lookback).min()
    rng = hi - lo
    long_stop = hi - multiplier * rng
    short_stop = lo + multiplier * rng
    return long_stop, short_stop


def ichimoku(df, tenkan_period=9, kijun_period=26, senkou_b_period=52, displacement=26):
    """
    Ichimoku Kinko Hyo — returns (tenkan, kijun, senkou_a, senkou_b, chikou).

    tenkan:   Conversion Line (Donchian midpoint over tenkan_period)
    kijun:    Base Line (Donchian midpoint over kijun_period)
    senkou_a: Leading Span A = (tenkan+kijun)/2, shifted forward by displacement
    senkou_b: Leading Span B = Donchian midpoint over senkou_b_period, shifted forward
    chikou:   Lagging Span = close shifted backward by displacement

    For backtesting: at bar i, senkou_a[i] / senkou_b[i] represent the cloud edge
    projected FROM bar i-displacement, which is the cloud value price encounters at bar i.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tenkan = (high.rolling(window=tenkan_period).max()
              + low.rolling(window=tenkan_period).min()) / 2

    kijun = (high.rolling(window=kijun_period).max()
             + low.rolling(window=kijun_period).min()) / 2

    senkou_a = ((tenkan + kijun) / 2).shift(displacement)

    senkou_b = ((high.rolling(window=senkou_b_period).max()
                 + low.rolling(window=senkou_b_period).min()) / 2).shift(displacement)

    chikou = close.shift(-displacement)

    return tenkan, kijun, senkou_a, senkou_b, chikou
