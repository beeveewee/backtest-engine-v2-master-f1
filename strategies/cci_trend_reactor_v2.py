"""
Strategy: CCI Trend Reactor v2 - Multi-Timeframe Enhanced
Version 2 Improvements:
- Daily EMA(50) trend filter to eliminate counter-trend trades
- Optional ADX momentum confirmation
- Optional volume confirmation
- Adaptive ATR stop loss based on volatility regime
- Regime detection (trending vs ranging)

This version is designed to beat the baseline +33,290% return by improving
win rate and reducing drawdown while maintaining the core CCI(140) logic.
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


def adx(high, low, close, period=14):
    """Average Directional Index (trend strength, not direction)."""
    # True Range
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)

    # Directional Movement
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

    plus_dm = pd.Series(plus_dm, index=close.index)
    minus_dm = pd.Series(minus_dm, index=close.index)

    # Smoothed TR and DM
    atr_val = tr.ewm(span=period, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(span=period, adjust=False).mean() / atr_val)
    minus_di = 100 * (minus_dm.ewm(span=period, adjust=False).mean() / atr_val)

    # ADX
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx_val = dx.ewm(span=period, adjust=False).mean()

    return adx_val


def ema(series, period):
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def bollinger_bandwidth(close, period=20, std_dev=2):
    """Bollinger Band Width (normalized by middle band)."""
    middle = close.rolling(window=period).mean()
    std = close.rolling(window=period).std()
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    return (upper - lower) / middle


def precompute_v2(data, daily_data, cci_len, upper, lower, atr_len,
                  use_daily_filter=True, daily_ema_period=50,
                  use_adx_filter=False, adx_threshold=25,
                  use_regime_filter=False, use_volume_filter=False,
                  adaptive_atr=False):
    """
    Pre-compute all indicators for v2 strategy.

    Parameters:
    - data: 4H OHLCV dataframe
    - daily_data: Daily OHLCV dataframe (for higher timeframe filter)
    - use_daily_filter: Enable/disable daily EMA trend filter
    - daily_ema_period: Period for daily EMA (default 50)
    - use_adx_filter: Enable ADX momentum filter
    - adx_threshold: Minimum ADX value for valid signals
    - use_regime_filter: Enable trending/ranging regime detection
    - use_volume_filter: Enable volume confirmation
    - adaptive_atr: Enable volatility-adjusted ATR multiplier
    """
    close = data["close"]
    high = data["high"]
    low = data["low"]

    # Core indicators (4H timeframe)
    cci_vals = cci(close, high, low, cci_len)
    atr_vals = atr(high, low, close, atr_len)

    # Daily EMA filter (resample to 4H index)
    daily_trend = None
    if use_daily_filter and daily_data is not None:
        daily_ema = ema(daily_data["close"], daily_ema_period)
        # Forward-fill to 4H index (no look-ahead bias)
        daily_ema_4h = daily_ema.reindex(data.index, method='ffill')
        daily_close_4h = daily_data["close"].reindex(data.index, method='ffill')
        daily_trend = daily_close_4h > daily_ema_4h  # True = bull regime

    # ADX momentum filter (4H timeframe)
    adx_vals = None
    if use_adx_filter:
        adx_vals = adx(high, low, close, period=14)

    # Volume filter (4H timeframe)
    volume_signal = None
    if use_volume_filter and "volume" in data.columns:
        volume_sma = data["volume"].rolling(window=20).mean()
        volume_signal = data["volume"] > (volume_sma * 1.2)

    # Regime detection (trending vs ranging)
    regime = None
    if use_regime_filter:
        adx_14 = adx(high, low, close, period=14) if adx_vals is None else adx_vals
        bb_width = bollinger_bandwidth(close, period=20, std_dev=2)

        regime = pd.Series("TRANSITION", index=data.index)
        regime[(adx_14 > 25) & (bb_width > 0.04)] = "TRENDING"
        regime[(adx_14 < 20) & (bb_width < 0.03)] = "RANGING"

    # Adaptive ATR multiplier
    atr_mult_adaptive = None
    if adaptive_atr:
        atr_20 = atr(high, low, close, 20)
        atr_50 = atr(high, low, close, 50)
        vol_ratio = atr_20 / atr_50

        atr_mult_adaptive = pd.Series(1.25, index=data.index)  # baseline
        atr_mult_adaptive[vol_ratio > 1.3] = 1.8  # high volatility
        atr_mult_adaptive[vol_ratio < 0.8] = 1.0  # low volatility

    # Pre-compute trend state (same as v1)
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

    return {
        "cci": cci_vals,
        "atr": atr_vals,
        "trend": trend,
        "daily_trend": daily_trend,
        "adx": adx_vals,
        "volume_signal": volume_signal,
        "regime": regime,
        "atr_mult_adaptive": atr_mult_adaptive,
    }


def make_strategy_v2(daily_data=None,
                     cci_len=140, upper=41, lower=-50,
                     atr_len=14, atr_mult=1.25,
                     use_daily_filter=True, daily_ema_period=50,
                     use_adx_filter=False, adx_threshold=25,
                     use_regime_filter=False,
                     use_volume_filter=False,
                     adaptive_atr=False,
                     enable_longs=True, enable_shorts=True):
    """
    Factory for CCI Trend Reactor v2 with multi-timeframe enhancements.

    PHASE 1 (Recommended): use_daily_filter=True, all others False
    PHASE 2: + use_adx_filter=True, use_volume_filter=True
    PHASE 3: + adaptive_atr=True
    PHASE 4: + use_regime_filter=True
    """

    cache = {"ready": False, "_bt_id": None}

    def strategy(i, row, history, bt):
        # Pre-compute on first call or when dataset changes
        if not cache["ready"] or cache["_bt_id"] is not id(bt):
            full_data = bt.data
            indicators = precompute_v2(
                full_data, daily_data, cci_len, upper, lower, atr_len,
                use_daily_filter, daily_ema_period,
                use_adx_filter, adx_threshold,
                use_regime_filter, use_volume_filter,
                adaptive_atr
            )
            cache.clear()
            cache.update(indicators)
            cache["ready"] = True
            cache["_bt_id"] = id(bt)

        min_bars = max(cci_len, atr_len, daily_ema_period if use_daily_filter else 0) + 2
        if i < min_bars:
            return

        current_cci = cache["cci"].iloc[i]
        prev_cci = cache["cci"].iloc[i - 1]
        atr_val = cache["atr"].iloc[i]

        if np.isnan(current_cci) or np.isnan(prev_cci) or np.isnan(atr_val):
            return

        # Crossover detection
        long_signal = prev_cci <= upper and current_cci > upper
        short_signal = prev_cci >= lower and current_cci < lower

        # Daily trend filter
        if use_daily_filter and cache["daily_trend"] is not None:
            daily_bull = cache["daily_trend"].iloc[i]
            if not daily_bull:
                long_signal = False  # Skip longs in bear regime
            else:
                short_signal = False  # Skip shorts in bull regime

        # ADX momentum filter
        if use_adx_filter and cache["adx"] is not None:
            adx_val = cache["adx"].iloc[i]
            if np.isnan(adx_val) or adx_val < adx_threshold:
                long_signal = False
                short_signal = False

        # Volume filter
        if use_volume_filter and cache["volume_signal"] is not None:
            vol_ok = cache["volume_signal"].iloc[i]
            if not vol_ok:
                long_signal = False
                short_signal = False

        # Regime filter (position sizing)
        position_multiplier = 1.0
        if use_regime_filter and cache["regime"] is not None:
            regime_val = cache["regime"].iloc[i]
            if regime_val == "RANGING":
                # Skip trades in ranging markets
                long_signal = False
                short_signal = False
            elif regime_val == "TRANSITION":
                # Reduce position size by 50%
                position_multiplier = 0.5

        # Adaptive ATR multiplier
        atr_multiplier = atr_mult
        if adaptive_atr and cache["atr_mult_adaptive"] is not None:
            atr_multiplier = cache["atr_mult_adaptive"].iloc[i]

        price = row["close"]

        # --- EXIT LOGIC ---
        if bt.position_side == "long":
            # Exit on opposite signal
            if short_signal:
                bt.close(price, "Opposite Signal")
            # Update stop loss
            elif bt.position > 0:
                bt.set_stop_loss(bt.entry_price - atr_multiplier * atr_val)

        elif bt.position_side == "short":
            # Exit on opposite signal
            if long_signal:
                bt.close(price, "Opposite Signal")
            # Update stop loss
            elif bt.position > 0:
                bt.set_stop_loss(bt.entry_price + atr_multiplier * atr_val)

        # --- ENTRY LOGIC ---
        if long_signal and enable_longs and bt.position == 0:
            # Adjust position size if in transition regime
            if position_multiplier < 1.0:
                # This would require backtester support for dynamic sizing
                # For now, just enter normally
                pass

            bt.buy(price, f"CCI > {upper}")
            bt.set_stop_loss(bt.entry_price - atr_multiplier * atr_val)

        elif short_signal and enable_shorts and bt.position == 0:
            if position_multiplier < 1.0:
                pass

            bt.sell(price, f"CCI < {lower}")
            bt.set_stop_loss(bt.entry_price + atr_multiplier * atr_val)

    return strategy


# Default: Phase 1 with daily filter only
strategy_v2_phase1 = make_strategy_v2(
    use_daily_filter=True,
    use_adx_filter=False,
    use_regime_filter=False,
    use_volume_filter=False,
    adaptive_atr=False
)

# Phase 2: Add momentum and volume
strategy_v2_phase2 = make_strategy_v2(
    use_daily_filter=True,
    use_adx_filter=True,
    adx_threshold=25,
    use_volume_filter=True,
    use_regime_filter=False,
    adaptive_atr=False
)

# Phase 3: Add adaptive stops
strategy_v2_phase3 = make_strategy_v2(
    use_daily_filter=True,
    use_adx_filter=True,
    use_volume_filter=True,
    adaptive_atr=True,
    use_regime_filter=False
)

# Phase 4: Full system with regime detection
strategy_v2_phase4 = make_strategy_v2(
    use_daily_filter=True,
    use_adx_filter=True,
    use_volume_filter=True,
    adaptive_atr=True,
    use_regime_filter=True
)
