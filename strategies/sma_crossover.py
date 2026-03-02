"""
Strategy: SMA Crossover
- Buy when fast SMA crosses above slow SMA
- Sell when fast SMA crosses below slow SMA
- Classic trend-following strategy
"""

from engine.indicators import sma, crossover, crossunder


# Strategy parameters (easy to tweak)
FAST_PERIOD = 20
SLOW_PERIOD = 50


def strategy(i, row, history, bt):
    """SMA Crossover strategy function."""
    # Need enough data for the slow SMA
    if i < SLOW_PERIOD:
        return

    close = history["close"]
    fast_sma = sma(close, FAST_PERIOD)
    slow_sma = sma(close, SLOW_PERIOD)

    # Check for crossover at current bar
    if crossover(fast_sma, slow_sma).iloc[-1]:
        bt.buy(row["close"])

    elif crossunder(fast_sma, slow_sma).iloc[-1]:
        bt.sell(row["close"])
