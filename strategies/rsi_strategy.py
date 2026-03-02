"""
Strategy: RSI Mean Reversion
- Buy when RSI drops below oversold level (< 30)
- Sell when RSI rises above overbought level (> 70)
- Works best in ranging/sideways markets
"""

from engine.indicators import rsi


# Strategy parameters
RSI_PERIOD = 14
OVERSOLD = 30
OVERBOUGHT = 70


def strategy(i, row, history, bt):
    """RSI Mean Reversion strategy function."""
    if i < RSI_PERIOD + 1:
        return

    current_rsi = rsi(history["close"], RSI_PERIOD).iloc[-1]

    if current_rsi < OVERSOLD and bt.position == 0:
        bt.buy(row["close"])

    elif current_rsi > OVERBOUGHT and bt.position_side == "long":
        bt.close(row["close"])
