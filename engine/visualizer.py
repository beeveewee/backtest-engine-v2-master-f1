"""
Visualizer - Charts for backtest results.
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def plot_results(backtester, title="Backtest Results"):
    """Plot equity curve, price chart with trade markers."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                              gridspec_kw={"height_ratios": [2, 1, 1]})
    fig.suptitle(title, fontsize=14, fontweight="bold")

    data = backtester.data
    equity = backtester.equity_df

    # --- Price chart with trades ---
    ax1 = axes[0]
    ax1.plot(data.index, data["close"], color="#2196F3", linewidth=1, label="Price")
    ax1.set_ylabel("Price (USDT)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Plot trade entry/exit markers
    for trade in backtester.trades:
        if trade.side == "long":
            ax1.scatter(trade.entry_date, trade.entry_price, marker="^", color="green", s=80, zorder=5)
            ax1.scatter(trade.exit_date, trade.exit_price, marker="v", color="red", s=80, zorder=5)
        else:
            ax1.scatter(trade.entry_date, trade.entry_price, marker="v", color="red", s=80, zorder=5)
            ax1.scatter(trade.exit_date, trade.exit_price, marker="^", color="green", s=80, zorder=5)

    # --- Equity curve ---
    ax2 = axes[1]
    ax2.plot(equity.index, equity["equity"], color="#4CAF50", linewidth=1.5, label="Equity")
    ax2.axhline(y=backtester.initial_capital, color="gray", linestyle="--", alpha=0.5)
    ax2.set_ylabel("Equity ($)")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    # --- Drawdown ---
    ax3 = axes[2]
    peak = equity["equity"].cummax()
    drawdown = (equity["equity"] - peak) / peak * 100
    ax3.fill_between(drawdown.index, drawdown.values, 0, color="red", alpha=0.3)
    ax3.plot(drawdown.index, drawdown.values, color="red", linewidth=0.8)
    ax3.set_ylabel("Drawdown (%)")
    ax3.set_xlabel("Date")
    ax3.grid(True, alpha=0.3)

    # Format x-axis dates
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))

    plt.xticks(rotation=45)
    plt.tight_layout()
    output_path = "backtest_results.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Chart saved to {output_path}")
    plt.show(block=False)
    plt.pause(1)
    plt.close()
