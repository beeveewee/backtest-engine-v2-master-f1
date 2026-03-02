"""
HTML Report Generator for Backtest Results.
Generates an interactive HTML file with charts and metrics.
Uses Plotly.js (loaded from CDN) for interactive charts.
"""

import json
import os
from datetime import datetime

import pandas as pd


def generate_html_report(backtester, title="Backtest Results", filename="backtest_report.html"):
    """
    Generate an interactive HTML report from a BacktesterV2 instance.

    Parameters
    ----------
    backtester : BacktesterV2
        Completed backtester with equity_df and trades.
    title : str
        Report title.
    filename : str
        Output HTML file path.
    """
    bt = backtester

    if not bt.trades:
        print("No trades to report.")
        return

    # --- Compute metrics ---
    total_trades = len(bt.trades)
    winners = [t for t in bt.trades if t.pnl > 0]
    losers = [t for t in bt.trades if t.pnl <= 0]
    win_rate = len(winners) / total_trades * 100 if total_trades > 0 else 0

    equity = bt.equity_df["equity"]
    peak = equity.cummax()
    drawdown_pct = ((equity - peak) / peak * 100)
    max_dd = drawdown_pct.min()

    final_eq = equity.iloc[-1]
    total_return = (final_eq - bt.initial_capital) / bt.initial_capital * 100

    loss_sum = sum(t.pnl for t in losers)
    win_sum = sum(t.pnl for t in winners)
    profit_factor = abs(win_sum / loss_sum) if loss_sum != 0 else float("inf")

    returns = equity.pct_change().dropna()
    import numpy as np
    # Estimate bars per year from data frequency
    idx = bt.data.index
    if len(idx) >= 2:
        median_delta = pd.Series(idx).diff().dropna().median()
        if pd.notna(median_delta) and median_delta.total_seconds() > 0:
            bars_per_year = 365.25 * 86400 / median_delta.total_seconds()
        else:
            bars_per_year = 365 * 6
    else:
        bars_per_year = 365 * 6
    sharpe = float((returns.mean() / returns.std() * np.sqrt(bars_per_year))) if returns.std() > 0 else 0.0

    long_trades = [t for t in bt.trades if t.side == "long"]
    short_trades = [t for t in bt.trades if t.side == "short"]
    long_pnl = sum(t.pnl for t in long_trades)
    short_pnl = sum(t.pnl for t in short_trades)

    avg_winner = float(np.mean([t.pnl for t in winners])) if winners else 0
    avg_loser = float(np.mean([t.pnl for t in losers])) if losers else 0
    best_trade = max(bt.trades, key=lambda t: t.pnl_pct)
    worst_trade = min(bt.trades, key=lambda t: t.pnl_pct)

    # Exit reason breakdown
    exit_reasons = {}
    for t in bt.trades:
        exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1

    # --- Prepare chart data ---
    # Equity curve
    eq_dates = [d.strftime("%Y-%m-%d %H:%M") for d in equity.index]
    eq_values = [round(float(v), 2) for v in equity.values]

    # Drawdown
    dd_values = [round(float(v), 2) for v in drawdown_pct.values]

    # Price data
    price_dates = [d.strftime("%Y-%m-%d %H:%M") for d in bt.data.index]
    price_open = [round(float(v), 2) for v in bt.data["open"].values]
    price_high = [round(float(v), 2) for v in bt.data["high"].values]
    price_low = [round(float(v), 2) for v in bt.data["low"].values]
    price_close = [round(float(v), 2) for v in bt.data["close"].values]

    # Trade markers
    long_entry_dates = []
    long_entry_prices = []
    short_entry_dates = []
    short_entry_prices = []
    exit_dates = []
    exit_prices = []
    exit_colors = []

    for t in bt.trades:
        if t.side == "long":
            long_entry_dates.append(t.entry_date.strftime("%Y-%m-%d %H:%M"))
            long_entry_prices.append(round(float(t.entry_price), 2))
        else:
            short_entry_dates.append(t.entry_date.strftime("%Y-%m-%d %H:%M"))
            short_entry_prices.append(round(float(t.entry_price), 2))

        exit_dates.append(t.exit_date.strftime("%Y-%m-%d %H:%M"))
        exit_prices.append(round(float(t.exit_price), 2))
        exit_colors.append("#0aff68" if t.pnl > 0 else "#ff0a5a")

    # Trade PnL distribution
    trade_pnls = [round(float(t.pnl_pct), 2) for t in bt.trades]

    # Cumulative PnL per trade
    cum_pnl = []
    running = 0
    for t in bt.trades:
        running += t.pnl
        cum_pnl.append(round(running, 2))

    # --- Build HTML ---
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            background: #1a1a2e;
            color: #e0e0e0;
            font-family: 'Segoe UI', Tahoma, sans-serif;
            padding: 20px;
        }}
        h1 {{
            text-align: center;
            color: #0aff68;
            font-size: 28px;
            margin-bottom: 5px;
        }}
        .subtitle {{
            text-align: center;
            color: #888;
            margin-bottom: 20px;
            font-size: 14px;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 12px;
            margin-bottom: 20px;
        }}
        .metric-card {{
            background: #16213e;
            border: 1px solid #333;
            border-radius: 8px;
            padding: 15px;
            text-align: center;
        }}
        .metric-card .label {{
            color: #888;
            font-size: 12px;
            text-transform: uppercase;
            margin-bottom: 5px;
        }}
        .metric-card .value {{
            font-size: 24px;
            font-weight: bold;
        }}
        .metric-card .value.green {{ color: #0aff68; }}
        .metric-card .value.red {{ color: #ff0a5a; }}
        .metric-card .value.yellow {{ color: #ffd700; }}
        .metric-card .value.white {{ color: #fff; }}
        .chart-container {{
            background: #16213e;
            border: 1px solid #333;
            border-radius: 8px;
            padding: 10px;
            margin-bottom: 15px;
        }}
        .chart-title {{
            color: #0aff68;
            font-size: 16px;
            font-weight: bold;
            padding: 5px 10px;
        }}
        .two-col {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
        }}
        .trade-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
            font-size: 13px;
        }}
        .trade-table th {{
            background: #0a0e27;
            color: #0aff68;
            padding: 8px;
            text-align: left;
            border-bottom: 2px solid #333;
        }}
        .trade-table td {{
            padding: 6px 8px;
            border-bottom: 1px solid #222;
        }}
        .trade-table tr:hover {{
            background: #1a1a3e;
        }}
        .win {{ color: #0aff68; }}
        .loss {{ color: #ff0a5a; }}
        @media (max-width: 768px) {{
            .two-col {{ grid-template-columns: 1fr; }}
        }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <div class="subtitle">
        {bt.data.index[0].strftime('%Y-%m-%d')} to {bt.data.index[-1].strftime('%Y-%m-%d')} |
        {len(bt.data)} candles | Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}
    </div>

    <!-- METRICS CARDS -->
    <div class="metrics-grid">
        <div class="metric-card">
            <div class="label">Total Return</div>
            <div class="value {'green' if total_return > 0 else 'red'}">{total_return:+.1f}%</div>
        </div>
        <div class="metric-card">
            <div class="label">Final Equity</div>
            <div class="value white">${final_eq:,.2f}</div>
        </div>
        <div class="metric-card">
            <div class="label">Max Drawdown</div>
            <div class="value red">{max_dd:.1f}%</div>
        </div>
        <div class="metric-card">
            <div class="label">Sharpe Ratio</div>
            <div class="value {'green' if sharpe > 1 else 'yellow' if sharpe > 0 else 'red'}">{sharpe:.2f}</div>
        </div>
        <div class="metric-card">
            <div class="label">Total Trades</div>
            <div class="value white">{total_trades}</div>
        </div>
        <div class="metric-card">
            <div class="label">Win Rate</div>
            <div class="value {'green' if win_rate > 50 else 'yellow' if win_rate > 40 else 'red'}">{win_rate:.1f}%</div>
        </div>
        <div class="metric-card">
            <div class="label">Profit Factor</div>
            <div class="value {'green' if profit_factor > 1.5 else 'yellow' if profit_factor > 1 else 'red'}">{profit_factor:.2f}</div>
        </div>
        <div class="metric-card">
            <div class="label">Avg Winner</div>
            <div class="value green">${avg_winner:+,.2f}</div>
        </div>
        <div class="metric-card">
            <div class="label">Avg Loser</div>
            <div class="value red">${avg_loser:+,.2f}</div>
        </div>
        <div class="metric-card">
            <div class="label">Best Trade</div>
            <div class="value green">{best_trade.pnl_pct:+.1f}%</div>
        </div>
        <div class="metric-card">
            <div class="label">Worst Trade</div>
            <div class="value red">{worst_trade.pnl_pct:+.1f}%</div>
        </div>
        <div class="metric-card">
            <div class="label">Long / Short P&L</div>
            <div class="value {'green' if long_pnl + short_pnl > 0 else 'red'}">${long_pnl:+.0f} / ${short_pnl:+.0f}</div>
        </div>
    </div>

    <!-- EQUITY CURVE -->
    <div class="chart-container">
        <div class="chart-title">Equity Curve</div>
        <div id="equityChart"></div>
    </div>

    <!-- DRAWDOWN -->
    <div class="chart-container">
        <div class="chart-title">Drawdown %</div>
        <div id="drawdownChart"></div>
    </div>

    <!-- PRICE + TRADES -->
    <div class="chart-container">
        <div class="chart-title">Price & Trade Signals</div>
        <div id="priceChart"></div>
    </div>

    <!-- TWO COLUMN: PnL Distribution + Cumulative -->
    <div class="two-col">
        <div class="chart-container">
            <div class="chart-title">Trade P&L Distribution (%)</div>
            <div id="pnlHist"></div>
        </div>
        <div class="chart-container">
            <div class="chart-title">Cumulative P&L per Trade</div>
            <div id="cumPnl"></div>
        </div>
    </div>

    <!-- EXIT REASONS -->
    <div class="chart-container">
        <div class="chart-title">Exit Reasons</div>
        <div id="exitPie"></div>
    </div>

    <!-- TRADE LOG -->
    <div class="chart-container">
        <div class="chart-title">Trade Log (Last 50)</div>
        <table class="trade-table">
            <thead>
                <tr>
                    <th>#</th><th>Side</th><th>Entry Date</th><th>Entry$</th>
                    <th>Exit Date</th><th>Exit$</th><th>P&L$</th><th>P&L%</th><th>Exit Reason</th>
                </tr>
            </thead>
            <tbody>
"""

    # Add last 50 trades to table
    for idx, t in enumerate(bt.trades[-50:], len(bt.trades) - min(50, len(bt.trades)) + 1):
        cls = "win" if t.pnl > 0 else "loss"
        html += f"""                <tr>
                    <td>{idx}</td>
                    <td class="{'green' if t.side == 'long' else 'red'}">{t.side.upper()}</td>
                    <td>{t.entry_date.strftime('%Y-%m-%d %H:%M')}</td>
                    <td>${t.entry_price:,.2f}</td>
                    <td>{t.exit_date.strftime('%Y-%m-%d %H:%M')}</td>
                    <td>${t.exit_price:,.2f}</td>
                    <td class="{cls}">${t.pnl:+,.2f}</td>
                    <td class="{cls}">{t.pnl_pct:+.2f}%</td>
                    <td>{t.exit_reason}</td>
                </tr>
"""

    html += f"""            </tbody>
        </table>
    </div>

    <script>
        const darkLayout = {{
            paper_bgcolor: '#16213e',
            plot_bgcolor: '#0a0e27',
            font: {{ color: '#e0e0e0', size: 12 }},
            margin: {{ l: 60, r: 20, t: 10, b: 40 }},
            xaxis: {{ gridcolor: '#222', linecolor: '#333' }},
            yaxis: {{ gridcolor: '#222', linecolor: '#333' }},
            legend: {{ bgcolor: 'rgba(0,0,0,0.5)', font: {{ color: '#e0e0e0' }} }},
        }};

        // --- Equity Curve ---
        Plotly.newPlot('equityChart', [{{
            x: {json.dumps(eq_dates)},
            y: {json.dumps(eq_values)},
            type: 'scatter',
            mode: 'lines',
            fill: 'tozeroy',
            fillcolor: 'rgba(10, 255, 104, 0.1)',
            line: {{ color: '#0aff68', width: 2 }},
            name: 'Equity'
        }}], {{...darkLayout, height: 300, yaxis: {{...darkLayout.yaxis, title: 'Equity ($)'}}}});

        // --- Drawdown ---
        Plotly.newPlot('drawdownChart', [{{
            x: {json.dumps(eq_dates)},
            y: {json.dumps(dd_values)},
            type: 'scatter',
            mode: 'lines',
            fill: 'tozeroy',
            fillcolor: 'rgba(255, 10, 90, 0.2)',
            line: {{ color: '#ff0a5a', width: 1.5 }},
            name: 'Drawdown'
        }}], {{...darkLayout, height: 250, yaxis: {{...darkLayout.yaxis, title: 'Drawdown (%)'}}}});

        // --- Price + Trades ---
        Plotly.newPlot('priceChart', [
            {{
                x: {json.dumps(price_dates)},
                open: {json.dumps(price_open)},
                high: {json.dumps(price_high)},
                low: {json.dumps(price_low)},
                close: {json.dumps(price_close)},
                type: 'candlestick',
                name: 'ETHUSD',
                increasing: {{ line: {{ color: '#0aff68' }} }},
                decreasing: {{ line: {{ color: '#ff0a5a' }} }},
            }},
            {{
                x: {json.dumps(long_entry_dates)},
                y: {json.dumps(long_entry_prices)},
                mode: 'markers',
                type: 'scatter',
                name: 'Long Entry',
                marker: {{ color: '#0aff68', size: 8, symbol: 'triangle-up' }}
            }},
            {{
                x: {json.dumps(short_entry_dates)},
                y: {json.dumps(short_entry_prices)},
                mode: 'markers',
                type: 'scatter',
                name: 'Short Entry',
                marker: {{ color: '#ff0a5a', size: 8, symbol: 'triangle-down' }}
            }},
            {{
                x: {json.dumps(exit_dates)},
                y: {json.dumps(exit_prices)},
                mode: 'markers',
                type: 'scatter',
                name: 'Exit',
                marker: {{ color: {json.dumps(exit_colors)}, size: 6, symbol: 'x' }}
            }}
        ], {{...darkLayout, height: 450, xaxis: {{...darkLayout.xaxis, rangeslider: {{visible: false}}}}}});

        // --- PnL Histogram ---
        Plotly.newPlot('pnlHist', [{{
            x: {json.dumps(trade_pnls)},
            type: 'histogram',
            marker: {{ color: 'rgba(10, 255, 104, 0.6)', line: {{ color: '#0aff68', width: 1 }} }},
            nbinsx: 30
        }}], {{...darkLayout, height: 300, xaxis: {{...darkLayout.xaxis, title: 'P&L %'}}, yaxis: {{...darkLayout.yaxis, title: 'Count'}}}});

        // --- Cumulative PnL ---
        Plotly.newPlot('cumPnl', [{{
            y: {json.dumps(cum_pnl)},
            type: 'scatter',
            mode: 'lines',
            fill: 'tozeroy',
            fillcolor: 'rgba(255, 215, 0, 0.1)',
            line: {{ color: '#ffd700', width: 2 }},
            name: 'Cumulative P&L'
        }}], {{...darkLayout, height: 300, xaxis: {{...darkLayout.xaxis, title: 'Trade #'}}, yaxis: {{...darkLayout.yaxis, title: 'Cumulative P&L ($)'}}}});

        // --- Exit Reasons Pie ---
        Plotly.newPlot('exitPie', [{{
            labels: {json.dumps(list(exit_reasons.keys()))},
            values: {json.dumps(list(exit_reasons.values()))},
            type: 'pie',
            textinfo: 'label+percent',
            marker: {{ colors: ['#0aff68', '#ff0a5a', '#ffd700', '#00bcd4', '#9c27b0', '#ff9800'] }},
            hole: 0.4,
        }}], {{...darkLayout, height: 300}});
    </script>
</body>
</html>"""

    with open(filename, "w", encoding="utf-8") as f:
        f.write(html)

    abs_path = os.path.abspath(filename)
    print(f"\nHTML Report saved to: {abs_path}")
    return abs_path
