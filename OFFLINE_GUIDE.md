# Gaussian Channel Strategy - Offline Guide
# Everything you need to continue without AI assistance

## ============================================
## HOW TO RUN THE WEB APP
## ============================================

### Start the backtester GUI:
```
cd D:\Backtest_engine_V2.0
C:\Users\dumit\miniconda3\envs\backtest\python.exe web_app.py
```
Then open: http://localhost:5050

### Quick Backtest Tab:
- Adjust parameters on the left panel
- Click "Run Backtest" to see results
- Charts: Equity Curve, Drawdown, P&L Distribution, Cumulative P&L

### Grid Optimizer Tab:
- Click "Start Optimization"
- 4 phases: Core -> EMA -> RSI -> ATR Stops (~300 combinations)
- Results table fills in with top performers
- Best strategy equity curve shown at bottom

## ============================================
## BEST PARAMETERS FOUND SO FAR
## ============================================

These gave +567.59% return, -44% max drawdown, PF 1.33:

| Parameter | Value |
|---|---|
| Source | HLC3 |
| Poles | 4 |
| Sampling Period | 144 |
| TR Multiplier | 1.414 |
| Reduced Lag | ON |
| Fast Response | ON |
| EMA Filter | ON, Length 199 |
| RSI Filter | ON, Length 50, OB 70, OS 45 |
| ATR SL/TP | ON, ATR 14, SL 2.5x, TP 4.0x |
| Trailing Stop | ON, 3.0x ATR |

## ============================================
## PROJECT FILE STRUCTURE
## ============================================

```
D:\Backtest_engine_V2.0\
|
|-- web_app.py                          # Flask web GUI (main app) - port 5050
|-- run_gaussian_backtest.py            # Simple CLI backtest runner
|-- run_gaussian_optimizer.py           # CLI multi-phase optimizer
|
|-- engine\
|   |-- backtester_v2.py                # Core backtester engine
|   |-- data_loader.py                  # CSV/OHLCV data loading
|   |-- indicators.py                   # SMA, EMA, RSI, ATR, MACD, etc.
|   |-- html_report.py                  # Static HTML report generator
|
|-- strategies\
|   |-- gaussian_channel.py             # Python port of Pine Script strategy
|   |-- cci_trend_reactor.py            # Reference strategy (existing)
|   |-- cci_trend_reactor_v2.py         # Reference v2 (existing)
|
|-- data\
|   |-- INDEX_ETHUSD, 240.csv           # ETHUSD 4H data (17,782 candles, 2018-2026)
|   |-- ETH_USDT_4h.csv                # ETH 4H with volume column
|   |-- BTC_USDT_1d.csv                # BTC daily data
|
|-- Gaussian_Channel_Strategy_v6_IMPROVED.pine  # Improved Pine Script for TradingView
```

## ============================================
## PYTHON ENVIRONMENT
## ============================================

Python Path: C:\Users\dumit\miniconda3\envs\backtest\python.exe
Python Version: 3.11.14
Conda Env: backtest

### Activate environment:
```
conda activate backtest
```

### Required packages (already installed):
- flask
- pandas
- numpy
- plotly (for html_report.py only)

## ============================================
## CLI COMMANDS (without web GUI)
## ============================================

### Run single backtest:
```
C:\Users\dumit\miniconda3\envs\backtest\python.exe run_gaussian_backtest.py
```

### Run optimizer:
```
C:\Users\dumit\miniconda3\envs\backtest\python.exe run_gaussian_optimizer.py
```

### Generate HTML report:
After running backtest, it auto-generates backtest_report.html

## ============================================
## HOW TO MODIFY STRATEGY PARAMETERS
## ============================================

### In web_app.py:
The optimizer grid is defined around line 50-100. To change search ranges:
- `periods`: list of sampling periods to test
- `poles_list`: number of poles (2-9)
- `tr_mults`: TR multiplier values
- `ema_lengths`: EMA filter lengths
- `rsi_configs`: RSI length/overbought/oversold combinations
- `atr_configs`: ATR length/SL multiplier/TP multiplier combinations

### In strategies/gaussian_channel.py:
The `make_strategy()` function accepts all parameters:
- sampling_period, poles, tr_multiplier
- reduced_lag, fast_response
- use_ema_filter, ema_length
- use_rsi_filter, rsi_length, rsi_overbought, rsi_oversold
- use_atr_stops, atr_length, sl_multiplier, tp_multiplier
- use_trailing, trail_atr_mult
- source_type ('close', 'hlc3', 'hl2', 'ohlc4')

## ============================================
## HOW TO PORT TO TRADINGVIEW
## ============================================

Once you find optimal parameters from the Python optimizer:
1. Open TradingView chart: https://www.tradingview.com/chart/fO3gaSve/
2. Open the Pine Editor
3. Load: Gaussian_Channel_Strategy_v6_IMPROVED.pine
4. In Strategy Settings, update the Input values to match optimizer results
5. Compare TradingView results with Python results (they should be close)

Note: Small differences are normal due to:
- TradingView bar magnifier vs Python close-price execution
- Slight floating point differences in recursive filter
- TradingView commission model vs Python commission model

## ============================================
## SCORING FORMULA (Optimizer)
## ============================================

The optimizer uses risk-adjusted scoring:
```
score = (total_return / max(max_drawdown, 5)) * sqrt(win_rate) * log(max(profit_factor, 1.01))
```

This balances:
- High returns (numerator)
- Low drawdown (denominator - penalizes risky strategies)
- Good win rate (sqrt to smooth)
- High profit factor (log to prevent overfitting to single big winners)

## ============================================
## DATA FORMAT
## ============================================

INDEX_ETHUSD, 240.csv format:
```
time,open,high,low,close
2018-01-01 00:00:00,755.98,756.42,716.33,731.61
...
```
- No volume column (dummy volume added in code)
- 240 = 4 hour timeframe
- 17,782 total candles

To add new data:
1. Export from TradingView (or any source) as CSV
2. Ensure columns: time, open, high, low, close
3. Place in data/ folder
4. Update the filename in web_app.py line ~25 (DATA_FILE variable)

## ============================================
## TROUBLESHOOTING
## ============================================

### "Python not found":
Use full path: C:\Users\dumit\miniconda3\envs\backtest\python.exe

### Port 5050 already in use:
Change port in web_app.py at the very bottom: app.run(port=5051)

### Flask not installed:
```
C:\Users\dumit\miniconda3\envs\backtest\python.exe -m pip install flask
```

### Optimizer seems stuck:
Each combination takes ~1 second on 17,782 candles. 240 combos in Phase 1 = ~4 minutes.
Total 4 phases = ~8-10 minutes.

### Charts look wrong:
Hard refresh the browser: Ctrl+Shift+R
