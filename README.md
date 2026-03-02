# Backtest Engine V2 (F1 hardening pass)

This branch packages Eddie's `master` backtester with production-focused fixes:

## What changed

### Reliability
- **Robust timestamp parsing** across all runners (`engine/data_loader.py`)
  - Supports ISO datetime strings and unix epoch (s/ms/us/ns)
  - Fixes script crashes from `unit='s'` assumptions
- Optional dependency handling for CCXT with clear error messages
- Consistent OHLCV normalization (`open/high/low/close/volume`)

### Engine improvements
- `BacktesterV2` now supports:
  - **intrabar take-profit** checks (high/low based)
  - **pyramiding** (`max_pyramiding`)
  - bounded history windows to reduce per-bar overhead (`history_window`)
- `gaussian_channel.py` now uses engine-level intrabar TP handling
- `gaussian_channel_v4.py` now respects real open-trade count when pyramiding

### Validation and optimization tooling
- Added **walk-forward validation utilities** (`engine/walkforward.py`)
- Added **walk-forward runner** (`run_walkforward_gaussian.py`)
- Added **Optuna Bayesian optimizer runner** (`run_optuna_gaussian.py`)

### Reproducibility
- Added `requirements.txt` and `requirements-minimal.txt`
- Expanded `.gitignore` for generated artifacts

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run web app:

```bash
python web_app.py
# http://localhost:5050
```

Run core scripts:

```bash
python run_gaussian_backtest.py
python run_gaussian_optimizer.py
python run_cci_optimizer_v4.py
python run_cci_comparison.py
python run_walkforward_gaussian.py
python run_optuna_gaussian.py --trials 200
```

---

## Notes

- `run_optuna_gaussian.py` requires `optuna` (included in `requirements.txt`).
- If you only need baseline backtests, install `requirements-minimal.txt`.
- Existing strategy APIs remain backward-compatible.
