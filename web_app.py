"""
Strategy Backtester — Interactive Web GUI
==========================================
Run: python web_app.py
Open: http://localhost:5050

Strategies:
- RSI(2) Mean Reversion (Larry Connors) — simple, proven, 75%+ win rate
- Ultimate (Gaussian Channel Mean Reversion)
- V4.0 (Gaussian Channel Breakout)
"""

import sys
import os
import json
import time
import math
import itertools
import threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np

try:
    from flask import Flask, render_template_string, request, jsonify
except Exception as exc:
    raise RuntimeError("Flask is required for web_app.py. Install with `pip install flask`.") from exc

from engine.data_loader import load_csv
from engine.backtester_v2 import BacktesterV2
from strategies.gaussian_channel_v4 import make_strategy as make_strategy_v4
from strategies.gaussian_channel_ultimate import make_strategy as make_strategy_ultimate
from strategies.rsi2_mean_reversion import make_strategy as make_strategy_rsi2
from strategies.sweet_v4 import make_strategy as make_strategy_sweet
from strategies.ichimoku_advanced import make_strategy as make_strategy_ichimoku
from strategies.altcoin_trend_tanker import make_strategy as make_strategy_tanker

# ============================================================
# LOAD DATA ONCE AT STARTUP
# ============================================================
print("Loading ETHUSD 4H data...")
df_global = load_csv("data/INDEX_ETHUSD, 240.csv", start="2018-01-01")
print(f"Loaded {len(df_global)} candles: {df_global.index[0]} -> {df_global.index[-1]}")

# ============================================================
# FLASK APP
# ============================================================
app = Flask(__name__)

# Global state for optimizer
optimizer_state = {
    "running": False,
    "progress": 0,
    "total": 0,
    "phase": "",
    "results": [],
    "best": None,
    "log": [],
    "stop_requested": False,
}


def run_backtest_with_params(params):
    """Run a single backtest and return metrics dict."""
    try:
        strategy_type = params.get("strategy", "rsi2")

        if strategy_type == "v4":
            valid_keys = {"source_type", "poles", "sampling_period", "tr_multiplier",
                          "reduced_lag", "fast_response", "max_pyramiding",
                          "enable_longs", "enable_shorts"}
            clean_params = {k: v for k, v in params.items() if k in valid_keys}
            strat = make_strategy_v4(**clean_params)
        elif strategy_type == "ultimate":
            valid_keys = {
                "source_type", "poles", "sampling_period", "tr_multiplier",
                "reduced_lag", "fast_response",
                "use_trend_filter", "use_rsi_filter", "rsi_period",
                "rsi_long_threshold", "rsi_short_threshold",
                "use_channel_width_filter", "min_channel_width_pct",
                "use_atr_stops", "atr_period", "atr_stop_multiplier",
                "exit_target", "enable_longs", "enable_shorts",
            }
            clean_params = {k: v for k, v in params.items() if k in valid_keys}
            strat = make_strategy_ultimate(**clean_params)
        elif strategy_type == "ichimoku":
            valid_keys = {
                "tenkan_period", "kijun_period", "senkou_b_period", "displacement",
                "require_tk_cross", "require_price_vs_cloud", "require_cloud_color",
                "require_chikou_confirm", "require_kijun_slope",
                "enable_rsi_filter", "rsi_period", "rsi_long_threshold",
                "rsi_short_threshold", "rsi_overbought", "rsi_oversold",
                "enable_adx_filter", "adx_period", "adx_threshold",
                "exit_on_tk_cross", "exit_on_cloud_break",
                "exit_on_kijun_break", "exit_on_kumo_twist",
                "use_kijun_stop", "use_atr_stop", "atr_period",
                "atr_stop_mult", "use_atr_tp", "atr_tp_mult",
                "enable_longs", "enable_shorts",
            }
            clean_params = {k: v for k, v in params.items() if k in valid_keys}
            strat = make_strategy_ichimoku(**clean_params)
        elif strategy_type == "sweet":
            valid_keys = {
                "st_length", "st_multiplier",
                "enable_gaussian_exit", "gauss_period", "gauss_poles",
                "gauss_tr_mult", "gauss_reduced_lag",
                "enable_zlag_exit", "zlag_period", "zlag_source",
                "use_hma_filter", "hma_length",
                "use_chop_filter", "chop_length", "chop_threshold",
                "use_mom_filter", "mom_length",
                "use_sma_filter", "sma_length",
                "use_tema_filter", "tema_length",
                "use_dmi_filter", "dmi_length",
                "use_chandelier", "ch_lookback", "ch_multiplier",
                "enable_longs", "enable_shorts",
            }
            clean_params = {k: v for k, v in params.items() if k in valid_keys}
            strat = make_strategy_sweet(**clean_params)
        elif strategy_type == "tanker":
            valid_keys = {
                "don_len", "exit_ema_len",
                "use_atr_stop", "atr_len", "atr_mult",
                "enable_longs", "enable_shorts",
            }
            clean_params = {k: v for k, v in params.items() if k in valid_keys}
            strat = make_strategy_tanker(**clean_params)
        else:  # rsi2
            valid_keys = {
                "rsi_period", "rsi_long_threshold", "rsi_short_threshold",
                "trend_sma_period", "exit_sma_period",
                "use_atr_stop", "atr_period", "atr_stop_mult",
                "enable_longs", "enable_shorts",
            }
            clean_params = {k: v for k, v in params.items() if k in valid_keys}
            strat = make_strategy_rsi2(**clean_params)

        bt = BacktesterV2(
            df_global.copy(),
            initial_capital=100,
            commission_pct=0.045,
            slippage_pct=0.0,
            slippage_ticks=3,
            tick_size=0.01,
            max_pyramiding=max(1, int(params.get("max_pyramiding", 1))),
            history_window=512,
        )
        bt.run(strat, silent=True)

        if not bt.trades:
            return None

        total_trades = len(bt.trades)
        winners = [t for t in bt.trades if t.pnl > 0]
        losers = [t for t in bt.trades if t.pnl <= 0]
        win_rate = len(winners) / total_trades * 100

        equity = bt.equity_df["equity"]
        peak = equity.cummax()
        dd_pct = ((equity - peak) / peak * 100)
        max_dd = float(dd_pct.min())

        final_eq = float(equity.iloc[-1])
        total_return = (final_eq - 100) / 100 * 100

        loss_sum = sum(t.pnl for t in losers)
        win_sum = sum(t.pnl for t in winners)
        profit_factor = abs(win_sum / loss_sum) if loss_sum != 0 else 99.9

        returns = equity.pct_change().dropna()
        sharpe = float((returns.mean() / returns.std() * np.sqrt(365 * 6))) if returns.std() > 0 else 0.0

        long_trades = [t for t in bt.trades if t.side == "long"]
        short_trades = [t for t in bt.trades if t.side == "short"]

        avg_winner = float(np.mean([t.pnl for t in winners])) if winners else 0
        avg_loser = float(np.mean([t.pnl for t in losers])) if losers else 0

        best_trade = max(bt.trades, key=lambda t: t.pnl_pct)
        worst_trade = min(bt.trades, key=lambda t: t.pnl_pct)

        exit_reasons = {}
        for t in bt.trades:
            exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1

        # Chart data (subsample for performance)
        step = max(1, len(equity) // 2000)
        eq_dates = [d.strftime("%Y-%m-%d %H:%M") for d in equity.index[::step]]
        eq_values = [round(float(v), 2) for v in equity.values[::step]]
        dd_values = [round(float(v), 2) for v in dd_pct.values[::step]]

        # Trade markers
        trade_list = []
        for t in bt.trades:
            trade_list.append({
                "side": t.side,
                "entry_date": t.entry_date.strftime("%Y-%m-%d %H:%M"),
                "entry_price": round(float(t.entry_price), 2),
                "exit_date": t.exit_date.strftime("%Y-%m-%d %H:%M"),
                "exit_price": round(float(t.exit_price), 2),
                "pnl": round(float(t.pnl), 2),
                "pnl_pct": round(float(t.pnl_pct), 2),
                "exit_reason": t.exit_reason,
            })

        # Cumulative PnL
        cum_pnl = []
        running = 0
        for t in bt.trades:
            running += t.pnl
            cum_pnl.append(round(running, 2))

        # Date info
        data_start = bt.data.index[0].strftime("%Y-%m-%d")
        data_end = bt.data.index[-1].strftime("%Y-%m-%d")
        first_trade_date = bt.trades[0].entry_date.strftime("%Y-%m-%d")
        last_trade_date = bt.trades[-1].exit_date.strftime("%Y-%m-%d")

        return {
            "total_return": round(total_return, 2),
            "max_drawdown": round(max_dd, 2),
            "total_trades": total_trades,
            "win_rate": round(win_rate, 1),
            "profit_factor": round(min(profit_factor, 99.9), 2),
            "sharpe": round(sharpe, 2),
            "final_equity": round(final_eq, 2),
            "long_trades": len(long_trades),
            "short_trades": len(short_trades),
            "long_pnl": round(sum(t.pnl for t in long_trades), 2),
            "short_pnl": round(sum(t.pnl for t in short_trades), 2),
            "avg_winner": round(avg_winner, 2),
            "avg_loser": round(avg_loser, 2),
            "best_trade": round(float(best_trade.pnl_pct), 2),
            "worst_trade": round(float(worst_trade.pnl_pct), 2),
            "exit_reasons": exit_reasons,
            "equity_dates": eq_dates,
            "equity_values": eq_values,
            "drawdown_values": dd_values,
            "trades": trade_list,
            "cum_pnl": cum_pnl,
            "data_start": data_start,
            "data_end": data_end,
            "first_trade": first_trade_date,
            "last_trade": last_trade_date,
        }

    except Exception as e:
        import traceback
        print(f"BACKTEST ERROR: {e}", flush=True)
        traceback.print_exc()
        return {"error": str(e)}


# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/backtest", methods=["POST"])
def api_backtest():
    data = request.json
    strategy_type = data.get("strategy", "rsi2")

    if strategy_type == "v4":
        params = {
            "strategy": "v4",
            "source_type": data.get("source_type", "hlc3"),
            "poles": int(data.get("poles", 4)),
            "sampling_period": int(data.get("sampling_period", 72)),
            "tr_multiplier": float(data.get("tr_multiplier", 1.414)),
            "reduced_lag": bool(data.get("reduced_lag", False)),
            "fast_response": bool(data.get("fast_response", False)),
            "max_pyramiding": int(data.get("max_pyramiding", 1)),
            "enable_longs": bool(data.get("enable_longs", True)),
            "enable_shorts": bool(data.get("enable_shorts", True)),
        }
    elif strategy_type == "ultimate":
        params = {
            "strategy": "ultimate",
            "source_type": data.get("source_type", "hlc3"),
            "poles": int(data.get("poles", 4)),
            "sampling_period": int(data.get("sampling_period", 144)),
            "tr_multiplier": float(data.get("tr_multiplier", 1.414)),
            "reduced_lag": bool(data.get("reduced_lag", False)),
            "fast_response": bool(data.get("fast_response", False)),
            "use_trend_filter": bool(data.get("use_trend_filter", True)),
            "use_rsi_filter": bool(data.get("use_rsi_filter", True)),
            "rsi_period": int(data.get("rsi_period", 14)),
            "rsi_long_threshold": int(data.get("rsi_long_threshold", 40)),
            "rsi_short_threshold": int(data.get("rsi_short_threshold", 60)),
            "use_channel_width_filter": bool(data.get("use_channel_width_filter", True)),
            "min_channel_width_pct": float(data.get("min_channel_width_pct", 2.0)),
            "use_atr_stops": bool(data.get("use_atr_stops", True)),
            "atr_period": int(data.get("atr_period", 14)),
            "atr_stop_multiplier": float(data.get("atr_stop_multiplier", 2.0)),
            "exit_target": data.get("exit_target", "opposite_band"),
            "enable_longs": bool(data.get("enable_longs", True)),
            "enable_shorts": bool(data.get("enable_shorts", True)),
        }
    elif strategy_type == "ichimoku":
        params = {
            "strategy": "ichimoku",
            "tenkan_period": int(data.get("tenkan_period", 20)),
            "kijun_period": int(data.get("kijun_period", 60)),
            "senkou_b_period": int(data.get("senkou_b_period", 120)),
            "displacement": int(data.get("displacement", 30)),
            "require_tk_cross": bool(data.get("require_tk_cross", True)),
            "require_price_vs_cloud": bool(data.get("require_price_vs_cloud", True)),
            "require_cloud_color": bool(data.get("require_cloud_color", True)),
            "require_chikou_confirm": bool(data.get("require_chikou_confirm", True)),
            "require_kijun_slope": bool(data.get("require_kijun_slope", False)),
            "enable_rsi_filter": bool(data.get("enable_rsi_filter", False)),
            "rsi_period": int(data.get("rsi_period", 14)),
            "rsi_long_threshold": int(data.get("rsi_long_threshold", 50)),
            "rsi_short_threshold": int(data.get("rsi_short_threshold", 50)),
            "enable_adx_filter": bool(data.get("enable_adx_filter", False)),
            "adx_period": int(data.get("adx_period", 14)),
            "adx_threshold": int(data.get("adx_threshold", 20)),
            "exit_on_tk_cross": bool(data.get("exit_on_tk_cross", True)),
            "exit_on_cloud_break": bool(data.get("exit_on_cloud_break", True)),
            "exit_on_kijun_break": bool(data.get("exit_on_kijun_break", False)),
            "exit_on_kumo_twist": bool(data.get("exit_on_kumo_twist", False)),
            "use_kijun_stop": bool(data.get("use_kijun_stop", True)),
            "use_atr_stop": bool(data.get("use_atr_stop", True)),
            "atr_period": int(data.get("atr_period", 14)),
            "atr_stop_mult": float(data.get("atr_stop_mult", 2.5)),
            "use_atr_tp": bool(data.get("use_atr_tp", False)),
            "atr_tp_mult": float(data.get("atr_tp_mult", 3.0)),
            "enable_longs": bool(data.get("enable_longs", True)),
            "enable_shorts": bool(data.get("enable_shorts", True)),
        }
    elif strategy_type == "sweet":
        params = {
            "strategy": "sweet",
            "st_length": int(data.get("st_length", 22)),
            "st_multiplier": float(data.get("st_multiplier", 5.1813)),
            "enable_gaussian_exit": bool(data.get("enable_gaussian_exit", True)),
            "gauss_period": int(data.get("gauss_period", 144)),
            "gauss_poles": int(data.get("gauss_poles", 2)),
            "gauss_tr_mult": float(data.get("gauss_tr_mult", 0.655)),
            "gauss_reduced_lag": bool(data.get("gauss_reduced_lag", True)),
            "enable_zlag_exit": bool(data.get("enable_zlag_exit", False)),
            "zlag_period": int(data.get("zlag_period", 541)),
            "zlag_source": data.get("zlag_source", "low"),
            "use_hma_filter": bool(data.get("use_hma_filter", True)),
            "hma_length": int(data.get("hma_length", 68)),
            "use_chop_filter": bool(data.get("use_chop_filter", True)),
            "chop_length": int(data.get("chop_length", 7)),
            "chop_threshold": float(data.get("chop_threshold", 38.2)),
            "use_mom_filter": bool(data.get("use_mom_filter", False)),
            "mom_length": int(data.get("mom_length", 270)),
            "use_sma_filter": bool(data.get("use_sma_filter", False)),
            "sma_length": int(data.get("sma_length", 120)),
            "use_tema_filter": bool(data.get("use_tema_filter", True)),
            "tema_length": int(data.get("tema_length", 95)),
            "use_dmi_filter": bool(data.get("use_dmi_filter", True)),
            "dmi_length": int(data.get("dmi_length", 56)),
            "use_chandelier": bool(data.get("use_chandelier", True)),
            "ch_lookback": int(data.get("ch_lookback", 4)),
            "ch_multiplier": float(data.get("ch_multiplier", 1.8788)),
            "enable_longs": bool(data.get("enable_longs", True)),
            "enable_shorts": bool(data.get("enable_shorts", True)),
        }
    else:  # rsi2
        params = {
            "strategy": "rsi2",
            "rsi_period": int(data.get("rsi_period", 2)),
            "rsi_long_threshold": int(data.get("rsi_long_threshold", 10)),
            "rsi_short_threshold": int(data.get("rsi_short_threshold", 90)),
            "trend_sma_period": int(data.get("trend_sma_period", 200)),
            "exit_sma_period": int(data.get("exit_sma_period", 5)),
            "use_atr_stop": bool(data.get("use_atr_stop", True)),
            "atr_period": int(data.get("atr_period", 14)),
            "atr_stop_mult": float(data.get("atr_stop_mult", 3.0)),
            "enable_longs": bool(data.get("enable_longs", True)),
            "enable_shorts": bool(data.get("enable_shorts", True)),
        }

    result = run_backtest_with_params(params)
    if result is None:
        return jsonify({"error": "No trades generated"}), 400
    return jsonify(result)


@app.route("/api/optimize", methods=["POST"])
def api_optimize():
    """Start optimizer in background thread."""
    if optimizer_state["running"]:
        return jsonify({"error": "Optimizer already running"}), 400

    data = request.json or {}
    strategy_type = data.get("strategy", "rsi2")
    thread = threading.Thread(target=_run_optimizer, args=(data, strategy_type), daemon=True)
    thread.start()
    return jsonify({"status": "started"})


@app.route("/api/optimize/status")
def api_optimize_status():
    return jsonify({
        "running": optimizer_state["running"],
        "progress": optimizer_state["progress"],
        "total": optimizer_state["total"],
        "phase": optimizer_state["phase"],
        "results": optimizer_state["results"][:20],
        "best": optimizer_state["best"],
        "log": optimizer_state["log"][-15:],
    })


@app.route("/api/optimize/custom", methods=["POST"])
def api_optimize_custom():
    """Start custom grid optimizer with user-defined ranges."""
    if optimizer_state["running"]:
        return jsonify({"error": "Optimizer already running"}), 400

    data = request.json or {}
    strategy_type = data.get("strategy", "tanker")
    thread = threading.Thread(target=_run_custom_optimizer, args=(data, strategy_type), daemon=True)
    thread.start()
    return jsonify({"status": "started"})


def _run_custom_optimizer(config, strategy_type="tanker"):
    """Run custom grid optimizer with user-defined parameter ranges."""
    optimizer_state["running"] = True
    optimizer_state["stop_requested"] = False
    optimizer_state["results"] = []
    optimizer_state["best"] = None
    optimizer_state["log"] = []

    try:
        ranges = config.get("ranges", {})

        if strategy_type == "tanker":
            optimizer_state["phase"] = "Custom: Altcoin Trend Tanker"
            optimizer_state["log"].append("═══ CUSTOM TANKER OPTIMIZER ═══")

            # Parse ranges with defaults
            def frange(start, stop, step):
                vals = []
                v = start
                while v <= stop + 1e-9:
                    vals.append(round(v, 4))
                    v += step
                return vals

            don_vals = list(range(
                int(ranges.get("don_len_min", 15)),
                int(ranges.get("don_len_max", 30)) + 1,
                int(ranges.get("don_len_step", 5))
            ))
            ema_vals = list(range(
                int(ranges.get("ema_len_min", 34)),
                int(ranges.get("ema_len_max", 89)) + 1,
                int(ranges.get("ema_len_step", 10))
            ))
            atr_mult_vals = frange(
                float(ranges.get("atr_mult_min", 2.0)),
                float(ranges.get("atr_mult_max", 4.0)),
                float(ranges.get("atr_mult_step", 0.5))
            )
            atr_len_vals = list(range(
                int(ranges.get("atr_len_min", 14)),
                int(ranges.get("atr_len_max", 14)) + 1,
                max(1, int(ranges.get("atr_len_step", 7)))
            ))
            stop_vals = []
            if ranges.get("test_atr_on", True):
                stop_vals.append(True)
            if ranges.get("test_atr_off", False):
                stop_vals.append(False)
            if not stop_vals:
                stop_vals = [True]

            dir_vals = []
            if ranges.get("test_long_only", True):
                dir_vals.append((True, False))
            if ranges.get("test_short_only", False):
                dir_vals.append((False, True))
            if ranges.get("test_both", False):
                dir_vals.append((True, True))
            if not dir_vals:
                dir_vals = [(True, False)]

            grid = []
            for don in don_vals:
                for ema_l in ema_vals:
                    for atr_m in atr_mult_vals:
                        for atr_l in atr_len_vals:
                            for use_stop in stop_vals:
                                for (el, es) in dir_vals:
                                    grid.append((don, ema_l, use_stop, atr_l, atr_m, el, es))

            optimizer_state["total"] = len(grid)
            optimizer_state["log"].append(f"  Donchian: {don_vals}")
            optimizer_state["log"].append(f"  EMA: {ema_vals}")
            optimizer_state["log"].append(f"  ATR Mult: {atr_mult_vals}")
            optimizer_state["log"].append(f"  ATR Len: {atr_len_vals}")
            optimizer_state["log"].append(f"  Stops: {stop_vals} | Dirs: {dir_vals}")
            optimizer_state["log"].append(f"  Total: {len(grid)} combinations")
            results = []
            none_count = 0

            for idx, (don, ema_l, use_stop, atr_l, atr_m, el, es) in enumerate(grid):
                optimizer_state["progress"] = idx + 1
                if optimizer_state["stop_requested"]:
                    break
                result = _run_tanker_single(don_len=don, exit_ema_len=ema_l,
                                           use_atr_stop=use_stop, atr_len=atr_l, atr_mult=atr_m,
                                           enable_longs=el, enable_shorts=es)
                if result is None:
                    none_count += 1
                elif result:
                    results.append(result)
                    if len(results) % 10 == 0 or len(results) <= 3:
                        sorted_so_far = sorted(results, key=lambda x: x["score"], reverse=True)
                        optimizer_state["results"] = sorted_so_far[:20]
                        optimizer_state["best"] = sorted_so_far[0]

            results.sort(key=lambda x: x["score"], reverse=True)
            optimizer_state["results"] = results[:20]
            optimizer_state["best"] = results[0] if results else None
            optimizer_state["log"].append(f"Done: {len(results)} valid, {none_count} no-trade")

        elif strategy_type == "ichimoku":
            optimizer_state["phase"] = "Custom: Ichimoku Advanced"
            optimizer_state["log"].append("═══ CUSTOM ICHIMOKU OPTIMIZER ═══")

            def frange(start, stop, step):
                vals = []
                v = start
                while v <= stop + 1e-9:
                    vals.append(round(v, 4))
                    v += step
                return vals

            tenkan_vals = list(range(
                int(ranges.get("tenkan_min", 9)),
                int(ranges.get("tenkan_max", 20)) + 1,
                int(ranges.get("tenkan_step", 3))
            ))
            kijun_vals = list(range(
                int(ranges.get("kijun_min", 26)),
                int(ranges.get("kijun_max", 60)) + 1,
                int(ranges.get("kijun_step", 10))
            ))
            senkou_vals = list(range(
                int(ranges.get("senkou_min", 52)),
                int(ranges.get("senkou_max", 120)) + 1,
                int(ranges.get("senkou_step", 20))
            ))
            disp_vals = list(range(
                int(ranges.get("disp_min", 26)),
                int(ranges.get("disp_max", 30)) + 1,
                int(ranges.get("disp_step", 2))
            ))
            atr_mult_vals = frange(
                float(ranges.get("atr_mult_min", 2.0)),
                float(ranges.get("atr_mult_max", 3.5)),
                float(ranges.get("atr_mult_step", 0.5))
            )

            # Parse confirmation toggles
            confirm_list = ranges.get("confirms", ["TK,P,C,Ch"])
            confirm_combos = []
            for c_str in confirm_list:
                parts = [p.strip() for p in c_str.split(",")]
                confirm_combos.append((
                    "TK" in parts, "P" in parts, "C" in parts,
                    "Ch" in parts, "S" in parts
                ))
            if not confirm_combos:
                confirm_combos = [(True, True, True, True, False)]

            dir_vals = []
            if ranges.get("test_long_only", True):
                dir_vals.append((True, False))
            if ranges.get("test_short_only", False):
                dir_vals.append((False, True))
            if ranges.get("test_both", True):
                dir_vals.append((True, True))
            if not dir_vals:
                dir_vals = [(True, True)]

            grid = []
            for tk in tenkan_vals:
                for kj in kijun_vals:
                    if tk >= kj:
                        continue
                    for sb in senkou_vals:
                        if kj >= sb:
                            continue
                        for disp in disp_vals:
                            for atr_m in atr_mult_vals:
                                for (req_tk, req_cloud, req_color, req_chi, req_slope) in confirm_combos:
                                    for (el, es) in dir_vals:
                                        grid.append((tk, kj, sb, disp, atr_m,
                                                     req_tk, req_cloud, req_color, req_chi, req_slope,
                                                     el, es))

            optimizer_state["total"] = len(grid)
            optimizer_state["log"].append(f"  Tenkan: {tenkan_vals}")
            optimizer_state["log"].append(f"  Kijun: {kijun_vals}")
            optimizer_state["log"].append(f"  Senkou B: {senkou_vals}")
            optimizer_state["log"].append(f"  Displacement: {disp_vals}")
            optimizer_state["log"].append(f"  ATR Mult: {atr_mult_vals}")
            optimizer_state["log"].append(f"  Confirms: {confirm_list}")
            optimizer_state["log"].append(f"  Total: {len(grid)} combinations")
            results = []
            none_count = 0

            for idx, (tk, kj, sb, disp, atr_m,
                      req_tk, req_cloud, req_color, req_chi, req_slope,
                      el, es) in enumerate(grid):
                optimizer_state["progress"] = idx + 1
                if optimizer_state["stop_requested"]:
                    break
                result = _run_ichimoku_single(
                    tenkan=tk, kijun=kj, senkou_b=sb, disp=disp,
                    atr_mult=atr_m, req_tk=req_tk, req_cloud=req_cloud,
                    req_color=req_color, req_chikou=req_chi, req_slope=req_slope)
                if result is None:
                    none_count += 1
                elif result:
                    results.append(result)
                    if len(results) % 10 == 0 or len(results) <= 3:
                        sorted_so_far = sorted(results, key=lambda x: x["score"], reverse=True)
                        optimizer_state["results"] = sorted_so_far[:20]
                        optimizer_state["best"] = sorted_so_far[0]

            results.sort(key=lambda x: x["score"], reverse=True)
            optimizer_state["results"] = results[:20]
            optimizer_state["best"] = results[0] if results else None
            optimizer_state["log"].append(f"Done: {len(results)} valid, {none_count} no-trade")

        else:
            optimizer_state["log"].append(f"Custom optimizer not implemented for {strategy_type}")

    except Exception:
        import traceback
        traceback.print_exc()
        optimizer_state["log"].append(f"ERROR: {traceback.format_exc()}")

    if optimizer_state["stop_requested"]:
        optimizer_state["log"].append("⛔ OPTIMIZER STOPPED by user.")
        optimizer_state["phase"] = "STOPPED"
    else:
        optimizer_state["log"].append("OPTIMIZATION COMPLETE!")
    optimizer_state["running"] = False
    optimizer_state["stop_requested"] = False


@app.route("/api/optimize/stop", methods=["POST"])
def api_optimize_stop():
    """Request optimizer to stop gracefully."""
    if not optimizer_state["running"]:
        return jsonify({"status": "not_running"})
    optimizer_state["stop_requested"] = True
    optimizer_state["log"].append("⛔ STOP REQUESTED — finishing current test...")
    return jsonify({"status": "stopping"})


def _score(r, lenient=False):
    ret = r.get("total_return", 0)
    dd = abs(r.get("max_drawdown", -100))
    wr = r.get("win_rate", 0) / 100.0
    pf = r.get("profit_factor", 0)
    trades = r.get("total_trades", 0)
    if trades < 10 or dd == 0:
        return -999
    if ret <= 0:
        return -999

    base = (ret / max(dd, 5)) * math.sqrt(max(wr, 0.01)) * math.log(max(pf, 1.01))

    if dd <= 30:
        dd_mult = 3.0
    elif dd <= 40:
        dd_mult = 2.0
    elif dd <= 50:
        dd_mult = 1.0
    elif dd <= 60:
        dd_mult = 0.5
    else:
        dd_mult = 0.2

    return base * dd_mult


def _run_rsi2_single(rsi_per, rsi_long, rsi_short, trend_sma, exit_sma, atr_mult):
    """Run a single RSI(2) strategy test."""
    try:
        strat = make_strategy_rsi2(
            rsi_period=rsi_per, rsi_long_threshold=rsi_long,
            rsi_short_threshold=rsi_short, trend_sma_period=trend_sma,
            exit_sma_period=exit_sma, use_atr_stop=True,
            atr_period=14, atr_stop_mult=atr_mult)
        bt = BacktesterV2(
            df_global.copy(),
            initial_capital=100,
            commission_pct=0.045,
            slippage_pct=0.0,
            slippage_ticks=3,
            tick_size=0.01,
            history_window=512,
        )
        bt.run(strat, silent=True)

        if not bt.trades:
            return None

        total_trades = len(bt.trades)
        winners = [t for t in bt.trades if t.pnl > 0]
        losers = [t for t in bt.trades if t.pnl <= 0]
        win_rate = len(winners) / total_trades * 100
        equity = bt.equity_df["equity"]
        final_eq = float(equity.iloc[-1])
        total_return = (final_eq - 100) / 100 * 100
        peak = equity.cummax()
        dd_pct = ((equity - peak) / peak * 100)
        max_dd = float(dd_pct.min())
        loss_sum = sum(t.pnl for t in losers)
        win_sum = sum(t.pnl for t in winners)
        profit_factor = abs(win_sum / loss_sum) if loss_sum != 0 else 99.9

        s = _score({"total_return": total_return, "max_drawdown": max_dd,
                    "win_rate": win_rate, "profit_factor": profit_factor,
                    "total_trades": total_trades}, lenient=True)

        if s > -900:
            params_dict = {
                "strategy": "rsi2",
                "rsi_period": rsi_per,
                "rsi_long_threshold": rsi_long,
                "rsi_short_threshold": rsi_short,
                "trend_sma_period": trend_sma,
                "exit_sma_period": exit_sma,
                "atr_stop_mult": atr_mult,
                "atr_period": 14,
                "use_atr_stop": True,
                "enable_longs": True,
                "enable_shorts": True,
            }
            metrics_dict = {"total_return": round(total_return, 2),
                            "max_drawdown": round(max_dd, 2),
                            "win_rate": round(win_rate, 1),
                            "profit_factor": round(profit_factor, 3),
                            "total_trades": total_trades,
                            "final_equity": round(final_eq, 2)}
            return {"params": params_dict, "metrics": metrics_dict, "score": round(s, 3)}
    except Exception:
        pass
    return None


def _run_ichimoku_single(tenkan, kijun, senkou_b, disp, atr_mult,
                         req_tk=True, req_cloud=True, req_color=True,
                         req_chikou=True, req_slope=False,
                         use_rsi=False, use_adx=False, adx_thresh=20,
                         exit_tk=True, exit_cloud=True, exit_kijun=False,
                         use_kijun_s=True, use_atr_s=True, use_tp=False, tp_mult=3.0):
    """Run a single Ichimoku Advanced strategy test."""
    try:
        strat = make_strategy_ichimoku(
            tenkan_period=tenkan, kijun_period=kijun,
            senkou_b_period=senkou_b, displacement=disp,
            require_tk_cross=req_tk, require_price_vs_cloud=req_cloud,
            require_cloud_color=req_color, require_chikou_confirm=req_chikou,
            require_kijun_slope=req_slope,
            enable_rsi_filter=use_rsi, enable_adx_filter=use_adx,
            adx_threshold=adx_thresh,
            exit_on_tk_cross=exit_tk, exit_on_cloud_break=exit_cloud,
            exit_on_kijun_break=exit_kijun,
            use_kijun_stop=use_kijun_s, use_atr_stop=use_atr_s,
            atr_stop_mult=atr_mult, use_atr_tp=use_tp, atr_tp_mult=tp_mult,
            enable_longs=True, enable_shorts=True)
        bt = BacktesterV2(
            df_global.copy(),
            initial_capital=100,
            commission_pct=0.045,
            slippage_pct=0.0,
            slippage_ticks=3,
            tick_size=0.01,
            history_window=512,
        )
        bt.run(strat, silent=True)

        if not bt.trades:
            return None

        total_trades = len(bt.trades)
        winners = [t for t in bt.trades if t.pnl > 0]
        losers = [t for t in bt.trades if t.pnl <= 0]
        win_rate = len(winners) / total_trades * 100
        equity = bt.equity_df["equity"]
        final_eq = float(equity.iloc[-1])
        total_return = (final_eq - 100) / 100 * 100
        peak = equity.cummax()
        dd_pct = ((equity - peak) / peak * 100)
        max_dd = float(dd_pct.min())
        loss_sum = sum(t.pnl for t in losers)
        win_sum = sum(t.pnl for t in winners)
        profit_factor = abs(win_sum / loss_sum) if loss_sum != 0 else 99.9

        s = _score({"total_return": total_return, "max_drawdown": max_dd,
                    "win_rate": win_rate, "profit_factor": profit_factor,
                    "total_trades": total_trades}, lenient=True)

        if s > -900:
            confirm_str = ("TK" if req_tk else "") + ("P" if req_cloud else "") + \
                          ("C" if req_color else "") + ("Ch" if req_chikou else "") + \
                          ("S" if req_slope else "")
            if not confirm_str:
                confirm_str = "None"
            params_dict = {
                "strategy": "ichimoku",
                "tenkan_period": tenkan, "kijun_period": kijun,
                "senkou_b_period": senkou_b, "displacement": disp,
                "atr_stop_mult": atr_mult,
                "require_tk_cross": req_tk, "require_price_vs_cloud": req_cloud,
                "require_cloud_color": req_color, "require_chikou_confirm": req_chikou,
                "require_kijun_slope": req_slope,
                "enable_rsi_filter": use_rsi, "enable_adx_filter": use_adx,
                "exit_on_tk_cross": exit_tk, "exit_on_cloud_break": exit_cloud,
                "exit_on_kijun_break": exit_kijun,
                "use_kijun_stop": use_kijun_s, "use_atr_stop": use_atr_s,
                "use_atr_tp": use_tp, "atr_tp_mult": tp_mult,
                "enable_longs": True, "enable_shorts": True,
                "confirms": confirm_str,
            }
            metrics_dict = {"total_return": round(total_return, 2),
                            "max_drawdown": round(max_dd, 2),
                            "win_rate": round(win_rate, 1),
                            "profit_factor": round(profit_factor, 3),
                            "total_trades": total_trades,
                            "final_equity": round(final_eq, 2)}
            return {"params": params_dict, "metrics": metrics_dict, "score": round(s, 3)}
    except Exception:
        import traceback
        traceback.print_exc()
    return None


def _run_tanker_single(don_len, exit_ema_len, use_atr_stop=True, atr_len=14, atr_mult=3.0,
                       enable_longs=True, enable_shorts=False):
    """Run a single Altcoin Trend Tanker strategy test."""
    try:
        strat = make_strategy_tanker(
            don_len=don_len, exit_ema_len=exit_ema_len,
            use_atr_stop=use_atr_stop, atr_len=atr_len, atr_mult=atr_mult,
            enable_longs=enable_longs, enable_shorts=enable_shorts)
        bt = BacktesterV2(
            df_global.copy(),
            initial_capital=100,
            commission_pct=0.045,
            slippage_pct=0.0,
            slippage_ticks=3,
            tick_size=0.01,
            history_window=512,
        )
        bt.run(strat, silent=True)

        if not bt.trades:
            return None

        total_trades = len(bt.trades)
        winners = [t for t in bt.trades if t.pnl > 0]
        losers = [t for t in bt.trades if t.pnl <= 0]
        win_rate = len(winners) / total_trades * 100
        equity = bt.equity_df["equity"]
        final_eq = float(equity.iloc[-1])
        total_return = (final_eq - 100) / 100 * 100
        peak = equity.cummax()
        dd_pct = ((equity - peak) / peak * 100)
        max_dd = float(dd_pct.min())
        loss_sum = sum(t.pnl for t in losers)
        win_sum = sum(t.pnl for t in winners)
        profit_factor = abs(win_sum / loss_sum) if loss_sum != 0 else 99.9

        s = _score({"total_return": total_return, "max_drawdown": max_dd,
                    "win_rate": win_rate, "profit_factor": profit_factor,
                    "total_trades": total_trades}, lenient=True)

        if s > -900:
            dir_str = ("L" if enable_longs else "") + ("S" if enable_shorts else "")
            params_dict = {
                "strategy": "tanker",
                "don_len": don_len, "exit_ema_len": exit_ema_len,
                "use_atr_stop": use_atr_stop, "atr_len": atr_len,
                "atr_mult": atr_mult,
                "enable_longs": enable_longs, "enable_shorts": enable_shorts,
                "direction": dir_str,
            }
            metrics_dict = {"total_return": round(total_return, 2),
                            "max_drawdown": round(max_dd, 2),
                            "win_rate": round(win_rate, 1),
                            "profit_factor": round(profit_factor, 3),
                            "total_trades": total_trades,
                            "final_equity": round(final_eq, 2)}
            return {"params": params_dict, "metrics": metrics_dict, "score": round(s, 3)}
    except Exception:
        import traceback
        traceback.print_exc()
    return None


def _run_sweet_single(st_len, st_mult, gauss_per, gauss_tr, hma_len, chop_len,
                      tema_len, dmi_len, ch_look, ch_mult,
                      use_hma=True, use_chop=True, use_tema=True, use_dmi=True,
                      use_ch=True, use_gauss=True):
    """Run a single Sweet v4.4.3 strategy test."""
    try:
        strat = make_strategy_sweet(
            st_length=st_len, st_multiplier=st_mult,
            enable_gaussian_exit=use_gauss, gauss_period=gauss_per, gauss_poles=2,
            gauss_tr_mult=gauss_tr, gauss_reduced_lag=True,
            enable_zlag_exit=False,
            use_hma_filter=use_hma, hma_length=hma_len,
            use_chop_filter=use_chop, chop_length=chop_len, chop_threshold=38.2,
            use_mom_filter=False,
            use_sma_filter=False,
            use_tema_filter=use_tema, tema_length=tema_len,
            use_dmi_filter=use_dmi, dmi_length=dmi_len,
            use_chandelier=use_ch, ch_lookback=ch_look, ch_multiplier=ch_mult,
            enable_longs=True, enable_shorts=True)
        bt = BacktesterV2(
            df_global.copy(),
            initial_capital=100,
            commission_pct=0.045,
            slippage_pct=0.0,
            slippage_ticks=3,
            tick_size=0.01,
            history_window=512,
        )
        bt.run(strat, silent=True)

        if not bt.trades:
            return None

        total_trades = len(bt.trades)
        winners = [t for t in bt.trades if t.pnl > 0]
        losers = [t for t in bt.trades if t.pnl <= 0]
        win_rate = len(winners) / total_trades * 100
        equity = bt.equity_df["equity"]
        final_eq = float(equity.iloc[-1])
        total_return = (final_eq - 100) / 100 * 100
        peak = equity.cummax()
        dd_pct = ((equity - peak) / peak * 100)
        max_dd = float(dd_pct.min())
        loss_sum = sum(t.pnl for t in losers)
        win_sum = sum(t.pnl for t in winners)
        profit_factor = abs(win_sum / loss_sum) if loss_sum != 0 else 99.9

        s = _score({"total_return": total_return, "max_drawdown": max_dd,
                    "win_rate": win_rate, "profit_factor": profit_factor,
                    "total_trades": total_trades}, lenient=True)

        if s > -900:
            filters_str = ("H" if use_hma else "") + ("C" if use_chop else "") + \
                          ("T" if use_tema else "") + ("D" if use_dmi else "") + \
                          ("Ch" if use_ch else "")
            if not filters_str:
                filters_str = "None"
            params_dict = {
                "strategy": "sweet",
                "st_length": st_len, "st_multiplier": round(st_mult, 4),
                "enable_gaussian_exit": use_gauss,
                "gauss_period": gauss_per, "gauss_tr_mult": round(gauss_tr, 3),
                "use_hma_filter": use_hma, "hma_length": hma_len,
                "use_chop_filter": use_chop, "chop_length": chop_len,
                "use_tema_filter": use_tema, "tema_length": tema_len,
                "use_dmi_filter": use_dmi, "dmi_length": dmi_len,
                "use_chandelier": use_ch, "ch_lookback": ch_look,
                "ch_multiplier": round(ch_mult, 4),
                "enable_longs": True, "enable_shorts": True,
                "filters": filters_str,
            }
            metrics_dict = {"total_return": round(total_return, 2),
                            "max_drawdown": round(max_dd, 2),
                            "win_rate": round(win_rate, 1),
                            "profit_factor": round(profit_factor, 3),
                            "total_trades": total_trades,
                            "final_equity": round(final_eq, 2)}
            return {"params": params_dict, "metrics": metrics_dict, "score": round(s, 3)}
    except Exception:
        import traceback
        traceback.print_exc()
    return None


def _run_ultimate_single(src, period, npoles, tr, atr_mult, exit_t,
                         use_trend=True, use_rsi=True, use_width=True,
                         rl=False, fr=False):
    """Run a single Ultimate strategy test."""
    try:
        strat = make_strategy_ultimate(
            source_type=src, sampling_period=period, poles=npoles,
            tr_multiplier=tr, reduced_lag=rl, fast_response=fr,
            use_trend_filter=use_trend, use_rsi_filter=use_rsi, rsi_period=14,
            rsi_long_threshold=40, rsi_short_threshold=60,
            use_channel_width_filter=use_width, min_channel_width_pct=2.0,
            use_atr_stops=True, atr_period=14, atr_stop_multiplier=atr_mult,
            exit_target=exit_t)
        bt = BacktesterV2(
            df_global.copy(),
            initial_capital=100,
            commission_pct=0.045,
            slippage_pct=0.0,
            slippage_ticks=3,
            tick_size=0.01,
            history_window=512,
        )
        bt.run(strat, silent=True)

        if not bt.trades:
            return None

        total_trades = len(bt.trades)
        winners = [t for t in bt.trades if t.pnl > 0]
        losers = [t for t in bt.trades if t.pnl <= 0]
        win_rate = len(winners) / total_trades * 100
        equity = bt.equity_df["equity"]
        final_eq = float(equity.iloc[-1])
        total_return = (final_eq - 100) / 100 * 100
        peak = equity.cummax()
        dd_pct = ((equity - peak) / peak * 100)
        max_dd = float(dd_pct.min())
        loss_sum = sum(t.pnl for t in losers)
        win_sum = sum(t.pnl for t in winners)
        profit_factor = abs(win_sum / loss_sum) if loss_sum != 0 else 99.9

        s = _score({"total_return": total_return, "max_drawdown": max_dd,
                    "win_rate": win_rate, "profit_factor": profit_factor,
                    "total_trades": total_trades}, lenient=True)

        if s > -900:
            filters_str = ("T" if use_trend else "") + ("R" if use_rsi else "") + ("W" if use_width else "")
            if not filters_str:
                filters_str = "None"
            params_dict = {"strategy": "ultimate", "source_type": src,
                           "sampling_period": period, "poles": npoles,
                           "tr_multiplier": round(tr, 4),
                           "reduced_lag": rl, "fast_response": fr,
                           "use_trend_filter": use_trend, "use_rsi_filter": use_rsi,
                           "rsi_period": 14, "rsi_long_threshold": 40,
                           "rsi_short_threshold": 60,
                           "use_channel_width_filter": use_width,
                           "min_channel_width_pct": 2.0,
                           "use_atr_stops": True, "atr_period": 14,
                           "atr_stop_multiplier": atr_mult,
                           "exit_target": exit_t,
                           "enable_longs": True, "enable_shorts": True,
                           "filters": filters_str}
            metrics_dict = {"total_return": round(total_return, 2),
                            "max_drawdown": round(max_dd, 2),
                            "win_rate": round(win_rate, 1),
                            "profit_factor": round(profit_factor, 3),
                            "total_trades": total_trades,
                            "final_equity": round(final_eq, 2)}
            return {"params": params_dict, "metrics": metrics_dict, "score": round(s, 3)}
    except Exception:
        pass
    return None


def _run_v4_single(src, period, npoles, tr, rl, fr, max_pyramiding=1):
    """Run a single V4 strategy test."""
    try:
        strat = make_strategy_v4(
            source_type=src,
            sampling_period=period,
            poles=npoles,
            tr_multiplier=tr,
            reduced_lag=rl,
            fast_response=fr,
            max_pyramiding=max_pyramiding,
        )
        bt = BacktesterV2(
            df_global.copy(),
            initial_capital=100,
            commission_pct=0.045,
            slippage_pct=0.0,
            slippage_ticks=3,
            tick_size=0.01,
            max_pyramiding=max(1, int(max_pyramiding)),
            history_window=512,
        )
        bt.run(strat, silent=True)

        if not bt.trades:
            return None

        total_trades = len(bt.trades)
        winners = [t for t in bt.trades if t.pnl > 0]
        losers = [t for t in bt.trades if t.pnl <= 0]
        win_rate = len(winners) / total_trades * 100
        equity = bt.equity_df["equity"]
        final_eq = float(equity.iloc[-1])
        total_return = (final_eq - 100) / 100 * 100
        peak = equity.cummax()
        dd_pct = ((equity - peak) / peak * 100)
        max_dd = float(dd_pct.min())
        loss_sum = sum(t.pnl for t in losers)
        win_sum = sum(t.pnl for t in winners)
        profit_factor = abs(win_sum / loss_sum) if loss_sum != 0 else 99.9

        s = _score({"total_return": total_return, "max_drawdown": max_dd,
                    "win_rate": win_rate, "profit_factor": profit_factor,
                    "total_trades": total_trades}, lenient=True)

        if s > -900:
            params_dict = {"strategy": "v4", "source_type": src,
                           "sampling_period": period, "poles": npoles,
                           "tr_multiplier": round(tr, 4),
                           "reduced_lag": rl, "fast_response": fr}
            metrics_dict = {"total_return": round(total_return, 2),
                            "max_drawdown": round(max_dd, 2),
                            "win_rate": round(win_rate, 1),
                            "profit_factor": round(profit_factor, 3),
                            "total_trades": total_trades,
                            "final_equity": round(final_eq, 2)}
            return {"params": params_dict, "metrics": metrics_dict, "score": round(s, 3)}
    except Exception:
        pass
    return None


def _run_optimizer(config, strategy_type="rsi2"):
    optimizer_state["running"] = True
    optimizer_state["stop_requested"] = False
    optimizer_state["results"] = []
    optimizer_state["best"] = None
    optimizer_state["log"] = []

    try:
        if strategy_type == "rsi2":
            optimizer_state["phase"] = "RSI(2): Mean Reversion"
            optimizer_state["log"].append("Starting RSI(2) Mean Reversion Optimization...")

            grid = []
            for rsi_per in [2, 3, 4]:
                for (rsi_long, rsi_short) in [(5, 95), (10, 90), (15, 85), (20, 80)]:
                    for trend_sma in [50, 100, 150, 200]:
                        for exit_sma in [3, 5, 7, 10]:
                            for atr_mult in [2.0, 3.0, 4.0]:
                                grid.append((rsi_per, rsi_long, rsi_short, trend_sma, exit_sma, atr_mult))

            optimizer_state["total"] = len(grid)
            optimizer_state["log"].append(f"  Grid size: {len(grid)} combinations")
            optimizer_state["log"].append(f"  RSI periods: [2,3,4] x Thresholds x Trend SMA x Exit SMA x ATR")
            results = []
            none_count = 0

            for idx, (rsi_per, rsi_long, rsi_short, trend_sma, exit_sma, atr_mult) in enumerate(grid):
                optimizer_state["progress"] = idx + 1
                if optimizer_state["stop_requested"]:
                    break
                result = _run_rsi2_single(rsi_per, rsi_long, rsi_short, trend_sma, exit_sma, atr_mult)
                if result is None:
                    none_count += 1
                elif result:
                    results.append(result)
                    if len(results) % 5 == 0 or len(results) <= 3:
                        sorted_so_far = sorted(results, key=lambda x: x["score"], reverse=True)
                        optimizer_state["results"] = sorted_so_far[:20]
                        optimizer_state["best"] = sorted_so_far[0]

            results.sort(key=lambda x: x["score"], reverse=True)
            optimizer_state["results"] = results[:20]
            optimizer_state["best"] = results[0] if results else None
            optimizer_state["log"].append(f"Done: {len(results)} valid, {none_count} no-trade")

        elif strategy_type == "ichimoku":
            # =================================================================
            # ICHIMOKU ADVANCED — 4-Phase Progressive Optimizer
            # =================================================================
            all_results = []

            # ----- PHASE 1: Broad Search — Period Presets × ATR × Confirms × Exits -----
            optimizer_state["phase"] = "Phase 1/4: Broad Period + Confirm Search"
            optimizer_state["log"].append("═══ ICHIMOKU Phase 1: Broad Search ═══")

            period_presets = [
                (9, 26, 52, 26),       # Traditional
                (20, 60, 120, 30),     # Crypto adapted
                (10, 30, 60, 30),      # Fast crypto
                (15, 45, 90, 26),      # Medium
                (7, 22, 44, 22),       # Scalp
                (12, 36, 72, 26),      # Mid-fast
                (25, 75, 150, 30),     # Slow crypto
                (18, 52, 104, 26),     # Near-traditional crypto
            ]
            confirm_combos = [
                (True, True, True, True, False),    # Full (TK+P+C+Ch)
                (True, True, True, False, False),   # TK+Price+Cloud
                (True, True, False, True, False),   # TK+Price+Chikou
                (True, True, False, False, False),  # TK+Price only
                (True, False, False, False, False),  # TK only
                (True, True, True, True, True),     # Full + Slope
            ]
            exit_combos = [
                (True, True, False),    # TK exit + Cloud break
                (True, False, False),   # TK exit only
                (False, True, False),   # Cloud break only
                (True, True, True),     # All exits
            ]

            grid1 = []
            for (tk_p, kj_p, sb_p, disp) in period_presets:
                for atr_mult in [1.5, 2.0, 2.5, 3.0, 3.5]:
                    for (req_tk, req_cloud, req_color, req_chi, req_slope) in confirm_combos:
                        for (ex_tk, ex_cloud, ex_kijun) in exit_combos:
                            grid1.append((tk_p, kj_p, sb_p, disp, atr_mult,
                                          req_tk, req_cloud, req_color, req_chi, req_slope,
                                          ex_tk, ex_cloud, ex_kijun))

            optimizer_state["total"] = len(grid1)
            optimizer_state["log"].append(f"  {len(period_presets)} period presets × {len([1.5,2.0,2.5,3.0,3.5])} ATR × {len(confirm_combos)} confirms × {len(exit_combos)} exits = {len(grid1)} combos")
            results1 = []
            none_count = 0
            progress_offset = 0

            for idx, (tk_p, kj_p, sb_p, disp, atr_mult,
                      req_tk, req_cloud, req_color, req_chi, req_slope,
                      ex_tk, ex_cloud, ex_kijun) in enumerate(grid1):
                optimizer_state["progress"] = idx + 1
                if optimizer_state["stop_requested"]:
                    break
                result = _run_ichimoku_single(
                    tenkan=tk_p, kijun=kj_p, senkou_b=sb_p, disp=disp,
                    atr_mult=atr_mult, req_tk=req_tk, req_cloud=req_cloud,
                    req_color=req_color, req_chikou=req_chi, req_slope=req_slope,
                    exit_tk=ex_tk, exit_cloud=ex_cloud, exit_kijun=ex_kijun)
                if result is None:
                    none_count += 1
                elif result:
                    results1.append(result)
                    if len(results1) % 10 == 0 or len(results1) <= 3:
                        sorted_so_far = sorted(results1, key=lambda x: x["score"], reverse=True)
                        optimizer_state["results"] = sorted_so_far[:20]
                        optimizer_state["best"] = sorted_so_far[0]

            results1.sort(key=lambda x: x["score"], reverse=True)
            all_results.extend(results1)
            optimizer_state["log"].append(f"  Phase 1 done: {len(results1)} valid, {none_count} no-trade")
            if results1:
                b = results1[0]
                optimizer_state["log"].append(f"  Best P1: {b['metrics']['total_return']}% ret, {b['metrics']['max_drawdown']}% DD, PF {b['metrics']['profit_factor']}")
            progress_offset += len(grid1)

            # ----- PHASE 2: Fine-tune Periods around best from Phase 1 -----
            if results1:
                optimizer_state["phase"] = "Phase 2/4: Fine-tune Periods + Displacement"
                optimizer_state["log"].append("═══ ICHIMOKU Phase 2: Period Fine-Tuning ═══")

                # Take top 3 results from Phase 1
                top3 = results1[:3]

                grid2 = []
                seen = set()
                for best in top3:
                    bp = best["params"]
                    base_tk = bp["tenkan_period"]
                    base_kj = bp["kijun_period"]
                    base_sb = bp["senkou_b_period"]
                    base_disp = bp["displacement"]
                    base_atr = bp["atr_stop_mult"]
                    b_req_tk = bp["require_tk_cross"]
                    b_req_cloud = bp["require_price_vs_cloud"]
                    b_req_color = bp["require_cloud_color"]
                    b_req_chi = bp["require_chikou_confirm"]
                    b_req_slope = bp["require_kijun_slope"]
                    b_ex_tk = bp["exit_on_tk_cross"]
                    b_ex_cloud = bp["exit_on_cloud_break"]
                    b_ex_kijun = bp["exit_on_kijun_break"]

                    # Fine-tune Tenkan: ±3 around best
                    tk_range = [max(5, base_tk + d) for d in [-4, -2, -1, 0, 1, 2, 4]]
                    # Fine-tune Kijun: ±8 around best
                    kj_range = [max(12, base_kj + d) for d in [-10, -5, -3, 0, 3, 5, 10]]
                    # Fine-tune Senkou B: ±15 around best
                    sb_range = [max(30, base_sb + d) for d in [-20, -10, -5, 0, 5, 10, 20]]
                    # Fine-tune Displacement: ±5 around best
                    disp_range = [max(10, base_disp + d) for d in [-6, -3, 0, 3, 6]]

                    for tk in tk_range:
                        for kj in kj_range:
                            if tk >= kj:
                                continue  # Tenkan must be < Kijun
                            for sb in sb_range:
                                if kj >= sb:
                                    continue  # Kijun must be < Senkou B
                                for disp in disp_range:
                                    key = (tk, kj, sb, disp, base_atr, b_req_tk, b_req_cloud, b_req_color, b_req_chi, b_req_slope)
                                    if key not in seen:
                                        seen.add(key)
                                        grid2.append((tk, kj, sb, disp, base_atr,
                                                      b_req_tk, b_req_cloud, b_req_color, b_req_chi, b_req_slope,
                                                      b_ex_tk, b_ex_cloud, b_ex_kijun))

                optimizer_state["total"] = progress_offset + len(grid2)
                optimizer_state["log"].append(f"  Fine-tuning around top 3 from Phase 1: {len(grid2)} combos")
                results2 = []
                none_count2 = 0

                for idx, (tk_p, kj_p, sb_p, disp, atr_mult,
                          req_tk, req_cloud, req_color, req_chi, req_slope,
                          ex_tk, ex_cloud, ex_kijun) in enumerate(grid2):
                    optimizer_state["progress"] = progress_offset + idx + 1
                    result = _run_ichimoku_single(
                        tenkan=tk_p, kijun=kj_p, senkou_b=sb_p, disp=disp,
                        atr_mult=atr_mult, req_tk=req_tk, req_cloud=req_cloud,
                        req_color=req_color, req_chikou=req_chi, req_slope=req_slope,
                        exit_tk=ex_tk, exit_cloud=ex_cloud, exit_kijun=ex_kijun)
                    if result is None:
                        none_count2 += 1
                    elif result:
                        results2.append(result)
                        if len(results2) % 10 == 0 or len(results2) <= 3:
                            combined = sorted(all_results + results2, key=lambda x: x["score"], reverse=True)
                            optimizer_state["results"] = combined[:20]
                            optimizer_state["best"] = combined[0]

                results2.sort(key=lambda x: x["score"], reverse=True)
                all_results.extend(results2)
                optimizer_state["log"].append(f"  Phase 2 done: {len(results2)} valid, {none_count2} no-trade")
                if results2:
                    b = results2[0]
                    optimizer_state["log"].append(f"  Best P2: {b['metrics']['total_return']}% ret, {b['metrics']['max_drawdown']}% DD, PF {b['metrics']['profit_factor']}")
                progress_offset += len(grid2)

            # ----- PHASE 3: Fine-tune ATR + TP + RSI/ADX Filters -----
            combined_so_far = sorted(all_results, key=lambda x: x["score"], reverse=True)
            if combined_so_far:
                optimizer_state["phase"] = "Phase 3/4: ATR + Filters Optimization"
                optimizer_state["log"].append("═══ ICHIMOKU Phase 3: ATR Stop/TP + RSI/ADX Filters ═══")

                top3 = combined_so_far[:3]
                grid3 = []
                seen3 = set()

                for best in top3:
                    bp = best["params"]
                    tk = bp["tenkan_period"]
                    kj = bp["kijun_period"]
                    sb = bp["senkou_b_period"]
                    disp = bp["displacement"]
                    b_req_tk = bp["require_tk_cross"]
                    b_req_cloud = bp["require_price_vs_cloud"]
                    b_req_color = bp["require_cloud_color"]
                    b_req_chi = bp["require_chikou_confirm"]
                    b_req_slope = bp["require_kijun_slope"]
                    b_ex_tk = bp["exit_on_tk_cross"]
                    b_ex_cloud = bp["exit_on_cloud_break"]
                    b_ex_kijun = bp["exit_on_kijun_break"]

                    # ATR stop mult fine-tune
                    atr_range = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
                    # TP combos
                    tp_combos = [(False, 3.0), (True, 2.0), (True, 2.5), (True, 3.0), (True, 4.0), (True, 5.0)]
                    # RSI filter combos
                    rsi_combos = [(False, 20), (True, 20), (True, 25)]
                    # ADX filter combos
                    adx_combos = [(False, 20), (True, 15), (True, 20), (True, 25)]
                    # Stop type combos: (use_kijun, use_atr)
                    stop_combos = [(True, True), (True, False), (False, True)]

                    for atr_m in atr_range:
                        for (use_tp, tp_m) in tp_combos:
                            for (use_rsi, adx_dummy) in rsi_combos:
                                for (use_adx, adx_t) in adx_combos:
                                    for (use_kj_s, use_atr_s) in stop_combos:
                                        key = (tk, kj, sb, disp, atr_m, use_tp, tp_m, use_rsi, use_adx, adx_t, use_kj_s, use_atr_s)
                                        if key not in seen3:
                                            seen3.add(key)
                                            grid3.append((tk, kj, sb, disp, atr_m,
                                                          b_req_tk, b_req_cloud, b_req_color, b_req_chi, b_req_slope,
                                                          b_ex_tk, b_ex_cloud, b_ex_kijun,
                                                          use_rsi, use_adx, adx_t,
                                                          use_kj_s, use_atr_s, use_tp, tp_m))

                # Cap grid3 to avoid excessive runtime (take first 1500)
                if len(grid3) > 1500:
                    grid3 = grid3[:1500]

                optimizer_state["total"] = progress_offset + len(grid3)
                optimizer_state["log"].append(f"  ATR × TP × RSI × ADX × Stop combos: {len(grid3)} combos")
                results3 = []
                none_count3 = 0

                for idx, (tk, kj, sb, disp, atr_m,
                          req_tk, req_cloud, req_color, req_chi, req_slope,
                          ex_tk, ex_cloud, ex_kijun,
                          use_rsi, use_adx, adx_t,
                          use_kj_s, use_atr_s, use_tp, tp_m) in enumerate(grid3):
                    optimizer_state["progress"] = progress_offset + idx + 1
                    result = _run_ichimoku_single(
                        tenkan=tk, kijun=kj, senkou_b=sb, disp=disp,
                        atr_mult=atr_m, req_tk=req_tk, req_cloud=req_cloud,
                        req_color=req_color, req_chikou=req_chi, req_slope=req_slope,
                        use_rsi=use_rsi, use_adx=use_adx, adx_thresh=adx_t,
                        exit_tk=ex_tk, exit_cloud=ex_cloud, exit_kijun=ex_kijun,
                        use_kijun_s=use_kj_s, use_atr_s=use_atr_s, use_tp=use_tp, tp_mult=tp_m)
                    if result is None:
                        none_count3 += 1
                    elif result:
                        results3.append(result)
                        if len(results3) % 15 == 0 or len(results3) <= 3:
                            combined = sorted(all_results + results3, key=lambda x: x["score"], reverse=True)
                            optimizer_state["results"] = combined[:20]
                            optimizer_state["best"] = combined[0]

                results3.sort(key=lambda x: x["score"], reverse=True)
                all_results.extend(results3)
                optimizer_state["log"].append(f"  Phase 3 done: {len(results3)} valid, {none_count3} no-trade")
                if results3:
                    b = results3[0]
                    optimizer_state["log"].append(f"  Best P3: {b['metrics']['total_return']}% ret, {b['metrics']['max_drawdown']}% DD, PF {b['metrics']['profit_factor']}")
                progress_offset += len(grid3)

            # ----- PHASE 4: Ultra-Fine-Tune around overall best -----
            combined_so_far = sorted(all_results, key=lambda x: x["score"], reverse=True)
            if combined_so_far:
                optimizer_state["phase"] = "Phase 4/4: Ultra-Fine-Tune Best Params"
                optimizer_state["log"].append("═══ ICHIMOKU Phase 4: Ultra-Fine-Tune ═══")

                top1 = combined_so_far[0]
                bp = top1["params"]
                base_tk = bp["tenkan_period"]
                base_kj = bp["kijun_period"]
                base_sb = bp["senkou_b_period"]
                base_disp = bp["displacement"]
                base_atr = bp["atr_stop_mult"]
                b_req_tk = bp["require_tk_cross"]
                b_req_cloud = bp["require_price_vs_cloud"]
                b_req_color = bp["require_cloud_color"]
                b_req_chi = bp["require_chikou_confirm"]
                b_req_slope = bp["require_kijun_slope"]
                b_ex_tk = bp["exit_on_tk_cross"]
                b_ex_cloud = bp["exit_on_cloud_break"]
                b_ex_kijun = bp["exit_on_kijun_break"]
                b_use_rsi = bp.get("enable_rsi_filter", False)
                b_use_adx = bp.get("enable_adx_filter", False)
                b_use_kj_s = bp.get("use_kijun_stop", True)
                b_use_atr_s = bp.get("use_atr_stop", True)
                b_use_tp = bp.get("use_atr_tp", False)
                b_tp_mult = bp.get("atr_tp_mult", 3.0)

                grid4 = []
                seen4 = set()

                # ±1 on tenkan, ±2 on kijun, ±5 on senkou_b, ±2 on displacement, ±0.25 on ATR
                tk_fine = [max(5, base_tk + d) for d in [-2, -1, 0, 1, 2]]
                kj_fine = [max(12, base_kj + d) for d in [-4, -2, -1, 0, 1, 2, 4]]
                sb_fine = [max(30, base_sb + d) for d in [-8, -4, 0, 4, 8]]
                disp_fine = [max(8, base_disp + d) for d in [-3, -1, 0, 1, 3]]
                atr_fine = [round(max(0.5, base_atr + d), 2) for d in [-0.5, -0.25, 0, 0.25, 0.5]]

                for tk in tk_fine:
                    for kj in kj_fine:
                        if tk >= kj:
                            continue
                        for sb in sb_fine:
                            if kj >= sb:
                                continue
                            for disp in disp_fine:
                                for atr_m in atr_fine:
                                    key = (tk, kj, sb, disp, atr_m)
                                    if key not in seen4:
                                        seen4.add(key)
                                        grid4.append((tk, kj, sb, disp, atr_m))

                # Cap grid4
                if len(grid4) > 2000:
                    grid4 = grid4[:2000]

                optimizer_state["total"] = progress_offset + len(grid4)
                optimizer_state["log"].append(f"  Ultra-fine around best: {len(grid4)} combos")
                optimizer_state["log"].append(f"  Base: TK={base_tk} KJ={base_kj} SB={base_sb} D={base_disp} ATR={base_atr}")
                results4 = []
                none_count4 = 0

                for idx, (tk, kj, sb, disp, atr_m) in enumerate(grid4):
                    optimizer_state["progress"] = progress_offset + idx + 1
                    result = _run_ichimoku_single(
                        tenkan=tk, kijun=kj, senkou_b=sb, disp=disp,
                        atr_mult=atr_m, req_tk=b_req_tk, req_cloud=b_req_cloud,
                        req_color=b_req_color, req_chikou=b_req_chi, req_slope=b_req_slope,
                        use_rsi=b_use_rsi, use_adx=b_use_adx,
                        exit_tk=b_ex_tk, exit_cloud=b_ex_cloud, exit_kijun=b_ex_kijun,
                        use_kijun_s=b_use_kj_s, use_atr_s=b_use_atr_s,
                        use_tp=b_use_tp, tp_mult=b_tp_mult)
                    if result is None:
                        none_count4 += 1
                    elif result:
                        results4.append(result)
                        if len(results4) % 15 == 0 or len(results4) <= 3:
                            combined = sorted(all_results + results4, key=lambda x: x["score"], reverse=True)
                            optimizer_state["results"] = combined[:20]
                            optimizer_state["best"] = combined[0]

                results4.sort(key=lambda x: x["score"], reverse=True)
                all_results.extend(results4)
                optimizer_state["log"].append(f"  Phase 4 done: {len(results4)} valid, {none_count4} no-trade")
                if results4:
                    b = results4[0]
                    optimizer_state["log"].append(f"  Best P4: {b['metrics']['total_return']}% ret, {b['metrics']['max_drawdown']}% DD, PF {b['metrics']['profit_factor']}")

            # ----- FINAL: Sort all results across all phases -----
            all_results.sort(key=lambda x: x["score"], reverse=True)
            optimizer_state["results"] = all_results[:20]
            optimizer_state["best"] = all_results[0] if all_results else None
            total_tested = sum(1 for _ in all_results)
            optimizer_state["log"].append(f"═══ ALL PHASES COMPLETE: {len(all_results)} total valid results ═══")
            if all_results:
                b = all_results[0]
                optimizer_state["log"].append(f"  🏆 BEST OVERALL: {b['metrics']['total_return']}% ret, {b['metrics']['max_drawdown']}% DD, PF {b['metrics']['profit_factor']}, Score {b['score']}")

        elif strategy_type == "tanker":
            # =================================================================
            # ALTCOIN TREND TANKER — 3-Phase Progressive Optimizer
            # =================================================================
            all_results = []

            # ----- PHASE 1: Broad Search — Donchian × EMA × ATR × Direction -----
            optimizer_state["phase"] = "Phase 1/3: Broad Donchian + EMA Search"
            optimizer_state["log"].append("═══ TANKER Phase 1: Broad Search ═══")

            grid1 = []
            for don in [10, 14, 18, 20, 25, 30, 40, 50]:
                for ema_len in [21, 34, 50, 55, 89, 100, 120]:
                    for atr_m in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
                        for use_stop in [True, False]:
                            for (el, es) in [(True, False), (False, True), (True, True)]:
                                grid1.append((don, ema_len, use_stop, 14, atr_m, el, es))

            optimizer_state["total"] = len(grid1)
            optimizer_state["log"].append(f"  8 donchian × 7 EMA × 6 ATR × 2 stop × 3 dir = {len(grid1)} combos")
            results1 = []
            none_count = 0
            progress_offset = 0

            for idx, (don, ema_len, use_stop, atr_l, atr_m, el, es) in enumerate(grid1):
                optimizer_state["progress"] = idx + 1
                if optimizer_state["stop_requested"]:
                    break
                result = _run_tanker_single(don_len=don, exit_ema_len=ema_len,
                                           use_atr_stop=use_stop, atr_len=atr_l, atr_mult=atr_m,
                                           enable_longs=el, enable_shorts=es)
                if result is None:
                    none_count += 1
                elif result:
                    results1.append(result)
                    if len(results1) % 10 == 0 or len(results1) <= 3:
                        sorted_so_far = sorted(results1, key=lambda x: x["score"], reverse=True)
                        optimizer_state["results"] = sorted_so_far[:20]
                        optimizer_state["best"] = sorted_so_far[0]

            results1.sort(key=lambda x: x["score"], reverse=True)
            all_results.extend(results1)
            optimizer_state["log"].append(f"  Phase 1 done: {len(results1)} valid, {none_count} no-trade")
            if results1:
                b = results1[0]
                optimizer_state["log"].append(f"  Best P1: {b['metrics']['total_return']}% ret, {b['metrics']['max_drawdown']}% DD, PF {b['metrics']['profit_factor']}")
            progress_offset += len(grid1)

            # ----- PHASE 2: Fine-tune Donchian + EMA around best -----
            if results1:
                optimizer_state["phase"] = "Phase 2/3: Fine-Tune Donchian + EMA"
                optimizer_state["log"].append("═══ TANKER Phase 2: Period Fine-Tuning ═══")

                top3 = results1[:3]
                grid2 = []
                seen = set()

                for best in top3:
                    bp = best["params"]
                    base_don = bp["don_len"]
                    base_ema = bp["exit_ema_len"]
                    base_atr_m = bp["atr_mult"]
                    b_use_stop = bp["use_atr_stop"]
                    b_el = bp["enable_longs"]
                    b_es = bp["enable_shorts"]

                    don_range = [max(5, base_don + d) for d in [-5, -3, -2, -1, 0, 1, 2, 3, 5]]
                    ema_range = [max(10, base_ema + d) for d in [-15, -10, -5, -3, 0, 3, 5, 10, 15]]
                    atr_range = [round(max(0.5, base_atr_m + d), 2) for d in [-0.5, -0.25, 0, 0.25, 0.5]]

                    for don in don_range:
                        for ema_l in ema_range:
                            for atr_m in atr_range:
                                key = (don, ema_l, atr_m, b_use_stop, b_el, b_es)
                                if key not in seen:
                                    seen.add(key)
                                    grid2.append((don, ema_l, b_use_stop, 14, atr_m, b_el, b_es))

                optimizer_state["total"] = progress_offset + len(grid2)
                optimizer_state["log"].append(f"  Fine-tuning around top 3: {len(grid2)} combos")
                results2 = []
                none_count2 = 0

                for idx, (don, ema_len, use_stop, atr_l, atr_m, el, es) in enumerate(grid2):
                    optimizer_state["progress"] = progress_offset + idx + 1
                    result = _run_tanker_single(don_len=don, exit_ema_len=ema_len,
                                               use_atr_stop=use_stop, atr_len=atr_l, atr_mult=atr_m,
                                               enable_longs=el, enable_shorts=es)
                    if result is None:
                        none_count2 += 1
                    elif result:
                        results2.append(result)
                        if len(results2) % 10 == 0 or len(results2) <= 3:
                            combined = sorted(all_results + results2, key=lambda x: x["score"], reverse=True)
                            optimizer_state["results"] = combined[:20]
                            optimizer_state["best"] = combined[0]

                results2.sort(key=lambda x: x["score"], reverse=True)
                all_results.extend(results2)
                optimizer_state["log"].append(f"  Phase 2 done: {len(results2)} valid, {none_count2} no-trade")
                if results2:
                    b = results2[0]
                    optimizer_state["log"].append(f"  Best P2: {b['metrics']['total_return']}% ret, {b['metrics']['max_drawdown']}% DD, PF {b['metrics']['profit_factor']}")
                progress_offset += len(grid2)

            # ----- PHASE 3: Ultra-Fine-Tune + ATR Period search -----
            combined_so_far = sorted(all_results, key=lambda x: x["score"], reverse=True)
            if combined_so_far:
                optimizer_state["phase"] = "Phase 3/3: Ultra-Fine-Tune + ATR Period"
                optimizer_state["log"].append("═══ TANKER Phase 3: Ultra-Fine-Tune ═══")

                top1 = combined_so_far[0]
                bp = top1["params"]
                base_don = bp["don_len"]
                base_ema = bp["exit_ema_len"]
                base_atr_m = bp["atr_mult"]
                b_use_stop = bp["use_atr_stop"]
                b_el = bp["enable_longs"]
                b_es = bp["enable_shorts"]

                grid3 = []
                seen3 = set()

                don_fine = [max(5, base_don + d) for d in [-2, -1, 0, 1, 2]]
                ema_fine = [max(10, base_ema + d) for d in [-4, -2, -1, 0, 1, 2, 4]]
                atr_fine = [round(max(0.5, base_atr_m + d), 2) for d in [-0.3, -0.15, 0, 0.15, 0.3]]
                atr_len_range = [10, 14, 20, 28]

                for don in don_fine:
                    for ema_l in ema_fine:
                        for atr_m in atr_fine:
                            for atr_l in atr_len_range:
                                key = (don, ema_l, atr_m, atr_l)
                                if key not in seen3:
                                    seen3.add(key)
                                    grid3.append((don, ema_l, b_use_stop, atr_l, atr_m, b_el, b_es))

                optimizer_state["total"] = progress_offset + len(grid3)
                optimizer_state["log"].append(f"  Ultra-fine around best: {len(grid3)} combos")
                results3 = []
                none_count3 = 0

                for idx, (don, ema_len, use_stop, atr_l, atr_m, el, es) in enumerate(grid3):
                    optimizer_state["progress"] = progress_offset + idx + 1
                    result = _run_tanker_single(don_len=don, exit_ema_len=ema_len,
                                               use_atr_stop=use_stop, atr_len=atr_l, atr_mult=atr_m,
                                               enable_longs=el, enable_shorts=es)
                    if result is None:
                        none_count3 += 1
                    elif result:
                        results3.append(result)
                        if len(results3) % 10 == 0 or len(results3) <= 3:
                            combined = sorted(all_results + results3, key=lambda x: x["score"], reverse=True)
                            optimizer_state["results"] = combined[:20]
                            optimizer_state["best"] = combined[0]

                results3.sort(key=lambda x: x["score"], reverse=True)
                all_results.extend(results3)
                optimizer_state["log"].append(f"  Phase 3 done: {len(results3)} valid, {none_count3} no-trade")
                if results3:
                    b = results3[0]
                    optimizer_state["log"].append(f"  Best P3: {b['metrics']['total_return']}% ret, {b['metrics']['max_drawdown']}% DD, PF {b['metrics']['profit_factor']}")

            # ----- FINAL -----
            all_results.sort(key=lambda x: x["score"], reverse=True)
            optimizer_state["results"] = all_results[:20]
            optimizer_state["best"] = all_results[0] if all_results else None
            optimizer_state["log"].append(f"═══ ALL PHASES COMPLETE: {len(all_results)} total valid results ═══")
            if all_results:
                b = all_results[0]
                optimizer_state["log"].append(f"  🏆 BEST OVERALL: {b['metrics']['total_return']}% ret, {b['metrics']['max_drawdown']}% DD, PF {b['metrics']['profit_factor']}, Score {b['score']}")

        elif strategy_type == "sweet":
            optimizer_state["phase"] = "Sweet v4.4.3: Multi-Filter Trend"
            optimizer_state["log"].append("Starting Sweet v4.4.3 Optimization...")

            # Sweet optimizer grid — key parameters to tune
            # Supertrend: length x multiplier
            # Gaussian exit: period x tr_mult
            # Chandelier: lookback x multiplier
            # Filters: HMA len, TEMA len, DMI len, Chop len
            grid = []
            for st_len in [15, 22, 30]:
                for st_mult in [3.0, 5.0, 5.1813, 7.0]:
                    for gauss_per in [72, 144, 200]:
                        for gauss_tr in [0.4, 0.655, 1.0]:
                            for ch_mult in [1.5, 1.8788, 2.5]:
                                grid.append((st_len, st_mult, gauss_per, gauss_tr, ch_mult))

            optimizer_state["total"] = len(grid)
            optimizer_state["log"].append(f"  Grid size: {len(grid)} combinations")
            optimizer_state["log"].append(f"  ST length x ST mult x Gauss period x Gauss TR x Ch mult")
            results = []
            none_count = 0

            for idx, (st_len, st_mult, gauss_per, gauss_tr, ch_mult) in enumerate(grid):
                optimizer_state["progress"] = idx + 1
                if optimizer_state["stop_requested"]:
                    break
                result = _run_sweet_single(
                    st_len=st_len, st_mult=st_mult,
                    gauss_per=gauss_per, gauss_tr=gauss_tr,
                    hma_len=68, chop_len=7, tema_len=95, dmi_len=56,
                    ch_look=4, ch_mult=ch_mult,
                    use_hma=True, use_chop=True, use_tema=True,
                    use_dmi=True, use_ch=True, use_gauss=True)
                if result is None:
                    none_count += 1
                elif result:
                    results.append(result)
                    if len(results) % 5 == 0 or len(results) <= 3:
                        sorted_so_far = sorted(results, key=lambda x: x["score"], reverse=True)
                        optimizer_state["results"] = sorted_so_far[:20]
                        optimizer_state["best"] = sorted_so_far[0]

            results.sort(key=lambda x: x["score"], reverse=True)
            optimizer_state["results"] = results[:20]
            optimizer_state["best"] = results[0] if results else None
            optimizer_state["log"].append(f"Done: {len(results)} valid, {none_count} no-trade")

        elif strategy_type == "ultimate":
            optimizer_state["phase"] = "Ultimate: Gaussian + Filters"
            optimizer_state["log"].append("Starting Ultimate Strategy Optimization...")

            filter_combos = [
                (False, False, False), (True, False, False), (False, True, False),
                (False, False, True), (True, True, False), (True, False, True),
                (False, True, True), (True, True, True),
            ]

            grid = []
            for src in ["hlc3", "close", "hl2", "ohlc4"]:
                for period in [72, 100, 144, 200, 300]:
                    for npoles in [2, 3, 4]:
                        for tr in [0.8, 1.414, 2.0, 4.0, 5.828]:
                            for atr_mult in [1.5, 2.0, 3.0]:
                                for exit_t in ["midline", "opposite_band"]:
                                    for (ut, ur, uw) in filter_combos:
                                        grid.append((src, period, npoles, tr, atr_mult, exit_t, ut, ur, uw))

            optimizer_state["total"] = len(grid)
            optimizer_state["log"].append(f"  Grid size: {len(grid)} combinations")
            optimizer_state["log"].append(f"  Filter combos: 8 (None, T, R, W, TR, TW, RW, TRW)")
            results = []
            none_count = 0

            for idx, (src, period, npoles, tr, atr_mult, exit_t, ut, ur, uw) in enumerate(grid):
                optimizer_state["progress"] = idx + 1
                if optimizer_state["stop_requested"]:
                    break
                result = _run_ultimate_single(src, period, npoles, tr, atr_mult, exit_t,
                                              use_trend=ut, use_rsi=ur, use_width=uw)
                if result is None:
                    none_count += 1
                elif result:
                    results.append(result)
                    if len(results) % 10 == 0 or len(results) <= 5:
                        sorted_so_far = sorted(results, key=lambda x: x["score"], reverse=True)
                        optimizer_state["results"] = sorted_so_far[:20]
                        optimizer_state["best"] = sorted_so_far[0]

            results.sort(key=lambda x: x["score"], reverse=True)
            optimizer_state["results"] = results[:20]
            optimizer_state["best"] = results[0] if results else None
            optimizer_state["log"].append(f"Done: {len(results)} valid, {none_count} no-trade")

        else:
            # V4.0 optimizer
            optimizer_state["phase"] = "V4.0: Gaussian Core"
            optimizer_state["log"].append("Starting V4.0 Strategy Optimization...")

            grid = []
            for src in ["hlc3", "close", "hl2", "ohlc4"]:
                for period in [72, 100, 144, 200, 300, 545]:
                    for npoles in [2, 3, 4, 5]:
                        for tr in [0.8, 1.414, 2.0, 4.0, 5.828]:
                            for rl, fr in [(True, True), (True, False), (False, False)]:
                                grid.append((src, period, npoles, tr, rl, fr))

            optimizer_state["total"] = len(grid)
            optimizer_state["log"].append(f"  Grid size: {len(grid)} combinations")
            results = []
            none_count = 0

            for idx, (src, period, npoles, tr, rl, fr) in enumerate(grid):
                optimizer_state["progress"] = idx + 1
                if optimizer_state["stop_requested"]:
                    break
                result = _run_v4_single(src, period, npoles, tr, rl, fr)
                if result is None:
                    none_count += 1
                elif result:
                    results.append(result)
                    if len(results) % 20 == 0 or idx < 10:
                        sorted_so_far = sorted(results, key=lambda x: x["score"], reverse=True)
                        optimizer_state["results"] = sorted_so_far[:20]
                        optimizer_state["best"] = sorted_so_far[0]

            results.sort(key=lambda x: x["score"], reverse=True)
            optimizer_state["results"] = results[:20]
            optimizer_state["best"] = results[0] if results else None
            optimizer_state["log"].append(f"Done: {len(results)} valid, {none_count} no-trade")

        if optimizer_state["best"]:
            b = optimizer_state["best"]
            optimizer_state["log"].append(f"  Best: ret={b['metrics']['total_return']}% "
                                          f"DD={b['metrics']['max_drawdown']}% score={b['score']}")
        optimizer_state["log"].append("OPTIMIZATION COMPLETE!")
        optimizer_state["phase"] = "Complete"

    except Exception as e:
        import traceback
        optimizer_state["log"].append(f"FATAL ERROR: {str(e)}")
        optimizer_state["log"].append(traceback.format_exc()[:200])
        print(f"OPTIMIZER FATAL: {e}", flush=True)
        traceback.print_exc()

    if optimizer_state["stop_requested"]:
        optimizer_state["log"].append("⛔ OPTIMIZER STOPPED by user.")
        optimizer_state["phase"] = "STOPPED"
    optimizer_state["running"] = False
    optimizer_state["stop_requested"] = False


# ============================================================
# HTML TEMPLATE
# ============================================================
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Strategy Backtester</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { background: #0a0e1a; color: #e0e0e0; font-family: 'Segoe UI', Tahoma, sans-serif; }

        .header { background: #111827; padding: 12px 20px; border-bottom: 2px solid #0aff68;
                   display: flex; align-items: center; justify-content: space-between; }
        .header h1 { color: #0aff68; font-size: 20px; }
        .header .subtitle { color: #666; font-size: 13px; }

        .tabs { display: flex; background: #111827; border-bottom: 1px solid #333; padding: 0 20px; }
        .tab { padding: 10px 24px; cursor: pointer; color: #888; border-bottom: 3px solid transparent;
               font-size: 14px; font-weight: 600; transition: all 0.2s; }
        .tab:hover { color: #ccc; }
        .tab.active { color: #0aff68; border-bottom-color: #0aff68; }

        .content { display: flex; height: calc(100vh - 95px); }
        .panel-left { width: 340px; min-width: 340px; background: #111827; border-right: 1px solid #333;
                      overflow-y: auto; padding: 15px; }
        .panel-right { flex: 1; overflow-y: auto; padding: 15px; }

        .section { margin-bottom: 15px; }
        .section-title { color: #0aff68; font-size: 13px; font-weight: 700; text-transform: uppercase;
                         letter-spacing: 1px; margin-bottom: 8px; padding-bottom: 4px; border-bottom: 1px solid #333; }

        .param-row { display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; }
        .param-label { color: #aaa; font-size: 12px; flex: 1; }
        .param-input { width: 80px; background: #1a1f36; border: 1px solid #333; color: #fff;
                       padding: 4px 8px; border-radius: 4px; font-size: 13px; text-align: right; }
        .param-input:focus { border-color: #0aff68; outline: none; }
        .param-select { width: 130px; background: #1a1f36; border: 1px solid #333; color: #fff;
                        padding: 4px 8px; border-radius: 4px; font-size: 13px; }
        .param-check { width: 18px; height: 18px; accent-color: #0aff68; cursor: pointer; }

        .btn { padding: 10px 20px; border: none; border-radius: 6px; font-size: 14px; font-weight: 600;
               cursor: pointer; transition: all 0.2s; width: 100%; margin-top: 10px; }
        .btn-run { background: #0aff68; color: #000; }
        .btn-run:hover { background: #08dd5a; }
        .btn-run:disabled { background: #333; color: #666; cursor: not-allowed; }
        .btn-optimize { background: #ffd700; color: #000; }
        .btn-optimize:hover { background: #eec900; }

        .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                        gap: 10px; margin-bottom: 15px; }
        .metric-card { background: #111827; border: 1px solid #222; border-radius: 8px;
                       padding: 12px; text-align: center; }
        .metric-card .label { color: #666; font-size: 11px; text-transform: uppercase; margin-bottom: 3px; }
        .metric-card .value { font-size: 22px; font-weight: 700; }
        .green { color: #0aff68; } .red { color: #ff0a5a; } .yellow { color: #ffd700; } .white { color: #fff; }

        .chart-box { background: #111827; border: 1px solid #222; border-radius: 8px;
                     padding: 10px; margin-bottom: 12px; }
        .chart-title { color: #0aff68; font-size: 13px; font-weight: 600; margin-bottom: 5px; }

        .tab-content { display: none; }
        .tab-content.active { display: flex; }

        .log-box { background: #0a0e1a; border: 1px solid #333; border-radius: 6px; padding: 10px;
                   font-family: monospace; font-size: 12px; max-height: 300px; overflow-y: auto; margin-top: 10px; }
        .log-line { color: #888; margin-bottom: 2px; }
        .log-line.highlight { color: #0aff68; }

        .opt-table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 10px; }
        .opt-table th { background: #111827; color: #0aff68; padding: 6px; text-align: left; border-bottom: 2px solid #333; }
        .opt-table td { padding: 5px 6px; border-bottom: 1px solid #1a1a2e; }
        .opt-table tr:hover { background: #1a1f36; }

        .progress-bar { height: 4px; background: #222; border-radius: 2px; margin-top: 10px; }
        .progress-fill { height: 100%; background: #0aff68; border-radius: 2px; transition: width 0.3s; }

        .spinner { display: inline-block; width: 16px; height: 16px; border: 2px solid #333;
                   border-top-color: #0aff68; border-radius: 50%; animation: spin 0.8s linear infinite; }
        @keyframes spin { to { transform: rotate(360deg); } }
    </style>
</head>
<body>
    <div class="header">
        <div>
            <h1>Strategy Backtester</h1>
            <div class="subtitle">ETHUSD 4H | Ichimoku + Sweet + RSI(2) + Gaussian Channel</div>
        </div>
        <div class="subtitle" id="dataInfo">Loading...</div>
    </div>

    <div class="tabs">
        <div class="tab active" onclick="switchTab('backtest')">Quick Backtest</div>
        <div class="tab" onclick="switchTab('optimizer')">Grid Optimizer</div>
        <div class="tab" onclick="switchTab('custom')">Custom Optimizer</div>
    </div>

    <!-- ============== QUICK BACKTEST TAB ============== -->
    <div id="tab-backtest" class="tab-content active">
        <div class="panel-left">
            <div class="section">
                <div class="section-title">Strategy</div>
                <div class="param-row">
                    <span class="param-label">Mode</span>
                    <select id="strategy" class="param-select" onchange="toggleStrategyParams()">
                        <option value="ichimoku" selected>Ichimoku Advanced</option>
                        <option value="tanker">Altcoin Trend Tanker</option>
                        <option value="sweet">Sweet v4.4.3</option>
                        <option value="rsi2">RSI(2) Mean Reversion</option>
                        <option value="ultimate">Ultimate (Gaussian MR)</option>
                        <option value="v4">V4.0 (Breakout)</option>
                    </select>
                </div>
            </div>

            <!-- Altcoin Trend Tanker parameters -->
            <div id="tanker-params" style="display:none;">
                <div class="section">
                    <div class="section-title">Donchian Breakout</div>
                    <div class="param-row">
                        <span class="param-label">Donchian Length</span>
                        <input type="number" id="tk_don_len" class="param-input" value="20" min="5" max="100">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Exit EMA Length</span>
                        <input type="number" id="tk_ema_len" class="param-input" value="50" min="5" max="200">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">ATR Disaster Stop</div>
                    <div class="param-row">
                        <span class="param-label">Enable ATR Stop</span>
                        <input type="checkbox" id="tk_use_atr" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">ATR Length</span>
                        <input type="number" id="tk_atr_len" class="param-input" value="14" min="2" max="50">
                    </div>
                    <div class="param-row">
                        <span class="param-label">ATR Multiplier</span>
                        <input type="number" id="tk_atr_mult" class="param-input" value="3.0" step="0.1" min="0.5" max="10">
                    </div>
                </div>
            </div>

            <!-- Ichimoku Advanced parameters (default) -->
            <div id="ichimoku-params">
                <div class="section">
                    <div class="section-title">Ichimoku Periods</div>
                    <div class="param-row">
                        <span class="param-label">Tenkan (Conversion)</span>
                        <input type="number" id="ik_tenkan" class="param-input" value="20" min="1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Kijun (Base)</span>
                        <input type="number" id="ik_kijun" class="param-input" value="60" min="1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Senkou B (Lead B)</span>
                        <input type="number" id="ik_senkou_b" class="param-input" value="120" min="1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Displacement</span>
                        <input type="number" id="ik_displacement" class="param-input" value="30" min="1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Entry Confirmations</div>
                    <div class="param-row">
                        <span class="param-label">TK Cross Required</span>
                        <input type="checkbox" id="ik_tk_cross" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">Price vs Cloud</span>
                        <input type="checkbox" id="ik_price_cloud" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">Cloud Color</span>
                        <input type="checkbox" id="ik_cloud_color" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">Chikou Confirm</span>
                        <input type="checkbox" id="ik_chikou" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">Kijun Slope</span>
                        <input type="checkbox" id="ik_kijun_slope" class="param-check">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Optional Filters</div>
                    <div class="param-row">
                        <span class="param-label">RSI Filter</span>
                        <input type="checkbox" id="ik_rsi" class="param-check">
                    </div>
                    <div class="param-row">
                        <span class="param-label">RSI Period</span>
                        <input type="number" id="ik_rsi_period" class="param-input" value="14" min="2">
                    </div>
                    <div class="param-row">
                        <span class="param-label">RSI Long &gt;</span>
                        <input type="number" id="ik_rsi_long" class="param-input" value="50" min="1" max="99">
                    </div>
                    <div class="param-row">
                        <span class="param-label">RSI Short &lt;</span>
                        <input type="number" id="ik_rsi_short" class="param-input" value="50" min="1" max="99">
                    </div>
                    <div class="param-row">
                        <span class="param-label">ADX Filter</span>
                        <input type="checkbox" id="ik_adx" class="param-check">
                    </div>
                    <div class="param-row">
                        <span class="param-label">ADX Threshold</span>
                        <input type="number" id="ik_adx_thresh" class="param-input" value="20" min="1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Exit Conditions</div>
                    <div class="param-row">
                        <span class="param-label">Exit on TK Cross</span>
                        <input type="checkbox" id="ik_exit_tk" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">Exit on Cloud Break</span>
                        <input type="checkbox" id="ik_exit_cloud" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">Exit on Kijun Break</span>
                        <input type="checkbox" id="ik_exit_kijun" class="param-check">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Exit on Kumo Twist</span>
                        <input type="checkbox" id="ik_exit_kumo" class="param-check">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Risk Management</div>
                    <div class="param-row">
                        <span class="param-label">Kijun Trailing Stop</span>
                        <input type="checkbox" id="ik_kijun_stop" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">ATR Safety Stop</span>
                        <input type="checkbox" id="ik_atr_stop" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">ATR Period</span>
                        <input type="number" id="ik_atr_period" class="param-input" value="14" min="2">
                    </div>
                    <div class="param-row">
                        <span class="param-label">ATR Stop Mult</span>
                        <input type="number" id="ik_atr_mult" class="param-input" value="2.5" step="0.1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">ATR Take Profit</span>
                        <input type="checkbox" id="ik_atr_tp" class="param-check">
                    </div>
                    <div class="param-row">
                        <span class="param-label">ATR TP Mult</span>
                        <input type="number" id="ik_tp_mult" class="param-input" value="3.0" step="0.1">
                    </div>
                </div>
            </div>

            <!-- Sweet v4.4.3 parameters -->
            <div id="sweet-params" style="display:none;">
                <div class="section">
                    <div class="section-title">Entry: Supertrend</div>
                    <div class="param-row">
                        <span class="param-label">ATR Length</span>
                        <input type="number" id="sw_st_length" class="param-input" value="22" min="1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Multiplier</span>
                        <input type="number" id="sw_st_mult" class="param-input" value="5.1813" step="0.1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Exit: Gaussian Channel</div>
                    <div class="param-row">
                        <span class="param-label">Enable Gaussian Exit</span>
                        <input type="checkbox" id="sw_gauss_exit" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">Sampling Period</span>
                        <input type="number" id="sw_gauss_period" class="param-input" value="144" min="2">
                    </div>
                    <div class="param-row">
                        <span class="param-label">TR Multiplier</span>
                        <input type="number" id="sw_gauss_tr" class="param-input" value="0.655" step="0.01">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Reduced Lag</span>
                        <input type="checkbox" id="sw_gauss_lag" class="param-check" checked>
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Exit: ZLAG (Optional)</div>
                    <div class="param-row">
                        <span class="param-label">Enable ZLAG Exit</span>
                        <input type="checkbox" id="sw_zlag_exit" class="param-check">
                    </div>
                    <div class="param-row">
                        <span class="param-label">ZLAG Period</span>
                        <input type="number" id="sw_zlag_period" class="param-input" value="541" min="1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Filters</div>
                    <div class="param-row">
                        <span class="param-label">HMA Filter</span>
                        <input type="checkbox" id="sw_hma" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">HMA Length</span>
                        <input type="number" id="sw_hma_len" class="param-input" value="68" min="1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Choppiness Filter</span>
                        <input type="checkbox" id="sw_chop" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">CHOP Length</span>
                        <input type="number" id="sw_chop_len" class="param-input" value="7" min="1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">TEMA Filter</span>
                        <input type="checkbox" id="sw_tema" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">TEMA Length</span>
                        <input type="number" id="sw_tema_len" class="param-input" value="95" min="1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">DMI Filter</span>
                        <input type="checkbox" id="sw_dmi" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">DMI Length</span>
                        <input type="number" id="sw_dmi_len" class="param-input" value="56" min="1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Momentum Filter</span>
                        <input type="checkbox" id="sw_mom" class="param-check">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Momentum Length</span>
                        <input type="number" id="sw_mom_len" class="param-input" value="270" min="1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">SMA Filter</span>
                        <input type="checkbox" id="sw_sma" class="param-check">
                    </div>
                    <div class="param-row">
                        <span class="param-label">SMA Length</span>
                        <input type="number" id="sw_sma_len" class="param-input" value="120" min="1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Chandelier Exit</div>
                    <div class="param-row">
                        <span class="param-label">Enable Chandelier</span>
                        <input type="checkbox" id="sw_chandelier" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">Lookback Length</span>
                        <input type="number" id="sw_ch_look" class="param-input" value="4" min="1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Multiplier</span>
                        <input type="number" id="sw_ch_mult" class="param-input" value="1.8788" step="0.001">
                    </div>
                </div>
            </div>

            <!-- RSI(2) parameters -->
            <div id="rsi2-params" style="display:none;">
                <div class="section">
                    <div class="section-title">RSI Signal</div>
                    <div class="param-row">
                        <span class="param-label">RSI Period</span>
                        <input type="number" id="r2_rsi_period" class="param-input" value="2" min="1" max="14">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Long Entry (RSI &lt;)</span>
                        <input type="number" id="r2_rsi_long" class="param-input" value="10" min="1" max="50">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Short Entry (RSI &gt;)</span>
                        <input type="number" id="r2_rsi_short" class="param-input" value="90" min="50" max="99">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Trend & Exit</div>
                    <div class="param-row">
                        <span class="param-label">Trend SMA Period</span>
                        <input type="number" id="r2_trend_sma" class="param-input" value="200" min="10">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Exit SMA Period</span>
                        <input type="number" id="r2_exit_sma" class="param-input" value="5" min="2">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Risk Management</div>
                    <div class="param-row">
                        <span class="param-label">ATR Stop Loss</span>
                        <input type="checkbox" id="r2_use_atr" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">ATR Period</span>
                        <input type="number" id="r2_atr_period" class="param-input" value="14" min="2">
                    </div>
                    <div class="param-row">
                        <span class="param-label">ATR Stop Multiplier</span>
                        <input type="number" id="r2_atr_mult" class="param-input" value="3.0" step="0.5">
                    </div>
                </div>
            </div>

            <!-- Gaussian Channel params (shared by Ultimate & V4) -->
            <div id="gaussian-params" style="display:none;">
                <div class="section">
                    <div class="section-title">Gaussian Channel</div>
                    <div class="param-row">
                        <span class="param-label">Source</span>
                        <select id="source_type" class="param-select">
                            <option value="hlc3" selected>HLC3</option>
                            <option value="close">Close</option>
                            <option value="hl2">HL2</option>
                            <option value="ohlc4">OHLC4</option>
                        </select>
                    </div>
                    <div class="param-row">
                        <span class="param-label">Poles</span>
                        <input type="number" id="poles" class="param-input" value="4" min="1" max="9">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Sampling Period</span>
                        <input type="number" id="sampling_period" class="param-input" value="144" min="2">
                    </div>
                    <div class="param-row">
                        <span class="param-label">TR Multiplier</span>
                        <input type="number" id="tr_multiplier" class="param-input" value="1.414" step="0.1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Reduced Lag</span>
                        <input type="checkbox" id="reduced_lag" class="param-check">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Fast Response</span>
                        <input type="checkbox" id="fast_response" class="param-check">
                    </div>
                </div>
            </div>

            <!-- Ultimate-only parameters -->
            <div id="ultimate-params" style="display:none;">
                <div class="section">
                    <div class="section-title">Filters</div>
                    <div class="param-row">
                        <span class="param-label">Trend Filter (Slope)</span>
                        <input type="checkbox" id="use_trend_filter" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">RSI Filter</span>
                        <input type="checkbox" id="use_rsi_filter" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">RSI Period</span>
                        <input type="number" id="rsi_period" class="param-input" value="14" min="2">
                    </div>
                    <div class="param-row">
                        <span class="param-label">RSI Long &lt; (Oversold)</span>
                        <input type="number" id="rsi_long_threshold" class="param-input" value="40" min="10" max="50">
                    </div>
                    <div class="param-row">
                        <span class="param-label">RSI Short &gt; (Overbought)</span>
                        <input type="number" id="rsi_short_threshold" class="param-input" value="60" min="50" max="90">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Channel Width Filter</span>
                        <input type="checkbox" id="use_channel_width_filter" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">Min Width %</span>
                        <input type="number" id="min_channel_width_pct" class="param-input" value="2.0" step="0.5" min="0">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Risk / Exit</div>
                    <div class="param-row">
                        <span class="param-label">ATR Stop Loss</span>
                        <input type="checkbox" id="use_atr_stops" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">ATR Period</span>
                        <input type="number" id="atr_period" class="param-input" value="14" min="2">
                    </div>
                    <div class="param-row">
                        <span class="param-label">ATR Stop Multiplier</span>
                        <input type="number" id="atr_stop_multiplier" class="param-input" value="2.0" step="0.1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Exit Target</span>
                        <select id="exit_target" class="param-select">
                            <option value="opposite_band" selected>Opposite Band</option>
                            <option value="midline">Midline</option>
                        </select>
                    </div>
                </div>
            </div>

            <!-- V4-only parameters -->
            <div id="v4-params" style="display:none;">
                <div class="section">
                    <div class="section-title">V4.0 Settings</div>
                    <div class="param-row">
                        <span class="param-label">Max Pyramiding</span>
                        <input type="number" id="max_pyramiding" class="param-input" value="1" min="0" max="100">
                    </div>
                </div>
            </div>

            <div class="section">
                <div class="section-title">Direction</div>
                <div class="param-row">
                    <span class="param-label">Enable Longs</span>
                    <input type="checkbox" id="enable_longs" class="param-check" checked>
                </div>
                <div class="param-row">
                    <span class="param-label">Enable Shorts</span>
                    <input type="checkbox" id="enable_shorts" class="param-check" checked>
                </div>
            </div>

            <button class="btn btn-run" id="btnRun" onclick="runBacktest()">
                Run Backtest
            </button>
        </div>

        <div class="panel-right" id="resultsPanel">
            <div id="metricsGrid" class="metrics-grid"></div>
            <div class="chart-box"><div class="chart-title">Equity Curve</div><div id="equityChart"></div></div>
            <div class="chart-box"><div class="chart-title">Drawdown %</div><div id="ddChart"></div></div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px;">
                <div class="chart-box"><div class="chart-title">P&L Distribution</div><div id="pnlHist"></div></div>
                <div class="chart-box"><div class="chart-title">Cumulative P&L</div><div id="cumChart"></div></div>
            </div>
        </div>
    </div>

    <!-- ============== OPTIMIZER TAB ============== -->
    <div id="tab-optimizer" class="tab-content">
        <div class="panel-left">
            <div class="section">
                <div class="section-title">Optimizer Settings</div>
                <div class="param-row">
                    <span class="param-label">Strategy</span>
                    <select id="opt_strategy" class="param-select" onchange="updateOptDesc()">
                        <option value="ichimoku" selected>Ichimoku Advanced</option>
                        <option value="tanker">Altcoin Trend Tanker</option>
                        <option value="sweet">Sweet v4.4.3</option>
                        <option value="rsi2">RSI(2)</option>
                        <option value="ultimate">Ultimate</option>
                        <option value="v4">V4.0</option>
                    </select>
                </div>
                <p style="color:#888; font-size:12px; margin-bottom:10px;" id="optDesc">
                    Ichimoku 4-Phase optimizer: Periods x ATR x Confirms x Exits x Filters.
                    ~2500-4000 combinations across 4 phases.
                </p>
            </div>

            <div style="display:flex;gap:10px;">
                <button class="btn btn-optimize" id="btnOptimize" onclick="startOptimizer()" style="flex:1;">
                    Start Optimization
                </button>
                <button class="btn" id="btnStopOpt" onclick="stopOptimizer()" style="flex:0 0 auto;background:#ff0a5a;border:1px solid #ff0a5a;padding:8px 18px;display:none;">
                    Stop
                </button>
            </div>

            <div class="progress-bar" style="margin-top:15px;">
                <div class="progress-fill" id="optProgress" style="width:0%"></div>
            </div>
            <div id="optPhase" style="color:#888; font-size:12px; margin-top:5px;"></div>

            <div class="log-box" id="optLog"></div>
        </div>

        <div class="panel-right">
            <div id="optBest" style="margin-bottom:15px;"></div>
            <div class="chart-box">
                <div class="chart-title">Top Optimization Results</div>
                <div style="overflow-x:auto;">
                <table class="opt-table" id="optTable">
                    <thead id="optTableHead">
                        <tr><th>#</th><th>Tenkan</th><th>Kijun</th><th>SenB</th><th>Disp</th><th>ATR</th><th>Confirms</th>
                            <th>Return%</th><th>MaxDD%</th><th>Trades</th><th>WinR%</th><th>PF</th><th>Score</th></tr>
                    </thead>
                    <tbody id="optTableBody"></tbody>
                </table>
                </div>
            </div>
            <div id="optBestMetrics" class="metrics-grid" style="margin-top:15px;"></div>
            <div class="chart-box"><div class="chart-title">Best Strategy — Equity Curve</div><div id="optEquityChart"></div></div>
        </div>
    </div>

    <!-- ============== CUSTOM OPTIMIZER TAB ============== -->
    <div id="tab-custom" class="tab-content">
        <div class="panel-left">
            <div class="section">
                <div class="section-title">Strategy</div>
                <div class="param-row">
                    <span class="param-label">Strategy</span>
                    <select id="cust_strategy" class="param-select" onchange="toggleCustomParams()">
                        <option value="tanker" selected>Altcoin Trend Tanker</option>
                        <option value="ichimoku">Ichimoku Advanced</option>
                    </select>
                </div>
            </div>

            <!-- Tanker custom ranges -->
            <div id="cust-tanker-params">
                <div class="section">
                    <div class="section-title">Donchian Length Range</div>
                    <div class="param-row">
                        <span class="param-label">Min</span>
                        <input type="number" id="cust_don_min" class="param-input" value="10" min="3">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Max</span>
                        <input type="number" id="cust_don_max" class="param-input" value="50" min="3">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Step</span>
                        <input type="number" id="cust_don_step" class="param-input" value="5" min="1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Exit EMA Length Range</div>
                    <div class="param-row">
                        <span class="param-label">Min</span>
                        <input type="number" id="cust_ema_min" class="param-input" value="21" min="5">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Max</span>
                        <input type="number" id="cust_ema_max" class="param-input" value="120" min="5">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Step</span>
                        <input type="number" id="cust_ema_step" class="param-input" value="10" min="1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">ATR Multiplier Range</div>
                    <div class="param-row">
                        <span class="param-label">Min</span>
                        <input type="number" id="cust_atr_mult_min" class="param-input" value="1.5" step="0.1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Max</span>
                        <input type="number" id="cust_atr_mult_max" class="param-input" value="4.0" step="0.1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Step</span>
                        <input type="number" id="cust_atr_mult_step" class="param-input" value="0.5" step="0.1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">ATR Length Range</div>
                    <div class="param-row">
                        <span class="param-label">Min</span>
                        <input type="number" id="cust_atr_len_min" class="param-input" value="14" min="2">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Max</span>
                        <input type="number" id="cust_atr_len_max" class="param-input" value="14" min="2">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Step</span>
                        <input type="number" id="cust_atr_len_step" class="param-input" value="7" min="1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">ATR Stop</div>
                    <div class="param-row">
                        <span class="param-label">Test ATR ON</span>
                        <input type="checkbox" id="cust_atr_on" class="param-check" checked>
                    </div>
                    <div class="param-row">
                        <span class="param-label">Test ATR OFF</span>
                        <input type="checkbox" id="cust_atr_off" class="param-check">
                    </div>
                </div>
            </div>

            <!-- Ichimoku custom ranges -->
            <div id="cust-ichimoku-params" style="display:none;">
                <div class="section">
                    <div class="section-title">Tenkan Period Range</div>
                    <div class="param-row">
                        <span class="param-label">Min</span>
                        <input type="number" id="cust_tk_min" class="param-input" value="7" min="3">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Max</span>
                        <input type="number" id="cust_tk_max" class="param-input" value="25" min="3">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Step</span>
                        <input type="number" id="cust_tk_step" class="param-input" value="3" min="1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Kijun Period Range</div>
                    <div class="param-row">
                        <span class="param-label">Min</span>
                        <input type="number" id="cust_kj_min" class="param-input" value="22" min="10">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Max</span>
                        <input type="number" id="cust_kj_max" class="param-input" value="75" min="10">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Step</span>
                        <input type="number" id="cust_kj_step" class="param-input" value="10" min="1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Senkou B Period Range</div>
                    <div class="param-row">
                        <span class="param-label">Min</span>
                        <input type="number" id="cust_sb_min" class="param-input" value="44" min="20">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Max</span>
                        <input type="number" id="cust_sb_max" class="param-input" value="150" min="20">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Step</span>
                        <input type="number" id="cust_sb_step" class="param-input" value="20" min="1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Displacement Range</div>
                    <div class="param-row">
                        <span class="param-label">Min</span>
                        <input type="number" id="cust_disp_min" class="param-input" value="22" min="5">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Max</span>
                        <input type="number" id="cust_disp_max" class="param-input" value="30" min="5">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Step</span>
                        <input type="number" id="cust_disp_step" class="param-input" value="2" min="1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">ATR Stop Mult Range</div>
                    <div class="param-row">
                        <span class="param-label">Min</span>
                        <input type="number" id="cust_ik_atr_min" class="param-input" value="1.5" step="0.1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Max</span>
                        <input type="number" id="cust_ik_atr_max" class="param-input" value="3.5" step="0.1">
                    </div>
                    <div class="param-row">
                        <span class="param-label">Step</span>
                        <input type="number" id="cust_ik_atr_step" class="param-input" value="0.5" step="0.1">
                    </div>
                </div>
                <div class="section">
                    <div class="section-title">Confirmations (comma-separated per combo)</div>
                    <p style="color:#888;font-size:11px;margin-bottom:5px;">TK=TK Cross, P=Price vs Cloud, C=Cloud Color, Ch=Chikou, S=Slope. One combo per line.</p>
                    <textarea id="cust_confirms" style="width:100%;height:80px;background:#0a0e1a;color:#e0e0e0;border:1px solid #333;border-radius:4px;padding:6px;font-size:12px;font-family:monospace;">TK,P,C,Ch
TK,P,C
TK,P
TK,P,Ch
TK</textarea>
                </div>
            </div>

            <!-- Direction (shared) -->
            <div class="section">
                <div class="section-title">Direction to Test</div>
                <div class="param-row">
                    <span class="param-label">Long Only</span>
                    <input type="checkbox" id="cust_long_only" class="param-check" checked>
                </div>
                <div class="param-row">
                    <span class="param-label">Short Only</span>
                    <input type="checkbox" id="cust_short_only" class="param-check">
                </div>
                <div class="param-row">
                    <span class="param-label">Both (L+S)</span>
                    <input type="checkbox" id="cust_both" class="param-check">
                </div>
            </div>

            <p style="color:#0aff68; font-size:13px; margin:8px 0;" id="custComboCount">Combinations: calculating...</p>

            <div style="display:flex;gap:10px;">
                <button class="btn btn-optimize" id="btnCustomOpt" onclick="startCustomOptimizer()" style="flex:1;">
                    Start Custom Optimization
                </button>
                <button class="btn" id="btnStopCustom" onclick="stopOptimizer()" style="flex:0 0 auto;background:#ff0a5a;border:1px solid #ff0a5a;padding:8px 18px;display:none;">
                    Stop
                </button>
            </div>

            <div class="progress-bar" style="margin-top:15px;">
                <div class="progress-fill" id="custProgress" style="width:0%"></div>
            </div>
            <div id="custPhase" style="color:#888; font-size:12px; margin-top:5px;"></div>

            <div class="log-box" id="custLog"></div>
        </div>

        <div class="panel-right">
            <div id="custBest" style="margin-bottom:15px;"></div>
            <div class="chart-box">
                <div class="chart-title">Custom Optimization Results</div>
                <div style="overflow-x:auto;">
                <table class="opt-table" id="custTable">
                    <thead id="custTableHead">
                        <tr><th>#</th><th>Don</th><th>EMA</th><th>ATR Stop</th><th>ATR Mult</th><th>Dir</th>
                            <th>Return%</th><th>MaxDD%</th><th>Trades</th><th>WinR%</th><th>PF</th><th>Score</th></tr>
                    </thead>
                    <tbody id="custTableBody"></tbody>
                </table>
                </div>
            </div>
            <div class="chart-box"><div class="chart-title">Best Strategy — Equity Curve</div><div id="custEquityChart"></div></div>
        </div>
    </div>

    <script>
    // ========== TAB SWITCHING ==========
    function switchTab(tab) {
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
        document.getElementById('tab-' + tab).classList.add('active');
        event.target.classList.add('active');
    }

    // ========== STRATEGY TOGGLE ==========
    function toggleStrategyParams() {
        const strat = document.getElementById('strategy').value;
        document.getElementById('ichimoku-params').style.display = strat === 'ichimoku' ? 'block' : 'none';
        document.getElementById('tanker-params').style.display = strat === 'tanker' ? 'block' : 'none';
        document.getElementById('sweet-params').style.display = strat === 'sweet' ? 'block' : 'none';
        document.getElementById('rsi2-params').style.display = strat === 'rsi2' ? 'block' : 'none';
        document.getElementById('gaussian-params').style.display = (strat === 'ultimate' || strat === 'v4') ? 'block' : 'none';
        document.getElementById('ultimate-params').style.display = strat === 'ultimate' ? 'block' : 'none';
        document.getElementById('v4-params').style.display = strat === 'v4' ? 'block' : 'none';
    }

    function updateOptDesc() {
        const strat = document.getElementById('opt_strategy').value;
        const desc = {
            ichimoku: 'Ichimoku 4-Phase optimizer: Periods x ATR x Confirms x Exits x Filters. ~2500-4000 combinations across 4 phases.',
            tanker: 'Trend Tanker 3-Phase optimizer: Donchian x EMA x ATR x Direction. ~3000+ combinations across 3 phases.',
            sweet: 'Sweet v4.4.3 optimizer: Supertrend x Gaussian x Chandelier params. 324 combinations (~3-5 min).',
            rsi2: 'RSI(2) optimizer: RSI period x Thresholds x Trend SMA x Exit SMA x ATR. 576 combinations (~1-2 min).',
            ultimate: 'Ultimate optimizer: Source x Period x Poles x TR x ATR x Exit x Filters. 14,400 combinations (~30 min).',
            v4: 'V4.0 optimizer: Source x Period x Poles x TR x Lag/Response. 1,440 combinations (~5 min).'
        };
        document.getElementById('optDesc').innerText = desc[strat] || '';
    }

    // ========== PLOTLY DARK LAYOUT ==========
    const darkLayout = {
        paper_bgcolor: '#111827', plot_bgcolor: '#0a0e1a',
        font: { color: '#e0e0e0', size: 11 },
        margin: { l: 50, r: 15, t: 5, b: 35 },
        xaxis: { gridcolor: '#1a1f36', linecolor: '#333' },
        yaxis: { gridcolor: '#1a1f36', linecolor: '#333' },
        legend: { bgcolor: 'rgba(0,0,0,0.5)', font: { color: '#e0e0e0' } },
    };

    // ========== RUN BACKTEST ==========
    async function runBacktest() {
        const btn = document.getElementById('btnRun');
        btn.disabled = true;
        btn.innerHTML = '<span class="spinner"></span> Running...';

        const strat = document.getElementById('strategy').value;
        let params = {
            strategy: strat,
            enable_longs: document.getElementById('enable_longs').checked,
            enable_shorts: document.getElementById('enable_shorts').checked,
        };

        if (strat === 'ichimoku') {
            params.tenkan_period = +document.getElementById('ik_tenkan').value;
            params.kijun_period = +document.getElementById('ik_kijun').value;
            params.senkou_b_period = +document.getElementById('ik_senkou_b').value;
            params.displacement = +document.getElementById('ik_displacement').value;
            params.require_tk_cross = document.getElementById('ik_tk_cross').checked;
            params.require_price_vs_cloud = document.getElementById('ik_price_cloud').checked;
            params.require_cloud_color = document.getElementById('ik_cloud_color').checked;
            params.require_chikou_confirm = document.getElementById('ik_chikou').checked;
            params.require_kijun_slope = document.getElementById('ik_kijun_slope').checked;
            params.enable_rsi_filter = document.getElementById('ik_rsi').checked;
            params.rsi_period = +document.getElementById('ik_rsi_period').value;
            params.rsi_long_threshold = +document.getElementById('ik_rsi_long').value;
            params.rsi_short_threshold = +document.getElementById('ik_rsi_short').value;
            params.enable_adx_filter = document.getElementById('ik_adx').checked;
            params.adx_threshold = +document.getElementById('ik_adx_thresh').value;
            params.exit_on_tk_cross = document.getElementById('ik_exit_tk').checked;
            params.exit_on_cloud_break = document.getElementById('ik_exit_cloud').checked;
            params.exit_on_kijun_break = document.getElementById('ik_exit_kijun').checked;
            params.exit_on_kumo_twist = document.getElementById('ik_exit_kumo').checked;
            params.use_kijun_stop = document.getElementById('ik_kijun_stop').checked;
            params.use_atr_stop = document.getElementById('ik_atr_stop').checked;
            params.atr_period = +document.getElementById('ik_atr_period').value;
            params.atr_stop_mult = +document.getElementById('ik_atr_mult').value;
            params.use_atr_tp = document.getElementById('ik_atr_tp').checked;
            params.atr_tp_mult = +document.getElementById('ik_tp_mult').value;
        } else if (strat === 'tanker') {
            params.don_len = +document.getElementById('tk_don_len').value;
            params.exit_ema_len = +document.getElementById('tk_ema_len').value;
            params.use_atr_stop = document.getElementById('tk_use_atr').checked;
            params.atr_len = +document.getElementById('tk_atr_len').value;
            params.atr_mult = +document.getElementById('tk_atr_mult').value;
        } else if (strat === 'sweet') {
            params.st_length = +document.getElementById('sw_st_length').value;
            params.st_multiplier = +document.getElementById('sw_st_mult').value;
            params.enable_gaussian_exit = document.getElementById('sw_gauss_exit').checked;
            params.gauss_period = +document.getElementById('sw_gauss_period').value;
            params.gauss_tr_mult = +document.getElementById('sw_gauss_tr').value;
            params.gauss_reduced_lag = document.getElementById('sw_gauss_lag').checked;
            params.enable_zlag_exit = document.getElementById('sw_zlag_exit').checked;
            params.zlag_period = +document.getElementById('sw_zlag_period').value;
            params.use_hma_filter = document.getElementById('sw_hma').checked;
            params.hma_length = +document.getElementById('sw_hma_len').value;
            params.use_chop_filter = document.getElementById('sw_chop').checked;
            params.chop_length = +document.getElementById('sw_chop_len').value;
            params.use_tema_filter = document.getElementById('sw_tema').checked;
            params.tema_length = +document.getElementById('sw_tema_len').value;
            params.use_dmi_filter = document.getElementById('sw_dmi').checked;
            params.dmi_length = +document.getElementById('sw_dmi_len').value;
            params.use_mom_filter = document.getElementById('sw_mom').checked;
            params.mom_length = +document.getElementById('sw_mom_len').value;
            params.use_sma_filter = document.getElementById('sw_sma').checked;
            params.sma_length = +document.getElementById('sw_sma_len').value;
            params.use_chandelier = document.getElementById('sw_chandelier').checked;
            params.ch_lookback = +document.getElementById('sw_ch_look').value;
            params.ch_multiplier = +document.getElementById('sw_ch_mult').value;
        } else if (strat === 'rsi2') {
            params.rsi_period = +document.getElementById('r2_rsi_period').value;
            params.rsi_long_threshold = +document.getElementById('r2_rsi_long').value;
            params.rsi_short_threshold = +document.getElementById('r2_rsi_short').value;
            params.trend_sma_period = +document.getElementById('r2_trend_sma').value;
            params.exit_sma_period = +document.getElementById('r2_exit_sma').value;
            params.use_atr_stop = document.getElementById('r2_use_atr').checked;
            params.atr_period = +document.getElementById('r2_atr_period').value;
            params.atr_stop_mult = +document.getElementById('r2_atr_mult').value;
        } else if (strat === 'ultimate') {
            params.source_type = document.getElementById('source_type').value;
            params.poles = +document.getElementById('poles').value;
            params.sampling_period = +document.getElementById('sampling_period').value;
            params.tr_multiplier = +document.getElementById('tr_multiplier').value;
            params.reduced_lag = document.getElementById('reduced_lag').checked;
            params.fast_response = document.getElementById('fast_response').checked;
            params.use_trend_filter = document.getElementById('use_trend_filter').checked;
            params.use_rsi_filter = document.getElementById('use_rsi_filter').checked;
            params.rsi_period = +document.getElementById('rsi_period').value;
            params.rsi_long_threshold = +document.getElementById('rsi_long_threshold').value;
            params.rsi_short_threshold = +document.getElementById('rsi_short_threshold').value;
            params.use_channel_width_filter = document.getElementById('use_channel_width_filter').checked;
            params.min_channel_width_pct = +document.getElementById('min_channel_width_pct').value;
            params.use_atr_stops = document.getElementById('use_atr_stops').checked;
            params.atr_period = +document.getElementById('atr_period').value;
            params.atr_stop_multiplier = +document.getElementById('atr_stop_multiplier').value;
            params.exit_target = document.getElementById('exit_target').value;
        } else {
            params.source_type = document.getElementById('source_type').value;
            params.poles = +document.getElementById('poles').value;
            params.sampling_period = +document.getElementById('sampling_period').value;
            params.tr_multiplier = +document.getElementById('tr_multiplier').value;
            params.reduced_lag = document.getElementById('reduced_lag').checked;
            params.fast_response = document.getElementById('fast_response').checked;
            params.max_pyramiding = +document.getElementById('max_pyramiding').value;
        }

        try {
            const resp = await fetch('/api/backtest', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(params)
            });
            const data = await resp.json();
            if (data.error) { alert('Error: ' + data.error); return; }
            renderResults(data);
        } catch(e) { alert('Error: ' + e.message); }
        finally {
            btn.disabled = false;
            btn.innerHTML = 'Run Backtest';
        }
    }

    function renderResults(d) {
        const c = (v, th, rev) => rev ? (v < th ? 'green' : 'red') : (v > th ? 'green' : v > 0 ? 'yellow' : 'red');

        document.getElementById('metricsGrid').innerHTML = `
            <div class="metric-card" style="grid-column: span 2;"><div class="label">Data Period</div><div class="value white" style="font-size:14px;">${d.data_start} &rarr; ${d.data_end}</div></div>
            <div class="metric-card" style="grid-column: span 2;"><div class="label">First / Last Trade</div><div class="value yellow" style="font-size:14px;">${d.first_trade} &rarr; ${d.last_trade}</div></div>
            <div class="metric-card"><div class="label">Total Return</div><div class="value ${c(d.total_return,0)}">${d.total_return>0?'+':''}${d.total_return}%</div></div>
            <div class="metric-card"><div class="label">Final Equity</div><div class="value white">$${d.final_equity}</div></div>
            <div class="metric-card"><div class="label">Max Drawdown</div><div class="value red">${d.max_drawdown}%</div></div>
            <div class="metric-card"><div class="label">Sharpe Ratio</div><div class="value ${c(d.sharpe,1)}">${d.sharpe}</div></div>
            <div class="metric-card"><div class="label">Total Trades</div><div class="value white">${d.total_trades}</div></div>
            <div class="metric-card"><div class="label">Win Rate</div><div class="value ${c(d.win_rate,50)}">${d.win_rate}%</div></div>
            <div class="metric-card"><div class="label">Profit Factor</div><div class="value ${c(d.profit_factor,1.5)}">${d.profit_factor}</div></div>
            <div class="metric-card"><div class="label">Long / Short</div><div class="value white">${d.long_trades}L / ${d.short_trades}S</div></div>
            <div class="metric-card"><div class="label">Avg Winner</div><div class="value green">$${d.avg_winner}</div></div>
            <div class="metric-card"><div class="label">Avg Loser</div><div class="value red">$${d.avg_loser}</div></div>
            <div class="metric-card"><div class="label">Best Trade</div><div class="value green">${d.best_trade}%</div></div>
            <div class="metric-card"><div class="label">Worst Trade</div><div class="value red">${d.worst_trade}%</div></div>
        `;

        Plotly.newPlot('equityChart', [{
            x: d.equity_dates, y: d.equity_values, type: 'scatter', mode: 'lines',
            fill: 'tozeroy', fillcolor: 'rgba(10,255,104,0.08)',
            line: { color: '#0aff68', width: 2 }, name: 'Equity'
        }], {...darkLayout, height: 250, yaxis: {...darkLayout.yaxis, title: '$'}}, {responsive: true});

        Plotly.newPlot('ddChart', [{
            x: d.equity_dates, y: d.drawdown_values, type: 'scatter', mode: 'lines',
            fill: 'tozeroy', fillcolor: 'rgba(255,10,90,0.15)',
            line: { color: '#ff0a5a', width: 1.5 }, name: 'DD%'
        }], {...darkLayout, height: 200}, {responsive: true});

        const pnls = d.trades.map(t => t.pnl_pct);
        Plotly.newPlot('pnlHist', [{
            x: pnls, type: 'histogram',
            marker: { color: 'rgba(10,255,104,0.5)', line: { color: '#0aff68', width: 1 } },
            nbinsx: 25
        }], {...darkLayout, height: 220, xaxis: {...darkLayout.xaxis, title: 'P&L %', type: 'linear'}}, {responsive: true});

        Plotly.newPlot('cumChart', [{
            x: d.cum_pnl.map((_, i) => i + 1),
            y: d.cum_pnl, type: 'scatter', mode: 'lines',
            fill: 'tozeroy', fillcolor: 'rgba(255,215,0,0.08)',
            line: { color: '#ffd700', width: 2 }, name: 'Cum P&L'
        }], {...darkLayout, height: 220, xaxis: {...darkLayout.xaxis, title: 'Trade #', type: 'linear'}}, {responsive: true});
    }

    // ========== OPTIMIZER ==========
    let optInterval = null;

    async function stopOptimizer() {
        await fetch('/api/optimize/stop', {method: 'POST'});
        document.getElementById('btnStopOpt').disabled = true;
        document.getElementById('btnStopOpt').innerText = 'Stopping...';
    }

    // ========== CUSTOM OPTIMIZER ==========
    function toggleCustomParams() {
        const strat = document.getElementById('cust_strategy').value;
        document.getElementById('cust-tanker-params').style.display = strat === 'tanker' ? 'block' : 'none';
        document.getElementById('cust-ichimoku-params').style.display = strat === 'ichimoku' ? 'block' : 'none';
        updateComboCount();
    }

    function updateComboCount() {
        const strat = document.getElementById('cust_strategy').value;
        let count = 0;
        if (strat === 'tanker') {
            const donCount = Math.max(1, Math.floor((+document.getElementById('cust_don_max').value - +document.getElementById('cust_don_min').value) / +document.getElementById('cust_don_step').value) + 1);
            const emaCount = Math.max(1, Math.floor((+document.getElementById('cust_ema_max').value - +document.getElementById('cust_ema_min').value) / +document.getElementById('cust_ema_step').value) + 1);
            const atrMCount = Math.max(1, Math.floor((+document.getElementById('cust_atr_mult_max').value - +document.getElementById('cust_atr_mult_min').value) / +document.getElementById('cust_atr_mult_step').value) + 1);
            const atrLCount = Math.max(1, Math.floor((+document.getElementById('cust_atr_len_max').value - +document.getElementById('cust_atr_len_min').value) / Math.max(1, +document.getElementById('cust_atr_len_step').value)) + 1);
            let stopCount = 0;
            if (document.getElementById('cust_atr_on').checked) stopCount++;
            if (document.getElementById('cust_atr_off').checked) stopCount++;
            if (stopCount === 0) stopCount = 1;
            let dirCount = 0;
            if (document.getElementById('cust_long_only').checked) dirCount++;
            if (document.getElementById('cust_short_only').checked) dirCount++;
            if (document.getElementById('cust_both').checked) dirCount++;
            if (dirCount === 0) dirCount = 1;
            count = donCount * emaCount * atrMCount * atrLCount * stopCount * dirCount;
        } else if (strat === 'ichimoku') {
            const tkCount = Math.max(1, Math.floor((+document.getElementById('cust_tk_max').value - +document.getElementById('cust_tk_min').value) / +document.getElementById('cust_tk_step').value) + 1);
            const kjCount = Math.max(1, Math.floor((+document.getElementById('cust_kj_max').value - +document.getElementById('cust_kj_min').value) / +document.getElementById('cust_kj_step').value) + 1);
            const sbCount = Math.max(1, Math.floor((+document.getElementById('cust_sb_max').value - +document.getElementById('cust_sb_min').value) / +document.getElementById('cust_sb_step').value) + 1);
            const dispCount = Math.max(1, Math.floor((+document.getElementById('cust_disp_max').value - +document.getElementById('cust_disp_min').value) / +document.getElementById('cust_disp_step').value) + 1);
            const atrCount = Math.max(1, Math.floor((+document.getElementById('cust_ik_atr_max').value - +document.getElementById('cust_ik_atr_min').value) / +document.getElementById('cust_ik_atr_step').value) + 1);
            const confirms = document.getElementById('cust_confirms').value.trim().split('\n').filter(l => l.trim()).length || 1;
            let dirCount = 0;
            if (document.getElementById('cust_long_only').checked) dirCount++;
            if (document.getElementById('cust_short_only').checked) dirCount++;
            if (document.getElementById('cust_both').checked) dirCount++;
            if (dirCount === 0) dirCount = 1;
            count = tkCount * kjCount * sbCount * dispCount * atrCount * confirms * dirCount;
            // Approximate — actual will be lower due to tk<kj<sb filtering
            document.getElementById('custComboCount').innerHTML = `Combinations: ~<b>${count.toLocaleString()}</b> (max, filtered by TK&lt;KJ&lt;SB)`;
            return;
        }
        document.getElementById('custComboCount').innerHTML = `Combinations: <b>${count.toLocaleString()}</b>`;
    }

    // Attach live combo counter to all custom inputs
    document.addEventListener('DOMContentLoaded', function() {
        document.querySelectorAll('#tab-custom input, #tab-custom select, #tab-custom textarea').forEach(el => {
            el.addEventListener('input', updateComboCount);
            el.addEventListener('change', updateComboCount);
        });
        updateComboCount();
    });

    async function startCustomOptimizer() {
        const btn = document.getElementById('btnCustomOpt');
        btn.disabled = true;
        btn.innerHTML = '<span class="spinner"></span> Optimizing...';
        document.getElementById('btnStopCustom').style.display = 'block';
        document.getElementById('btnStopCustom').disabled = false;
        document.getElementById('btnStopCustom').innerText = 'Stop';

        const strat = document.getElementById('cust_strategy').value;
        let ranges = {};

        if (strat === 'tanker') {
            ranges = {
                don_len_min: +document.getElementById('cust_don_min').value,
                don_len_max: +document.getElementById('cust_don_max').value,
                don_len_step: +document.getElementById('cust_don_step').value,
                ema_len_min: +document.getElementById('cust_ema_min').value,
                ema_len_max: +document.getElementById('cust_ema_max').value,
                ema_len_step: +document.getElementById('cust_ema_step').value,
                atr_mult_min: +document.getElementById('cust_atr_mult_min').value,
                atr_mult_max: +document.getElementById('cust_atr_mult_max').value,
                atr_mult_step: +document.getElementById('cust_atr_mult_step').value,
                atr_len_min: +document.getElementById('cust_atr_len_min').value,
                atr_len_max: +document.getElementById('cust_atr_len_max').value,
                atr_len_step: +document.getElementById('cust_atr_len_step').value,
                test_atr_on: document.getElementById('cust_atr_on').checked,
                test_atr_off: document.getElementById('cust_atr_off').checked,
                test_long_only: document.getElementById('cust_long_only').checked,
                test_short_only: document.getElementById('cust_short_only').checked,
                test_both: document.getElementById('cust_both').checked,
            };
            document.getElementById('custTableHead').innerHTML = '<tr><th>#</th><th>Don</th><th>EMA</th><th>ATR Stop</th><th>ATR Mult</th><th>Dir</th><th>Return%</th><th>MaxDD%</th><th>Trades</th><th>WinR%</th><th>PF</th><th>Score</th></tr>';
        } else if (strat === 'ichimoku') {
            const confirmLines = document.getElementById('cust_confirms').value.trim().split('\n').filter(l => l.trim());
            ranges = {
                tenkan_min: +document.getElementById('cust_tk_min').value,
                tenkan_max: +document.getElementById('cust_tk_max').value,
                tenkan_step: +document.getElementById('cust_tk_step').value,
                kijun_min: +document.getElementById('cust_kj_min').value,
                kijun_max: +document.getElementById('cust_kj_max').value,
                kijun_step: +document.getElementById('cust_kj_step').value,
                senkou_min: +document.getElementById('cust_sb_min').value,
                senkou_max: +document.getElementById('cust_sb_max').value,
                senkou_step: +document.getElementById('cust_sb_step').value,
                disp_min: +document.getElementById('cust_disp_min').value,
                disp_max: +document.getElementById('cust_disp_max').value,
                disp_step: +document.getElementById('cust_disp_step').value,
                atr_mult_min: +document.getElementById('cust_ik_atr_min').value,
                atr_mult_max: +document.getElementById('cust_ik_atr_max').value,
                atr_mult_step: +document.getElementById('cust_ik_atr_step').value,
                confirms: confirmLines,
                test_long_only: document.getElementById('cust_long_only').checked,
                test_short_only: document.getElementById('cust_short_only').checked,
                test_both: document.getElementById('cust_both').checked,
            };
            document.getElementById('custTableHead').innerHTML = '<tr><th>#</th><th>Tenkan</th><th>Kijun</th><th>SenB</th><th>Disp</th><th>ATR</th><th>Confirms</th><th>Return%</th><th>MaxDD%</th><th>Trades</th><th>WinR%</th><th>PF</th><th>Score</th></tr>';
        }

        document.getElementById('custTableBody').innerHTML = '';
        document.getElementById('custBest').innerHTML = '';

        await fetch('/api/optimize/custom', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({strategy: strat, ranges: ranges})
        });

        // Poll using same status endpoint
        custInterval = setInterval(pollCustomOptimizer, 1500);
    }

    let custInterval = null;

    async function pollCustomOptimizer() {
        const resp = await fetch('/api/optimize/status');
        const d = await resp.json();

        const pct = d.total > 0 ? (d.progress / d.total * 100) : 0;
        document.getElementById('custProgress').style.width = pct + '%';
        document.getElementById('custPhase').innerText = d.phase + (d.total > 0 ? ` (${d.progress}/${d.total})` : '');

        const logEl = document.getElementById('custLog');
        logEl.innerHTML = d.log.map(l => `<div class="log-line ${l.includes('done')||l.includes('COMPLETE')?'highlight':''}">${l}</div>`).join('');
        logEl.scrollTop = logEl.scrollHeight;

        if (d.results && d.results.length > 0) {
            const tbody = document.getElementById('custTableBody');
            const strat = d.results[0]?.params?.strategy || 'tanker';

            tbody.innerHTML = d.results.map((r, i) => {
                const p = r.params, m = r.metrics;
                if (strat === 'tanker') {
                    return `<tr>
                        <td>${i+1}</td>
                        <td>${p.don_len}</td><td>${p.exit_ema_len}</td>
                        <td>${p.use_atr_stop?'ON':'OFF'}</td><td>${p.atr_mult}</td>
                        <td>${p.direction||'L'}</td>
                        <td class="${m.total_return>0?'green':'red'}">${m.total_return>0?'+':''}${m.total_return}%</td>
                        <td class="red">${m.max_drawdown}%</td>
                        <td>${m.total_trades}</td><td>${m.win_rate}%</td><td>${m.profit_factor}</td>
                        <td class="yellow">${r.score}</td>
                    </tr>`;
                } else {
                    return `<tr>
                        <td>${i+1}</td>
                        <td>${p.tenkan_period}</td><td>${p.kijun_period}</td>
                        <td>${p.senkou_b_period}</td><td>${p.displacement}</td>
                        <td>${p.atr_stop_mult}</td><td>${p.confirms||'—'}</td>
                        <td class="${m.total_return>0?'green':'red'}">${m.total_return>0?'+':''}${m.total_return}%</td>
                        <td class="red">${m.max_drawdown}%</td>
                        <td>${m.total_trades}</td><td>${m.win_rate}%</td><td>${m.profit_factor}</td>
                        <td class="yellow">${r.score}</td>
                    </tr>`;
                }
            }).join('');
        }

        // Best params display
        if (d.best) {
            const b = d.best;
            const p = b.params;
            const onOff = (v) => v ? '<span style="color:#0aff68">ON</span>' : '<span style="color:#ff0a5a">OFF</span>';
            let paramsHtml = '';
            if (p.strategy === 'tanker') {
                paramsHtml = `
                    <div style="color:#aaa;">Donchian: <b style="color:#fff">${p.don_len}</b></div>
                    <div style="color:#aaa;">Exit EMA: <b style="color:#fff">${p.exit_ema_len}</b></div>
                    <div style="color:#aaa;">ATR Stop: ${onOff(p.use_atr_stop)} (${p.atr_mult}x)</div>
                    <div style="color:#aaa;">Longs: ${onOff(p.enable_longs)} | Shorts: ${onOff(p.enable_shorts)}</div>
                `;
            } else {
                paramsHtml = `
                    <div style="color:#aaa;">TK: <b style="color:#fff">${p.tenkan_period}</b> KJ: <b style="color:#fff">${p.kijun_period}</b> SB: <b style="color:#fff">${p.senkou_b_period}</b></div>
                    <div style="color:#aaa;">Disp: <b style="color:#fff">${p.displacement}</b> ATR: <b style="color:#fff">${p.atr_stop_mult}</b></div>
                    <div style="color:#aaa;">Confirms: <b style="color:#fff">${p.confirms}</b></div>
                `;
            }
            document.getElementById('custBest').innerHTML = `
                <div style="background:#111827;border:2px solid #0aff68;border-radius:8px;padding:15px;">
                    <div style="color:#0aff68;font-size:16px;font-weight:700;margin-bottom:10px;">Best Parameters Found</div>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 20px;font-size:12px;">${paramsHtml}</div>
                    <div style="margin-top:12px;padding-top:10px;border-top:1px solid #333;color:#0aff68;font-size:18px;font-weight:700;">
                        Return: ${b.metrics.total_return>0?'+':''}${b.metrics.total_return}% |
                        DD: ${b.metrics.max_drawdown}% | PF: ${b.metrics.profit_factor} |
                        WR: ${b.metrics.win_rate}% | Score: ${b.score}
                    </div>
                </div>
            `;
        }

        if (!d.running) {
            clearInterval(custInterval);
            document.getElementById('btnCustomOpt').disabled = false;
            document.getElementById('btnCustomOpt').innerHTML = 'Start Custom Optimization';
            document.getElementById('btnStopCustom').style.display = 'none';

            if (d.best) {
                const resp2 = await fetch('/api/backtest', {
                    method: 'POST', headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(d.best.params)
                });
                const bestData = await resp2.json();
                if (!bestData.error) {
                    Plotly.newPlot('custEquityChart', [{
                        x: bestData.equity_dates, y: bestData.equity_values, type: 'scatter', mode: 'lines',
                        fill: 'tozeroy', fillcolor: 'rgba(10,255,104,0.08)',
                        line: { color: '#0aff68', width: 2 }, name: 'Best Equity'
                    }], {...darkLayout, height: 300}, {responsive: true});
                }
            }
        }
    }

    // ========== GRID OPTIMIZER ==========
    async function startOptimizer() {
        const btn = document.getElementById('btnOptimize');
        btn.disabled = true;
        btn.innerHTML = '<span class="spinner"></span> Optimizing...';
        document.getElementById('btnStopOpt').style.display = 'block';
        document.getElementById('btnStopOpt').disabled = false;
        document.getElementById('btnStopOpt').innerText = 'Stop';

        const strat = document.getElementById('opt_strategy').value;

        // Update table headers based on strategy
        const head = document.getElementById('optTableHead');
        if (strat === 'tanker') {
            head.innerHTML = '<tr><th>#</th><th>Don</th><th>EMA</th><th>ATR Stop</th><th>ATR Mult</th><th>Dir</th><th>Return%</th><th>MaxDD%</th><th>Trades</th><th>WinR%</th><th>PF</th><th>Score</th></tr>';
        } else if (strat === 'ichimoku') {
            head.innerHTML = '<tr><th>#</th><th>Tenkan</th><th>Kijun</th><th>SenB</th><th>Disp</th><th>ATR</th><th>Confirms</th><th>Return%</th><th>MaxDD%</th><th>Trades</th><th>WinR%</th><th>PF</th><th>Score</th></tr>';
        } else if (strat === 'sweet') {
            head.innerHTML = '<tr><th>#</th><th>ST Len</th><th>ST Mult</th><th>Gauss P</th><th>Gauss TR</th><th>Ch Mult</th><th>Filters</th><th>Return%</th><th>MaxDD%</th><th>Trades</th><th>WinR%</th><th>PF</th><th>Score</th></tr>';
        } else if (strat === 'rsi2') {
            head.innerHTML = '<tr><th>#</th><th>RSI</th><th>Long&lt;</th><th>Short&gt;</th><th>TrendSMA</th><th>ExitSMA</th><th>ATR</th><th>Return%</th><th>MaxDD%</th><th>Trades</th><th>WinR%</th><th>PF</th><th>Score</th></tr>';
        } else if (strat === 'ultimate') {
            head.innerHTML = '<tr><th>#</th><th>Source</th><th>Period</th><th>Poles</th><th>TR</th><th>ATR</th><th>Exit</th><th>Filters</th><th>Return%</th><th>MaxDD%</th><th>Trades</th><th>WinR%</th><th>PF</th><th>Score</th></tr>';
        } else {
            head.innerHTML = '<tr><th>#</th><th>Source</th><th>Period</th><th>Poles</th><th>TR</th><th>RL</th><th>FR</th><th>Return%</th><th>MaxDD%</th><th>Trades</th><th>WinR%</th><th>PF</th><th>Score</th></tr>';
        }

        document.getElementById('optTableBody').innerHTML = '';
        document.getElementById('optBest').innerHTML = '';

        await fetch('/api/optimize', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({strategy: strat})
        });

        optInterval = setInterval(pollOptimizer, 2000);
    }

    async function pollOptimizer() {
        const resp = await fetch('/api/optimize/status');
        const d = await resp.json();

        const pct = d.total > 0 ? (d.progress / d.total * 100) : 0;
        document.getElementById('optProgress').style.width = pct + '%';
        document.getElementById('optPhase').innerText = d.phase + (d.total > 0 ? ` (${d.progress}/${d.total})` : '');

        const logEl = document.getElementById('optLog');
        logEl.innerHTML = d.log.map(l => `<div class="log-line ${l.includes('done')||l.includes('COMPLETE')?'highlight':''}">${l}</div>`).join('');
        logEl.scrollTop = logEl.scrollHeight;

        if (d.results && d.results.length > 0) {
            const tbody = document.getElementById('optTableBody');
            const strat = d.results[0]?.params?.strategy || 'rsi2';

            tbody.innerHTML = d.results.map((r, i) => {
                const p = r.params, m = r.metrics;
                if (strat === 'tanker') {
                    return `<tr>
                        <td>${i+1}</td>
                        <td>${p.don_len}</td><td>${p.exit_ema_len}</td>
                        <td>${p.use_atr_stop?'ON':'OFF'}</td><td>${p.atr_mult}</td>
                        <td>${p.direction||'L'}</td>
                        <td class="${m.total_return>0?'green':'red'}">${m.total_return>0?'+':''}${m.total_return}%</td>
                        <td class="red">${m.max_drawdown}%</td>
                        <td>${m.total_trades}</td><td>${m.win_rate}%</td><td>${m.profit_factor}</td>
                        <td class="yellow">${r.score}</td>
                    </tr>`;
                } else if (strat === 'ichimoku') {
                    return `<tr>
                        <td>${i+1}</td>
                        <td>${p.tenkan_period}</td><td>${p.kijun_period}</td>
                        <td>${p.senkou_b_period}</td><td>${p.displacement}</td>
                        <td>${p.atr_stop_mult}</td><td>${p.confirms||'—'}</td>
                        <td class="${m.total_return>0?'green':'red'}">${m.total_return>0?'+':''}${m.total_return}%</td>
                        <td class="red">${m.max_drawdown}%</td>
                        <td>${m.total_trades}</td><td>${m.win_rate}%</td><td>${m.profit_factor}</td>
                        <td class="yellow">${r.score}</td>
                    </tr>`;
                } else if (strat === 'sweet') {
                    return `<tr>
                        <td>${i+1}</td>
                        <td>${p.st_length}</td><td>${p.st_multiplier}</td>
                        <td>${p.gauss_period||144}</td><td>${p.gauss_tr_mult||0.655}</td>
                        <td>${p.ch_multiplier||'—'}</td><td>${p.filters||'—'}</td>
                        <td class="${m.total_return>0?'green':'red'}">${m.total_return>0?'+':''}${m.total_return}%</td>
                        <td class="red">${m.max_drawdown}%</td>
                        <td>${m.total_trades}</td><td>${m.win_rate}%</td><td>${m.profit_factor}</td>
                        <td class="yellow">${r.score}</td>
                    </tr>`;
                } else if (strat === 'rsi2') {
                    return `<tr>
                        <td>${i+1}</td>
                        <td>${p.rsi_period}</td><td>${p.rsi_long_threshold}</td><td>${p.rsi_short_threshold}</td>
                        <td>${p.trend_sma_period}</td><td>${p.exit_sma_period}</td><td>${p.atr_stop_mult}</td>
                        <td class="${m.total_return>0?'green':'red'}">${m.total_return>0?'+':''}${m.total_return}%</td>
                        <td class="red">${m.max_drawdown}%</td>
                        <td>${m.total_trades}</td><td>${m.win_rate}%</td><td>${m.profit_factor}</td>
                        <td class="yellow">${r.score}</td>
                    </tr>`;
                } else if (strat === 'ultimate') {
                    return `<tr>
                        <td>${i+1}</td>
                        <td>${p.source_type||'hlc3'}</td><td>${p.sampling_period||''}</td><td>${p.poles||''}</td>
                        <td>${p.tr_multiplier||''}</td><td>${p.atr_stop_multiplier||'—'}</td>
                        <td>${p.exit_target||'—'}</td><td>${p.filters||'—'}</td>
                        <td class="${m.total_return>0?'green':'red'}">${m.total_return>0?'+':''}${m.total_return}%</td>
                        <td class="red">${m.max_drawdown}%</td>
                        <td>${m.total_trades}</td><td>${m.win_rate}%</td><td>${m.profit_factor}</td>
                        <td class="yellow">${r.score}</td>
                    </tr>`;
                } else {
                    return `<tr>
                        <td>${i+1}</td>
                        <td>${p.source_type||'hlc3'}</td><td>${p.sampling_period||''}</td><td>${p.poles||''}</td>
                        <td>${p.tr_multiplier||''}</td><td>${p.reduced_lag?'Y':'N'}</td><td>${p.fast_response?'Y':'N'}</td>
                        <td class="${m.total_return>0?'green':'red'}">${m.total_return>0?'+':''}${m.total_return}%</td>
                        <td class="red">${m.max_drawdown}%</td>
                        <td>${m.total_trades}</td><td>${m.win_rate}%</td><td>${m.profit_factor}</td>
                        <td class="yellow">${r.score}</td>
                    </tr>`;
                }
            }).join('');
        }

        if (d.best) {
            const b = d.best;
            const p = b.params;
            const onOff = (v) => v ? '<span style="color:#0aff68">ON</span>' : '<span style="color:#ff0a5a">OFF</span>';

            let paramsHtml = '';
            if (p.strategy === 'tanker') {
                paramsHtml = `
                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-bottom:2px;">Donchian Breakout</div>
                    <div style="color:#aaa;">Donchian Length: <b style="color:#fff">${p.don_len}</b></div>
                    <div style="color:#aaa;">Exit EMA Length: <b style="color:#fff">${p.exit_ema_len}</b></div>

                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-top:6px;margin-bottom:2px;">ATR Disaster Stop</div>
                    <div style="color:#aaa;">ATR Stop: ${onOff(p.use_atr_stop)}</div>
                    <div style="color:#aaa;">ATR Length: <b style="color:#fff">${p.atr_len||14}</b></div>
                    <div style="color:#aaa;">ATR Multiplier: <b style="color:#fff">${p.atr_mult}</b></div>

                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-top:6px;margin-bottom:2px;">Direction</div>
                    <div style="color:#aaa;">Enable Longs: ${onOff(p.enable_longs)}</div>
                    <div style="color:#aaa;">Enable Shorts: ${onOff(p.enable_shorts)}</div>
                `;
            } else if (p.strategy === 'ichimoku') {
                paramsHtml = `
                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-bottom:2px;">Ichimoku Periods</div>
                    <div style="color:#aaa;">Tenkan: <b style="color:#fff">${p.tenkan_period}</b></div>
                    <div style="color:#aaa;">Kijun: <b style="color:#fff">${p.kijun_period}</b></div>
                    <div style="color:#aaa;">Senkou B: <b style="color:#fff">${p.senkou_b_period}</b></div>
                    <div style="color:#aaa;">Displacement: <b style="color:#fff">${p.displacement}</b></div>

                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-top:6px;margin-bottom:2px;">Entry Confirmations</div>
                    <div style="color:#aaa;">TK Cross: ${onOff(p.require_tk_cross)}</div>
                    <div style="color:#aaa;">Price vs Cloud: ${onOff(p.require_price_vs_cloud)}</div>
                    <div style="color:#aaa;">Cloud Color: ${onOff(p.require_cloud_color)}</div>
                    <div style="color:#aaa;">Chikou: ${onOff(p.require_chikou_confirm)}</div>
                    <div style="color:#aaa;">Kijun Slope: ${onOff(p.require_kijun_slope)}</div>

                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-top:6px;margin-bottom:2px;">Exits & Risk</div>
                    <div style="color:#aaa;">Exit TK Cross: ${onOff(p.exit_on_tk_cross)}</div>
                    <div style="color:#aaa;">Exit Cloud Break: ${onOff(p.exit_on_cloud_break)}</div>
                    <div style="color:#aaa;">Kijun Stop: ${onOff(p.use_kijun_stop)}</div>
                    <div style="color:#aaa;">ATR Stop: ${onOff(p.use_atr_stop)} (${p.atr_stop_mult}x)</div>
                    <div style="color:#aaa;">ATR TP: ${onOff(p.use_atr_tp)} (${p.atr_tp_mult||3}x)</div>
                `;
            } else if (p.strategy === 'sweet') {
                paramsHtml = `
                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-bottom:2px;">Entry: Supertrend</div>
                    <div style="color:#aaa;">ATR Length: <b style="color:#fff">${p.st_length}</b></div>
                    <div style="color:#aaa;">Multiplier: <b style="color:#fff">${p.st_multiplier}</b></div>

                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-top:6px;margin-bottom:2px;">Exit: Gaussian Channel</div>
                    <div style="color:#aaa;">Gaussian Exit: ${onOff(p.enable_gaussian_exit!==false)}</div>
                    <div style="color:#aaa;">Sampling Period: <b style="color:#fff">${p.gauss_period||144}</b></div>
                    <div style="color:#aaa;">TR Multiplier: <b style="color:#fff">${p.gauss_tr_mult||0.655}</b></div>

                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-top:6px;margin-bottom:2px;">Filters</div>
                    <div style="color:#aaa;">HMA: ${onOff(p.use_hma_filter!==false)} (${p.hma_length||68})</div>
                    <div style="color:#aaa;">CHOP: ${onOff(p.use_chop_filter!==false)} (${p.chop_length||7})</div>
                    <div style="color:#aaa;">TEMA: ${onOff(p.use_tema_filter!==false)} (${p.tema_length||95})</div>
                    <div style="color:#aaa;">DMI: ${onOff(p.use_dmi_filter!==false)} (${p.dmi_length||56})</div>

                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-top:6px;margin-bottom:2px;">Chandelier Exit</div>
                    <div style="color:#aaa;">Chandelier: ${onOff(p.use_chandelier!==false)}</div>
                    <div style="color:#aaa;">Lookback: <b style="color:#fff">${p.ch_lookback||4}</b></div>
                    <div style="color:#aaa;">Multiplier: <b style="color:#fff">${p.ch_multiplier}</b></div>
                `;
            } else if (p.strategy === 'rsi2') {
                paramsHtml = `
                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-bottom:2px;">RSI Signal</div>
                    <div style="color:#aaa;">RSI Period: <b style="color:#fff">${p.rsi_period}</b></div>
                    <div style="color:#aaa;">Long Entry (RSI &lt;): <b style="color:#fff">${p.rsi_long_threshold}</b></div>
                    <div style="color:#aaa;">Short Entry (RSI &gt;): <b style="color:#fff">${p.rsi_short_threshold}</b></div>
                    <div></div>

                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-top:6px;margin-bottom:2px;">Trend & Exit</div>
                    <div style="color:#aaa;">Trend SMA Period: <b style="color:#fff">${p.trend_sma_period}</b></div>
                    <div style="color:#aaa;">Exit SMA Period: <b style="color:#fff">${p.exit_sma_period}</b></div>

                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-top:6px;margin-bottom:2px;">Risk Management</div>
                    <div style="color:#aaa;">ATR Stop Loss: ${onOff(p.use_atr_stop!==false)}</div>
                    <div style="color:#aaa;">ATR Period: <b style="color:#fff">${p.atr_period||14}</b></div>
                    <div style="color:#aaa;">ATR Stop Multiplier: <b style="color:#fff">${p.atr_stop_mult}</b></div>

                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-top:6px;margin-bottom:2px;">Direction</div>
                    <div style="color:#aaa;">Enable Longs: ${onOff(p.enable_longs!==false)}</div>
                    <div style="color:#aaa;">Enable Shorts: ${onOff(p.enable_shorts!==false)}</div>
                `;
            } else if (p.strategy === 'ultimate') {
                paramsHtml = `
                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-bottom:2px;">Gaussian Channel</div>
                    <div style="color:#aaa;">Source: <b style="color:#fff">${p.source_type}</b></div>
                    <div style="color:#aaa;">Poles: <b style="color:#fff">${p.poles}</b></div>
                    <div style="color:#aaa;">Sampling Period: <b style="color:#fff">${p.sampling_period}</b></div>
                    <div style="color:#aaa;">TR Multiplier: <b style="color:#fff">${p.tr_multiplier}</b></div>
                    <div style="color:#aaa;">Reduced Lag: ${onOff(p.reduced_lag)}</div>
                    <div style="color:#aaa;">Fast Response: ${onOff(p.fast_response)}</div>

                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-top:6px;margin-bottom:2px;">Filters</div>
                    <div style="color:#aaa;">Trend Filter: ${onOff(p.use_trend_filter)}</div>
                    <div style="color:#aaa;">RSI Filter: ${onOff(p.use_rsi_filter)}</div>
                    <div style="color:#aaa;">Channel Width: ${onOff(p.use_channel_width_filter)}</div>
                    <div style="color:#aaa;">ATR Stop: <b style="color:#fff">${p.atr_stop_multiplier}</b></div>
                    <div style="color:#aaa;">Exit: <b style="color:#fff">${p.exit_target}</b></div>
                `;
            } else {
                paramsHtml = `
                    <div style="color:#ffd700;font-weight:700;grid-column:span 2;margin-bottom:2px;">Gaussian Channel</div>
                    <div style="color:#aaa;">Source: <b style="color:#fff">${p.source_type}</b></div>
                    <div style="color:#aaa;">Poles: <b style="color:#fff">${p.poles}</b></div>
                    <div style="color:#aaa;">Period: <b style="color:#fff">${p.sampling_period}</b></div>
                    <div style="color:#aaa;">TR: <b style="color:#fff">${p.tr_multiplier}</b></div>
                    <div style="color:#aaa;">Reduced Lag: ${onOff(p.reduced_lag)}</div>
                    <div style="color:#aaa;">Fast Response: ${onOff(p.fast_response)}</div>
                `;
            }

            document.getElementById('optBest').innerHTML = `
                <div style="background:#111827;border:2px solid #0aff68;border-radius:8px;padding:15px;">
                    <div style="color:#0aff68;font-size:16px;font-weight:700;margin-bottom:10px;">Best Parameters Found — All Inputs</div>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 20px;font-size:12px;">
                        ${paramsHtml}
                    </div>
                    <div style="margin-top:12px;padding-top:10px;border-top:1px solid #333;color:#0aff68;font-size:18px;font-weight:700;">
                        Return: ${b.metrics.total_return>0?'+':''}${b.metrics.total_return}% |
                        DD: ${b.metrics.max_drawdown}% | PF: ${b.metrics.profit_factor} |
                        WR: ${b.metrics.win_rate}% | Score: ${b.score}
                    </div>
                </div>
            `;
        }

        if (!d.running) {
            clearInterval(optInterval);
            document.getElementById('btnOptimize').disabled = false;
            document.getElementById('btnOptimize').innerHTML = 'Start Optimization';
            document.getElementById('btnStopOpt').style.display = 'none';

            if (d.best) {
                const resp2 = await fetch('/api/backtest', {
                    method: 'POST', headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(d.best.params)
                });
                const bestData = await resp2.json();
                if (!bestData.error) {
                    Plotly.newPlot('optEquityChart', [{
                        x: bestData.equity_dates, y: bestData.equity_values, type: 'scatter', mode: 'lines',
                        fill: 'tozeroy', fillcolor: 'rgba(10,255,104,0.08)',
                        line: { color: '#0aff68', width: 2 }, name: 'Best Equity'
                    }], {...darkLayout, height: 300}, {responsive: true});
                }
            }
        }
    }

    // Init
    document.getElementById('dataInfo').innerText = 'ETHUSD 4H | 2018-01-01 to present';
    </script>
</body>
</html>"""

# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  Strategy Backtester")
    print("  Open: http://localhost:5050")
    print("=" * 50 + "\n")
    app.run(host="0.0.0.0", port=5050, debug=False)
