"""
Optuna-based Bayesian optimizer for Gaussian Channel strategy.

Usage:
  python run_optuna_gaussian.py --trials 200

Requires optional dependency:
  pip install optuna
"""

import argparse
import sys

sys.path.insert(0, ".")

from engine.backtester_v2 import BacktesterV2
from engine.data_loader import load_csv
from engine.metrics import compute_metrics
from engine.walkforward import default_score
from strategies.gaussian_channel import make_strategy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import optuna
    except Exception as exc:
        raise RuntimeError("optuna is not installed. Install with `pip install optuna`.") from exc

    df = load_csv("data/INDEX_ETHUSD, 240.csv", start="2018-01-01")

    def objective(trial):
        params = {
            "source_type": trial.suggest_categorical("source_type", ["close", "hlc3", "ohlc4"]),
            "sampling_period": trial.suggest_int("sampling_period", 72, 350),
            "poles": trial.suggest_int("poles", 2, 5),
            "tr_multiplier": trial.suggest_float("tr_multiplier", 0.8, 3.0),
            "reduced_lag": trial.suggest_categorical("reduced_lag", [False, True]),
            "fast_response": trial.suggest_categorical("fast_response", [False, True]),
            "use_ema_filter": trial.suggest_categorical("use_ema_filter", [False, True]),
            "ema_length": trial.suggest_int("ema_length", 80, 250),
            "use_rsi_filter": trial.suggest_categorical("use_rsi_filter", [False, True]),
            "rsi_length": trial.suggest_int("rsi_length", 8, 30),
            "rsi_ob": trial.suggest_int("rsi_ob", 60, 80),
            "rsi_os": trial.suggest_int("rsi_os", 20, 45),
            "use_atr_stops": True,
            "atr_length": trial.suggest_int("atr_length", 7, 30),
            "sl_mult": trial.suggest_float("sl_mult", 1.0, 4.0),
            "tp_mult": trial.suggest_float("tp_mult", 1.5, 6.0),
            "use_trailing_stop": trial.suggest_categorical("use_trailing_stop", [False, True]),
            "trail_mult": trial.suggest_float("trail_mult", 1.0, 5.0),
        }

        strat = make_strategy(**params)
        bt = BacktesterV2(
            df.copy(),
            initial_capital=100,
            commission_pct=0.045,
            slippage_pct=0.0,
            slippage_ticks=3,
            tick_size=0.01,
            history_window=512,
        )
        bt.run(strat, silent=True)
        metrics = compute_metrics(bt)

        score = default_score(metrics)

        trial.set_user_attr("metrics", metrics)
        return score

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=args.trials, show_progress_bar=True)

    best = study.best_trial
    print("\n=== OPTUNA BEST TRIAL ===")
    print(f"score: {best.value:.4f}")
    print("params:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")
    print("metrics:")
    for k, v in best.user_attrs.get("metrics", {}).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
