import unittest

import pandas as pd

from engine.backtester_v2 import BacktesterV2


class BacktesterV2Tests(unittest.TestCase):
    def _sample_df(self):
        idx = pd.date_range("2024-01-01", periods=4, freq="4h")
        return pd.DataFrame(
            {
                "open": [100, 101, 105, 106],
                "high": [101, 106, 107, 108],
                "low": [99, 100, 103, 104],
                "close": [100, 105, 106, 107],
                "volume": [1, 1, 1, 1],
            },
            index=idx,
        )

    def test_intrabar_take_profit_executes(self):
        df = self._sample_df()

        def strat(i, row, history, bt):
            if i == 0 and bt.position == 0:
                bt.buy(row["close"], "entry")
                bt.set_stop_loss(bt.entry_price - 5)
                bt.set_take_profit(bt.entry_price + 4)

        bt = BacktesterV2(df, initial_capital=1000, commission_pct=0.0, slippage_pct=0.0)
        bt.run(strat, silent=True)

        self.assertGreaterEqual(len(bt.trades), 1)
        self.assertEqual(bt.trades[0].exit_reason, "Take Profit")

    def test_pyramiding_allows_multiple_entries(self):
        df = self._sample_df()

        def strat(i, row, history, bt):
            if i in (0, 1):
                bt.buy(row["close"], f"entry_{i}")

        bt = BacktesterV2(
            df,
            initial_capital=1000,
            commission_pct=0.0,
            slippage_pct=0.0,
            max_pyramiding=2,
        )
        bt.run(strat, silent=True)

        self.assertEqual(len(bt.trades), 1)
        # Two pyramid entries opened (each sized as capital / max_pyramiding).
        self.assertEqual(len(bt.open_entries), 0)  # closed at end-of-data
        # Leg 0: 500/100 = 5.0, Leg 1: 500/105 = 4.762
        # Total should be less than 10 (single-entry full capital) but more than 5 (single leg)
        self.assertGreater(bt.trades[0].size, 5)
        self.assertLess(bt.trades[0].size, 10)


    def test_sharpe_annualization_adapts_to_frequency(self):
        """Sharpe ratio annualization should detect bar frequency, not assume 4H."""
        # Daily bars
        idx_daily = pd.date_range("2024-01-01", periods=30, freq="1D")
        df_daily = pd.DataFrame(
            {
                "open": [100 + i * 0.5 for i in range(30)],
                "high": [101 + i * 0.5 for i in range(30)],
                "low": [99 + i * 0.5 for i in range(30)],
                "close": [100 + i * 0.5 for i in range(30)],
                "volume": [1] * 30,
            },
            index=idx_daily,
        )

        bt = BacktesterV2(df_daily, initial_capital=1000, commission_pct=0.0, slippage_pct=0.0)
        bars_per_year = bt._estimate_bars_per_year()
        # Daily bars => ~365 bars/year
        self.assertAlmostEqual(bars_per_year, 365.25, delta=1.0)

        # 4H bars
        idx_4h = pd.date_range("2024-01-01", periods=30, freq="4h")
        df_4h = pd.DataFrame(
            {
                "open": [100] * 30,
                "high": [101] * 30,
                "low": [99] * 30,
                "close": [100] * 30,
                "volume": [1] * 30,
            },
            index=idx_4h,
        )
        bt_4h = BacktesterV2(df_4h, initial_capital=1000, commission_pct=0.0, slippage_pct=0.0)
        bars_4h = bt_4h._estimate_bars_per_year()
        # 4H = 6 bars/day => ~2191 bars/year
        self.assertAlmostEqual(bars_4h, 365.25 * 6, delta=5.0)

    def test_pyramiding_does_not_exceed_capital(self):
        """Each pyramid leg should use capital/max_pyramiding, not full capital."""
        idx = pd.date_range("2024-01-01", periods=5, freq="4h")
        df = pd.DataFrame(
            {
                "open": [100, 100, 100, 100, 100],
                "high": [101, 101, 101, 101, 101],
                "low": [99, 99, 99, 99, 99],
                "close": [100, 100, 100, 100, 100],
                "volume": [1] * 5,
            },
            index=idx,
        )

        def strat(i, row, history, bt):
            if i in (0, 1):
                bt.buy(row["close"], f"entry_{i}")

        bt = BacktesterV2(
            df, initial_capital=1000, commission_pct=0.0, slippage_pct=0.0,
            max_pyramiding=2,
        )
        bt.run(strat, silent=True)

        # With 2 legs at price 100, each should get 500/100=5 units
        # Total = 10, which equals capital/price (not 2x capital/price)
        self.assertEqual(len(bt.trades), 1)
        self.assertAlmostEqual(bt.trades[0].size, 10.0, places=2)


if __name__ == "__main__":
    unittest.main()
