import tempfile
import unittest
from pathlib import Path

import pandas as pd

from engine.data_loader import load_csv, parse_timestamps


class DataLoaderTests(unittest.TestCase):
    def test_parse_mixed_timestamps(self):
        s = pd.Series([
            "2018-01-01T00:00:00Z",
            "2018-01-01T04:00:00+00:00",
            1514788800,          # epoch seconds
            1514803200000,       # epoch milliseconds
        ])
        out = parse_timestamps(s)
        self.assertEqual(len(out), 4)
        self.assertTrue(out.notna().all())
        self.assertEqual(str(out.iloc[0]), "2018-01-01 00:00:00")

    def test_load_csv_adds_volume_when_missing(self):
        csv_text = """time,open,high,low,close
2018-01-01T00:00:00Z,1,2,0.5,1.5
2018-01-01T04:00:00Z,1.5,2.2,1.2,2.0
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.csv"
            p.write_text(csv_text)
            df = load_csv(str(p))

        self.assertIn("volume", df.columns)
        self.assertAlmostEqual(df["volume"].iloc[0], 1.0)
        self.assertEqual(list(df.columns), ["open", "high", "low", "close", "volume"])


if __name__ == "__main__":
    unittest.main()
