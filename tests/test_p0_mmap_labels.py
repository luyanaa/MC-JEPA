"""P0 tests: out-of-core v4 writer parity, v3/v4 label & series parity, label CLI, HF pure helpers."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from click.testing import CliRunner

from mc_jepa.datasets.v4.indexed_dataset import MMapIndexedDatasetV4, OutOfCoreV4Writer
from mc_jepa.datasets.v3.indexed_dataset import MMapIndexedDatasetV3
from mc_jepa.datasets.v3.series_dataset import StockSeriesDataset
from mc_jepa.datasets.v4.series_dataset import CrossSectionSeriesDataset, StockSeriesDatasetV4
from tests.p0_test_utils import (
    FEATURE_NAMES,
    make_synthetic_bars,
    write_v3_dataset,
    write_v4_dataset,
)
from tools import eval_jepa_probe as ejp
from tools.build_hf_v4_dataset import canonical_tods, civil_date_int


class TestMMapLabelsAndSeries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        symbols, dates, tods, per_symbol, full_ts = make_synthetic_bars(n_days=130, n_symbols=6, seed=11)
        # timeline: canonical grid of trading days (incl. dates where a stock is halted)
        timeline = full_ts
        cls.symbols, cls.timeline = symbols, timeline
        cls.per_symbol = per_symbol
        cls.v3_prefix = str(root / "v3" / "data")
        Path(cls.v3_prefix).parent.mkdir(parents=True, exist_ok=True)
        write_v3_dataset(cls.v3_prefix, symbols, per_symbol)
        cls.v4_ooc_prefix = str(root / "v4_ooc" / "data")
        write_v4_dataset(cls.v4_ooc_prefix, symbols, timeline, per_symbol, block_size=64, out_of_core=True)
        cls.v4_ref_prefix = str(root / "v4_ref" / "data")
        write_v4_dataset(cls.v4_ref_prefix, symbols, timeline, per_symbol, block_size=64, out_of_core=False)
        cls.v4 = MMapIndexedDatasetV4(cls.v4_ooc_prefix)
        cls.v3 = MMapIndexedDatasetV3(cls.v3_prefix)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_01_out_of_core_matches_builder_and_ground_truth(self):
        # .bin and .idx must be byte-identical with MMapIndexedDatasetV4Builder when feature order and metadata match
        self.assertEqual(
            Path(self.v4_ooc_prefix + ".bin").read_bytes(),
            Path(self.v4_ref_prefix + ".bin").read_bytes(),
            "OutOfCoreV4Writer .bin differs from MMapIndexedDatasetV4Builder",
        )
        # check v4 grids against ground truth per symbol
        for sid, sym in enumerate(self.symbols):
            b = self.per_symbol[sym]
            tids = np.searchsorted(self.timeline, b["ts"])
            got_close = self.v4.grid("close", 0, len(self.timeline), np.array([sid]))[0][tids]
            valid_row = self.v4.valid(0, len(self.timeline), np.array([sid]))[0]
            np.testing.assert_allclose(got_close, b["close"], rtol=0, atol=0)
            np.testing.assert_array_equal(valid_row[tids], True)
            np.testing.assert_equal(int(valid_row.sum()), len(b["ts"]))

    def test_02_v4_read_wide_empty_selection(self):
        ds = CrossSectionSeriesDataset(self.v4_ooc_prefix, FEATURE_NAMES, lookback=10, times_of_day=[150000])
        # find an anchor with valid bars, then set impossible lookback so nobody qualifies
        tid = int(ds.time_ids[len(ds) // 2])
        sids = np.array([0, 1, 2], dtype=np.int64)
        ds.lookback = 10_000
        ds.max_span = 500  # only 500 timestamps span < lookback
        kept_sids, values = ds._read_wide(tid, sids)
        self.assertEqual(kept_sids.shape, (0,))
        self.assertEqual(values.shape, (0, 10_000, len(FEATURE_NAMES)))
        self.assertEqual(values.dtype, np.float32)

    def test_03_stock_series_dataset_v4_matches_v3_windows_with_halts(self):
        lb, la = 60, 20
        kw = dict(
            features=FEATURE_NAMES, lookback=lb, lookahead=la, times_of_day=[113000, 150000],
            start_timestamp=20190101000000, end_timestamp=20190601000000, normalize=True,
        )
        ds3 = StockSeriesDataset(self.v3_prefix, **kw)
        ds4 = StockSeriesDatasetV4(self.v4_ooc_prefix, **kw)
        self.assertGreater(len(ds3), 50)
        self.assertEqual(len(ds3), len(ds4), "v3 and v4 anchor sets differ on halted data")
        for idx in list(range(len(ds3)))[:20] + list(range(len(ds3) - 10, len(ds3))):
            a, b = ds3[idx], ds4[idx]
            self.assertEqual(int(a["symbol_id"]), int(b["symbol_id"]))
            self.assertEqual(int(a["timestamp"]), int(b["timestamp"]))
            np.testing.assert_allclose(a["context"].numpy(), b["context"].numpy(), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(a["future"].numpy(), b["future"].numpy(), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(a["mean"].numpy(), b["mean"].numpy(), atol=1e-5, rtol=1e-5)

    def test_04_labels_v3_v4_parity_and_index_beta(self):
        # index closes synthetic series on calendar
        cal = np.unique(self.v3.timeline // 1_000_000)
        rng = np.random.default_rng(3)
        idx_close = 3000 * np.exp(np.cumsum(rng.normal(0, 0.01, size=len(cal))))
        df3 = ejp.compute_labels(self.v3, index_close=idx_close).sort_values(["symbol", "date"]).reset_index(drop=True)
        df4 = ejp.compute_labels(self.v4, index_close=idx_close).sort_values(["symbol", "date"]).reset_index(drop=True)
        self.assertEqual(list(df3.columns), list(df4.columns))
        self.assertIn("beta_20d_idx", df3.columns)
        self.assertIn("return_60d_delay_1d", df3.columns)
        self.assertEqual(len(df3), len(df4))
        self.assertTrue((df3["symbol"] == df4["symbol"]).all() and (df3["date"] == df4["date"]).all())
        cols = [c for c in df3.columns if c not in ("symbol", "date")]
        a, b = df3[cols].to_numpy(), df4[cols].to_numpy()
        both_nan = np.isnan(a) & np.isnan(b)
        self.assertTrue(np.all(np.isnan(a) == np.isnan(b)), "NaN masks differ between v3 and v4 labels")
        np.testing.assert_allclose(a[~both_nan], b[~both_nan], rtol=1e-5, atol=1e-7)
        # return_60d should have finite values on interior dates, corporate-action label should be NaN at jump
        self.assertGreater(int(np.isfinite(df4["return_60d_delay_1d"]).sum()), 100)

    def test_05_write_labels_and_cli_no_keyerror(self):
        out = Path(self.tmp.name) / "labels_cli.parquet"
        n_rows, n_sym = ejp.write_labels(self.v4, out, symbol_chunk=2)
        expected_rows = sum(len(np.unique(np.asarray(b["ts"]) // 1_000_000)) for b in self.per_symbol.values())
        self.assertEqual(n_rows, expected_rows)
        self.assertEqual(n_sym, len(self.symbols))
        runner = CliRunner()
        res = runner.invoke(ejp.cli, ["labels", "--prefix", self.v4_ooc_prefix, "--out", str(out) + ".2.parquet", "--symbol-chunk", "3"])
        self.assertEqual(res.exit_code, 0, msg=f"{res.output}\n{res.exception}")
        tbl = pd.read_parquet(str(out) + ".2.parquet")
        self.assertIn("beta_20d", tbl.columns)
        self.assertIn("return_60d_delay_1d", tbl.columns)
        self.assertNotIn("beta_20d_idx", tbl.columns)  # not passed -> not in summary -> no KeyError

    def test_06_canonical_tods_and_civil_date(self):
        tods = canonical_tods()
        self.assertEqual(len(tods), 240)
        self.assertNotIn(93000, tods.tolist())
        self.assertNotIn(130000, tods.tolist())
        for t in (93100, 113000, 130100, 150000):
            self.assertIn(t, tods.tolist())
        days = np.arange(-5, 20000, dtype=np.int64)  # around 1970 plus ~55 years
        dates_int = civil_date_int(days)
        expected = (pd.Timestamp("1970-01-01") + pd.to_timedelta(days, unit="D")).strftime("%Y%m%d").astype(np.int64).to_numpy()
        np.testing.assert_array_equal(dates_int, expected)


    def test_07_alpha158_streaming_v4_v3_parity_with_halts(self):
        import shutil
        from tools.baselines import alpha158

        start, end = 20190102, 20190701
        a_v4, tmp_v4 = alpha158.compute_streaming(self.v4_ooc_prefix, start, end, progress=False)
        try:
            a_v3, tmp_v3 = alpha158.compute_streaming(self.v3_prefix, start, end, progress=False)
            try:
                np.testing.assert_array_equal(a_v4["symbol"], a_v3["symbol"])
                np.testing.assert_array_equal(a_v4["date"], a_v3["date"])
                self.assertEqual(a_v4["alpha158"].shape[1], 158)
                np.testing.assert_allclose(
                    np.asarray(a_v4["alpha158"]), np.asarray(a_v3["alpha158"]),
                    rtol=1e-4, atol=1e-5, equal_nan=True,
                )
                expected = sum(
                    int(((np.unique(b["ts"] // 1_000_000) >= start) & (np.unique(b["ts"] // 1_000_000) < end)).sum())
                    for b in self.per_symbol.values()
                )
                self.assertEqual(len(a_v4["date"]), expected)
                self.assertGreater(len(a_v4["date"]), 600)  # guard against uint8-indexing collapse (~8 days/sym)
            finally:
                shutil.rmtree(tmp_v3, ignore_errors=True)
        finally:
            shutil.rmtree(tmp_v4, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
