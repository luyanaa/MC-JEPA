"""P0 tests: symbol-major mirror parity with v4 grids, CrossSectionPanelDataset and Alpha158."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from click.testing import CliRunner

from mc_jepa.datasets.v4.indexed_dataset import MMapIndexedDatasetV4
from mc_jepa.datasets.v4.panel_dataset import CrossSectionPanelDataset
from mc_jepa.datasets.v4.symbol_major import SymbolMajorStore
from tests.p0_test_utils import FEATURE_NAMES, make_synthetic_bars, write_v4_dataset
from tools import build_symbol_major_mirror as bsm
from tools.baselines import alpha158


class TestSymbolMajorMirror(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        symbols, dates, tods, per_symbol, full_ts = make_synthetic_bars(n_days=100, n_symbols=24, seed=23)
        cls.symbols, cls.timeline, cls.per_symbol = symbols, full_ts, per_symbol
        cls.v4_prefix = str(root / "v4" / "data")
        write_v4_dataset(cls.v4_prefix, symbols, full_ts, per_symbol, block_size=64, out_of_core=True)
        cls.v4 = MMapIndexedDatasetV4(cls.v4_prefix)
        cls.mirror_dir = root / "mirror"
        # chunk_symbols smaller than S and odd time_chunk to exercise partial chunks and B-unaligned slices
        r = CliRunner().invoke(
            bsm.main,
            [
                "--prefix", cls.v4_prefix, "--out-dir", str(cls.mirror_dir),
                "--write-symbols", "5", "--time-chunk", "317",
            ],
        )
        if r.exit_code != 0:
            raise r.exception
        cls.store = SymbolMajorStore(cls.mirror_dir)

    @classmethod
    def tearDownClass(cls):
        cls.store.close()
        cls.tmp.cleanup()

    def test_01_mirror_matches_v4_grids_and_valid(self):
        d, st = self.v4, self.store
        T = d.num_timestamps
        for fi, name in enumerate(d.feature_names):
            ref = d.grid(name, 0, T, dtype=np.float32)
            got = np.asarray(st.ohlcv[:, :, fi])
            np.testing.assert_array_equal(got, ref)
            np.testing.assert_array_equal(np.asarray(st.valid_mm).astype(bool), np.asarray(d.valid(0, T)))
        np.testing.assert_array_equal(np.asarray(st.timeline), d.timeline)

    def test_02_eligibility_table_matches_v4_eligible_symbols(self):
        d, st = self.v4, self.store
        lb, la = 960, 269
        anchors = np.arange(lb + 5, d.num_timestamps - la - 5, 137, dtype=np.int64)
        for span_ratio in (1.0, 2.0):
            tab = st.compute_eligibility_table(anchors, lb, la, None, span_ratio, chunk_symbols=5)
            for i, t in enumerate(anchors):
                ref = d.eligible_symbols(int(t), lb, la, None, span_ratio)
                np.testing.assert_array_equal(np.flatnonzero(tab[i]), ref)

    def test_03_panel_dataset_symbol_major_matches_v4_exact(self):
        common = dict(
            data_prefix=self.v4_prefix,
            features=FEATURE_NAMES,
            lookback=960,
            lookahead=269,
            times_of_day=[100000, 113000, 150000],
            start_timestamp=int(self.timeline[0]),
            end_timestamp=int(self.timeline[-1]) + 1,
            min_symbols=3,
            max_symbols=8,
            seed=666,
        )
        for span_ratio in (1.0, 2.0):
            ds_ref = CrossSectionPanelDataset(**common, span_ratio=span_ratio, deterministic=True)
            ds_sm = CrossSectionPanelDataset(
                **common, span_ratio=span_ratio, deterministic=True, symbol_major_dir=str(self.mirror_dir)
            )
            self.assertEqual(ds_ref.time_ids.tolist(), ds_sm.time_ids.tolist())
            # deterministic=True subsamples by seed+timestamp -> symbol_ids must match exactly
            for idx in [0, 1, len(ds_ref) // 3, len(ds_ref) // 2, len(ds_ref) - 1]:
                a, b = ds_ref[idx], ds_sm[idx]
                self.assertEqual(a["symbol_ids"].tolist(), b["symbol_ids"].tolist())
                for k in ("context", "future", "mean", "std"):
                    np.testing.assert_array_equal(a[k].numpy(), b[k].numpy(), err_msg=f"{k} idx={idx}")

        # non-deterministic path: same torch seed -> identical random stock subsets (RNG semantics unchanged)
        ds_ref = CrossSectionPanelDataset(**common, span_ratio=1.0, deterministic=False)
        ds_sm = CrossSectionPanelDataset(
            **common, span_ratio=1.0, deterministic=False, symbol_major_dir=str(self.mirror_dir)
        )
        for idx in (3, 17, 200):
            torch.manual_seed(1234 + idx)
            a = ds_ref[idx]
            torch.manual_seed(1234 + idx)
            b = ds_sm[idx]
            self.assertEqual(a["symbol_ids"].tolist(), b["symbol_ids"].tolist())
            np.testing.assert_array_equal(a["context"].numpy(), b["context"].numpy())

    def test_04_alpha158_symbol_major_matches_v4_streaming(self):
        import shutil

        work = Path(self.mirror_dir).parent / "alpha_work"
        work.mkdir(exist_ok=True)
        s = 20190101
        e = 20190501
        a_v4, tmp1 = alpha158.compute_streaming(self.v4_prefix, s, e, progress=False, slice_t=2000)
        a_sm, tmp2 = alpha158.compute_streaming(
            self.v4_prefix, s, e, progress=False, symbol_major_dir=str(self.mirror_dir), num_workers=2
        )
        try:
            np.testing.assert_array_equal(np.asarray(a_sm["symbol"]), np.asarray(a_v4["symbol"]))
            np.testing.assert_array_equal(np.asarray(a_sm["date"]), np.asarray(a_v4["date"]))
            x1, x2 = np.asarray(a_sm["alpha158"]), np.asarray(a_v4["alpha158"])
            np.testing.assert_allclose(x2, x1, rtol=1e-5, atol=1e-5, equal_nan=True)
        finally:
            shutil.rmtree(tmp1, ignore_errors=True)
            shutil.rmtree(tmp2, ignore_errors=True)

    def test_05_trainer_config_accepts_symbol_major_dir_override(self):
        import yaml

        root = Path(__file__).resolve().parents[1]
        canonical = (
            "jepa-series-10m.yaml",
            "jepa-panel-factorized-10m.yaml",
            "mc-jepa-panel-10m.yaml",
            "mc-jepa-fund-panel-10m.yaml",
        )
        for name in canonical:
            cfg = yaml.safe_load((root / "mc_jepa" / "configs" / "panel" / name).read_text())
            self.assertIn("symbol_major_dir", cfg["data"], name)


if __name__ == "__main__":
    unittest.main()
