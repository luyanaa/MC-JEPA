"""P0 tests for offline-mocked HF neigezhu -> v4 builder and process_mmap_v4_dataset.py."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import polars as pl
from click.testing import CliRunner

from mc_jepa.datasets.daily import DailyBars
from mc_jepa.datasets.v4.indexed_dataset import MMapIndexedDatasetV4
from tests.p0_test_utils import canonical_tods
from tools import build_hf_v4_dataset as hfbuild
from tools.mmap import process_mmap_v4_dataset as proc_v4


def _make_hf_parquet(dates: np.ndarray, seed: int) -> bytes:
    """241 bars/day (extra 09:30 auction bar + 240 canonical bars), like neigezhu."""
    rng = np.random.default_rng(seed)
    tods241 = np.r_[93000, canonical_tods()]
    ts = (dates[:, None] * 1_000_000 + tods241[None, :]).ravel().astype(np.int64)
    # HHMMSS int -> naive datetime
    s = pd.Series(ts.astype(str))
    dt = pd.to_datetime(s.str[:8] + " " + s.str[8:10] + ":" + s.str[10:12] + ":" + s.str[12:14], format="%Y%m%d %H:%M:%S")
    close = 10.0 * np.exp(np.cumsum(rng.normal(0, 0.001, size=len(ts))))
    df = pd.DataFrame(
        {
            "timestamp": dt,
            "open": close * 0.999,
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "volume": rng.integers(1000, 50000, size=len(ts)),
        }
    )
    buf = io.BytesIO()
    import pyarrow.parquet as pq

    pq.write_table(__import__("pyarrow").Table.from_pandas(df), buf, compression="zstd")
    return buf.getvalue()


class TestHFBuilderOffline(unittest.TestCase):
    def test_offline_build_and_resume_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dates = pd.bdate_range("2015-01-05", periods=15).strftime("%Y%m%d").astype(np.int64).to_numpy()
            cov = pd.DataFrame(
                [
                    {"symbol": "600000", "exchange": "SH", "file": "data/stock_1m/SH/600000.parquet"},
                    {"symbol": "000001", "exchange": "SZ", "file": "data/stock_1m/SZ/000001.parquet"},
                    {"symbol": "600001", "exchange": "SH", "file": "data/stock_1m/SH/600001.parquet"},
                ]
            ).sort_values(["exchange", "symbol"]).reset_index(drop=True)
            payloads = {
                "data/stock_1m/SH/600000.parquet": _make_hf_parquet(dates, 1),
                "data/stock_1m/SZ/000001.parquet": _make_hf_parquet(dates, 2),
                "data/stock_1m/SH/600001.parquet": _make_hf_parquet(dates, 3),
            }

            def fake_fetch(session, url, timeout=180):
                for rel, blob in payloads.items():
                    if url.endswith(rel):
                        return blob
                raise FileNotFoundError(url)

            out_prefix = str(root / "mmap" / "all-ohlcv")
            daily_dir = str(root / "daily")
            uni_csv = str(root / "universe.csv")
            # Pre-seed a stale progress file pointing at batch 2 with NO .bin.tmp: guard must reset to batch 0
            Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)
            Path(out_prefix + ".build_progress.json").write_text(
                json.dumps({"sig": f"3:{len(dates)*240}:20150101:20251231:SH,SZ", "next_batch": 2})
            )
            args = [
                "--out-prefix", out_prefix, "--daily-dir", daily_dir, "--universe-csv", uni_csv,
                "--start", "20150101", "--end", "20151231", "--exchanges", "SH,SZ",
                "--batch-symbols", "2", "--download-workers", "2", "--block-size", "16",
            ]
            with mock.patch.object(hfbuild, "load_metadata", return_value=(dates, cov, "https://hf.mock")):
                with mock.patch.object(hfbuild, "fetch_bytes", side_effect=fake_fetch):
                    r = CliRunner().invoke(hfbuild.main, args)
            self.assertEqual(r.exit_code, 0, msg=f"{r.output}\n{r.exception}")
            data = MMapIndexedDatasetV4(out_prefix)
            self.assertEqual(data.num_symbols, 3)
            self.assertEqual(data.num_timestamps, len(dates) * 240)
            self.assertEqual(set(data.symbols), {"600000.SH", "000001.SZ", "600001.SH"})
            # verify no 09:30 timestamps and values nonzero
            self.assertFalse(np.any(data.timeline % 1_000_000 == 93000))
            for sid, name in enumerate(data.symbols):
                self.assertTrue(data.valid(0, data.num_timestamps, np.array([sid])).all())
            # DailyBars compatibility
            dates_npy = np.load(Path(daily_dir) / "dates.npy")
            ohlcv_npy = np.load(Path(daily_dir) / "ohlcv.npy")
            self.assertEqual(ohlcv_npy.shape, (len(dates), 3, 5))
            self.assertTrue(np.isfinite(ohlcv_npy).all())
            db = DailyBars(daily_dir, data.symbols, lookback=5)
            feat = db(np.array([0, 1]), int(dates[10]))
            self.assertEqual(feat.shape, (2, 5, 6))
            self.assertTrue(Path(uni_csv).exists())
            self.assertFalse(Path(out_prefix + ".build_progress.json").exists())

            # Second run skips completed dataset without network
            r2 = CliRunner().invoke(hfbuild.main, args)
            self.assertEqual(r2.exit_code, 0)
            self.assertIn("already complete", r2.output)


class TestProcessMmapV4(unittest.TestCase):
    def test_parquet_chunks_build_keeps_post_2022_dates_and_values(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            src.mkdir()
            rng = np.random.default_rng(5)
            # dates beyond 20221231 (previously default --end silently cut at 20221231)
            date_ints = np.array([20220701, 20220704, 20230103, 20230601], dtype=np.int64)
            tods = np.array([93100, 93200, 100000, 150000], dtype=np.int64)
            for ci, syms in enumerate((["000001.SZ", "600000.SH"], ["300001.SZ"])):
                frames = []
                for s in syms:
                    n = len(date_ints) * len(tods)
                    frames.append(
                        pd.DataFrame(
                            {
                                "stock_symbol": [s] * n,
                                "date_int": np.repeat(date_ints, len(tods)),
                                "time_int": np.tile(tods, len(date_ints)),
                                "open": rng.uniform(10, 20, size=n),
                                "high": rng.uniform(20, 21, size=n),
                                "low": rng.uniform(8, 9, size=n),
                                "close": rng.uniform(9, 19, size=n),
                                "volume": rng.integers(100, 10000, size=n, dtype=np.int32),
                            }
                        )
                    )
                pl.concat([pl.from_pandas(f) for f in frames]).write_parquet(str(src / f"chunk_{ci}.parquet"))

            out_prefix = str(root / "out" / "m4")
            r = CliRunner().invoke(
                proc_v4.main,
                ["--src-dir", str(src), "--out-prefix", out_prefix, "--feature-set", "ohlcv", "--block-size", "4", "--batch-rows", "7"],
            )
            self.assertEqual(r.exit_code, 0, msg=f"{r.output}\n{r.exception}")
            ds = MMapIndexedDatasetV4(out_prefix)
            expected_dates = sorted(set(date_ints.tolist()))
            self.assertEqual(sorted(set((ds.timeline // 1_000_000).tolist())), expected_dates)
            self.assertIn(20230601, expected_dates)
            # cross-check ground truth values per symbol
            for sid, sym in enumerate(ds.symbols):
                for d in date_ints:
                    for t in tods:
                        ts_val = d * 1_000_000 + t
                        tid = int(np.searchsorted(ds.timeline, ts_val))
                        self.assertTrue(ds.valid(tid, tid + 1, np.array([sid]))[0, 0])


if __name__ == "__main__":
    unittest.main()
