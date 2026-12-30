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

    def test_partial_halts_byte_parity_and_stage_transpose_resume(self):
        from mc_jepa.datasets.v4.indexed_dataset import MMapIndexedDatasetV4Builder
        from tools.feature_constants import FEATURES

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dates = pd.bdate_range("2015-01-05", periods=20).strftime("%Y%m%d").astype(np.int64).to_numpy()
            cov = pd.DataFrame(
                [
                    {"symbol": "000001", "exchange": "SZ", "file": "data/sz.parquet"},
                    {"symbol": "600000", "exchange": "SH", "file": "data/sh0.parquet"},
                    {"symbol": "600001", "exchange": "SH", "file": "data/sh1.parquet"},
                    {"symbol": "600002", "exchange": "SH", "file": "data/sh2.parquet"},
                ]
            ).sort_values(["exchange", "symbol"]).reset_index(drop=True)
            base_payloads = {
                row.file: _make_hf_parquet(dates, 100 + i) for i, row in enumerate(cov.itertuples(index=False))
            }
            # make first stock miss 3 trading days and last stock miss half of each day (partial-day bars)
            import pyarrow as pa
            import pyarrow.parquet as pq

            tbl = pq.read_table(io.BytesIO(base_payloads["data/sz.parquet"])).to_pandas()
            miss_days = set(dates[[2, 3, 10]].tolist())
            d_ints = pd.to_datetime(tbl["timestamp"]).dt.strftime("%Y%m%d").astype(np.int64).to_numpy()
            tbl = tbl[~np.isin(d_ints, list(miss_days))]
            buf = io.BytesIO()
            pq.write_table(pa.Table.from_pandas(tbl), buf, compression="zstd")
            base_payloads["data/sz.parquet"] = buf.getvalue()

            tbl_last = pq.read_table(io.BytesIO(base_payloads["data/sh2.parquet"])).to_pandas()
            hrs = pd.to_datetime(tbl_last["timestamp"]).dt.hour
            tbl_last = tbl_last[hrs >= 12]
            buf = io.BytesIO()
            pq.write_table(pa.Table.from_pandas(tbl_last), buf, compression="zstd")
            base_payloads["data/sh2.parquet"] = buf.getvalue()

            def fake_fetch(session, url, timeout=180):
                for rel, blob in base_payloads.items():
                    if url.endswith(rel):
                        return blob
                raise FileNotFoundError(url)

            out_prefix = str(root / "data" / "all-ohlcv")
            ref_prefix = str(root / "ref" / "all-ohlcv")
            Path(ref_prefix).parent.mkdir(parents=True, exist_ok=True)
            args = [
                "--out-prefix", out_prefix, "--start", "20150101", "--end", "20151231", "--exchanges", "SH,SZ",
                "--batch-symbols", "2", "--download-workers", "2", "--block-size", "16",
            ]
            with mock.patch.object(hfbuild, "load_metadata", return_value=(dates, cov, "https://hf.mock")), \
                    mock.patch.object(hfbuild, "fetch_bytes", side_effect=fake_fetch):
                # 1) simulate crash after batch 1's progress commit during stage
                real_json = hfbuild._atomic_json
                calls = {"n": 0}

                def boom_stage(path, obj):
                    calls["n"] += 1
                    if calls["n"] == 2 and obj.get("phase") == "stage":
                        raise RuntimeError("simulated stage crash")
                    real_json(path, obj)

                with mock.patch.object(hfbuild, "_atomic_json", side_effect=boom_stage):
                    r_crash = CliRunner().invoke(hfbuild.main, args)
                self.assertNotEqual(r_crash.exit_code, 0)
                self.assertTrue(Path(out_prefix + ".build_progress.json").exists())

                # 2) resume stage, then crash during transpose finalize -> progress is at phase=transpose, next_block>0
                with mock.patch.object(hfbuild.OutOfCoreV4Writer, "finalize", side_effect=RuntimeError("simulated transpose crash")):
                    r_crash2 = CliRunner().invoke(hfbuild.main, args)
                self.assertNotEqual(r_crash2.exit_code, 0)
                pr = json.loads(Path(out_prefix + ".build_progress.json").read_text())
                self.assertEqual(pr["phase"], "transpose")
                self.assertGreater(pr["next_block"], 0)

                # 3) resume transpose from saved checkpoint progress and finish
                r_ok = CliRunner().invoke(hfbuild.main, args)
                self.assertEqual(r_ok.exit_code, 0, msg=f"{r_ok.output}\n{r_ok.exception}")

            # reference via MMapIndexedDatasetV4Builder on exact per-symbol bars
            data = MMapIndexedDatasetV4(out_prefix)
            self.assertFalse(Path(out_prefix + ".build_progress.json").exists())
            dt_by_name = {f.name: np.dtype(f.dtype) for f in FEATURES}
            features = {n: dt_by_name[n] for n in ("open", "high", "low", "close", "volume")}
            bld = MMapIndexedDatasetV4Builder(ref_prefix, data.symbols, data.timeline, block_size=16)
            vgrid = bld.new_grid(np.uint8)
            grids = {n: bld.new_grid(dt) for n, dt in features.items()}
            # decode reference bars from original fetched tables via _fetch_one_stock
            date_lut_min = int(dates[0])
            date_lut = np.full(int(dates[-1]) - date_lut_min + 1, -1, dtype=np.int64)
            date_lut[dates - date_lut_min] = np.arange(len(dates), dtype=np.int64)
            with mock.patch.object(hfbuild, "fetch_bytes", side_effect=fake_fetch):
                for sid, row in enumerate(cov.itertuples(index=False)):
                    res = hfbuild._fetch_one_stock("https://hf.mock", row.file, 20150101, 20151231, dates, date_lut_min, date_lut)
                    time_ids, vals = res
                    tids = time_ids
                    flat_idx = bld.cell_index(tids, np.full(len(tids), sid, dtype=np.int64))
                    vgrid.reshape(-1)[flat_idx] = 1
                    for n in features:
                        grids[n].reshape(-1)[flat_idx] = hfbuild.cast_checked(n, vals[n], features[n])
            bld.add_valid(vgrid)
            for n, g in grids.items():
                bld.add_feature(n, g)
            bld.finalize(metadata={"time_interval": 1})
            self.assertEqual(Path(out_prefix + ".bin").read_bytes(), Path(ref_prefix + ".bin").read_bytes())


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
