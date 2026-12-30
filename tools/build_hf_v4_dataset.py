"""Build the full A-share v4 mmap directly from Hugging Face ``neigezhu/china-a-share-1min-ohlcv`` on Colab/Kaggle.

Why a dedicated builder:
- ``neigezhu/china-a-share-1min-ohlcv`` publishes one Zstd parquet per stock (5,795 files, 43.1 GB, 2010..2026) with
  unadjusted prices (the official MC-JEPA dataset is also unadjusted 1-min OHLCV), volume in shares, and 241 bars/day:
  an extra ``09:30`` bar plus ``09:31..11:30, 13:01..15:00``. Dropping ``09:30`` gives the exact canonical 240
  end-of-minute bars (960 bars = 4 trading days).
- Universe is selected ONLY by exchange and overlap with ``[--start, --end]`` from ``instrument_coverage`` (which
  includes delisted stocks), sorted by (exchange, symbol): no turnover-based or survival-based lookahead selection.
- Timeline is the canonical grid of ``market_calendar`` trading days (is_trading_day & has_any_bars) x 240 bar end
  times, so no full-data timeline scan pass is needed and halts simply have ``valid=0``.
- Streams per-stock parquets over HTTP into memory (nothing written to disk except the final v4 mmap and compact
  daily bars), scatters symbol batches directly into ``OutOfCoreV4Writer`` file-backed memmaps, and checkpoints a
  ``build_progress.json`` so an interrupted build on the SAME local disk resumes from the next batch.

Symbol naming: ``<6-digit>.<exchange>`` (e.g. ``600000.SH``, ``000001.SZ``), matching Tushare ``ts_code``.

Usage on Colab:
    PYTHONPATH=. python -m tools.build_hf_v4_dataset \
        --out-prefix /content/data/mmap-v4/all-ohlcv \
        --daily-dir /content/data/daily_bars \
        --universe-csv /content/data/universe.csv \
        --start 20150101 --end 20251231 --exchanges SH,SZ
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import click
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from mc_jepa.datasets.v4.indexed_dataset import (
    MMapIndexedDatasetV4,
    OutOfCoreV4Writer,
    cast_checked,
)
from tools.feature_constants import FEATURES

REPO_ID = "neigezhu/china-a-share-1min-ohlcv"
STORAGE_DTYPES = {f.name: np.dtype(f.dtype) for f in FEATURES}
BAR_COLS = ["timestamp", "open", "high", "low", "close", "volume"]


def canonical_tods() -> np.ndarray:
    """240 end-of-minute HHMMSS labels: 09:31..11:30 and 13:01..15:00."""
    out = []
    for h0, m0, h1, m1 in ((9, 31, 11, 30), (13, 1, 15, 0)):
        t = h0 * 60 + m0
        end = h1 * 60 + m1
        while t <= end:
            out.append((t // 60) * 10000 + (t % 60) * 100)
            t += 1
    return np.array(out, dtype=np.int64)


CANONICAL_TODS = canonical_tods()
TOD_LUT = np.full(200_000, -1, dtype=np.int32)
TOD_LUT[CANONICAL_TODS] = np.arange(len(CANONICAL_TODS))


def civil_date_int(days_since_epoch: np.ndarray) -> np.ndarray:
    """Vectorized civil YYYYMMDD from days since 1970-01-01 (Hinnant's algorithm, exact for all modern dates)."""
    z = days_since_epoch.astype(np.int64) + 719468
    era = np.where(z >= 0, z, z - 146096) // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + np.where(mp < 10, 3, -9)
    year = y + (m <= 2)
    return year * 10000 + m * 100 + d


_TLS = threading.local()


def _http_session() -> requests.Session:
    cached = getattr(_TLS, "session", None)
    if cached is not None:
        return cached
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=frozenset(["GET"]))
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16))
    token = os.environ.get("HF_TOKEN")
    if token:
        s.headers["Authorization"] = f"Bearer {token}"
    _TLS.session = s
    return s


def fetch_bytes(session: requests.Session, url: str, timeout: int = 180) -> bytes:
    r = session.get(url, timeout=(15, timeout))
    r.raise_for_status()
    return r.content


def load_metadata(out_dir: Path, start: int, end: int, exchanges: set[str], max_symbols: int | None, revision: str):
    base = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{revision or 'main'}"
    out_dir.mkdir(parents=True, exist_ok=True)
    s = _http_session()
    cal_cache = out_dir / "hf_market_calendar.parquet"
    cov_cache = out_dir / "hf_instrument_coverage.parquet"
    if not cal_cache.exists():
        cal_cache.write_bytes(fetch_bytes(s, f"{base}/viewer/market_calendar.parquet"))
    if not cov_cache.exists():
        cov_cache.write_bytes(fetch_bytes(s, f"{base}/viewer/instrument_coverage.parquet"))

    cal = pq.read_table(cal_cache).to_pandas()
    cal = cal[cal["is_trading_day"] & cal["has_any_bars"]].copy()
    # date is datetime.date / datetime64 -> YYYYMMDD int
    d_int = pd.to_datetime(cal["date"]).dt.strftime("%Y%m%d").astype(np.int64).to_numpy()
    keep = (d_int >= start) & (d_int <= end)
    dates = np.unique(np.sort(d_int[keep]))
    if len(dates) == 0:
        raise click.ClickException(f"no market trading days in [{start}, {end}]")

    cov = pq.read_table(cov_cache).to_pandas()
    cov = cov[cov["exchange"].isin(exchanges)].copy()
    first_d = pd.to_datetime(cov["first_timestamp"]).dt.strftime("%Y%m%d").astype(np.int64).to_numpy()
    last_d = pd.to_datetime(cov["last_timestamp"]).dt.strftime("%Y%m%d").astype(np.int64).to_numpy()
    cov = cov[(first_d <= end) & (last_d >= start)].copy()
    cov = cov.sort_values(["exchange", "symbol"], kind="stable").reset_index(drop=True)
    if max_symbols is not None and max_symbols < len(cov):
        cov = cov.iloc[:max_symbols].copy().reset_index(drop=True)
    return dates, cov, base


def _fetch_one_stock(base: str, file_rel: str, start: int, end: int, calendar_dates: np.ndarray, date_lut_min: int, date_lut: np.ndarray):
    url = f"{base}/{file_rel}"
    s = _http_session()
    raw = fetch_bytes(s, url)
    tbl = pq.read_table(io.BytesIO(raw), columns=BAR_COLS)
    dt64 = tbl["timestamp"].to_numpy().astype("datetime64[us]")
    sec = dt64.astype("datetime64[s]").astype(np.int64)
    days = sec // 86400
    sod = sec - days * 86400
    date_int = civil_date_int(days)
    tod = (sod // 3600) * 10000 + ((sod % 3600) // 60) * 100
    tod_pos = TOD_LUT[tod]  # -1 for 09:30 auction bar, lunch break, etc.

    arr = {name: tbl[name].to_numpy() for name in BAR_COLS[1:]}
    close = arr["close"]
    finite = np.isfinite(close) & (close > 0)
    for k in ("open", "high", "low"):
        finite &= np.isfinite(arr[k]) & (arr[k] > 0)

    di = date_int - date_lut_min
    in_range = (di >= 0) & (di < len(date_lut))
    di_safe = np.clip(di, 0, len(date_lut) - 1)
    d_pos = date_lut[di_safe]
    keep = finite & in_range & (d_pos >= 0) & (tod_pos >= 0)
    # remove duplicate (date, time) rows if any (parquet is deduped upstream, keep last-free unique guard)
    if keep.sum() == 0:
        return None
    d_pos = d_pos[keep].astype(np.int64)
    t_pos = tod_pos[keep].astype(np.int64)
    time_ids = d_pos * len(CANONICAL_TODS) + t_pos
    order = np.argsort(time_ids, kind="stable")
    time_ids = time_ids[order]
    time_ids, uniq_idx = np.unique(time_ids, return_index=True)  # unique & sorted
    vals = {name: arr[name][keep][order][uniq_idx] for name in BAR_COLS[1:]}
    return time_ids, vals


@click.command()
@click.option("--out-prefix", required=True, help="output v4 mmap prefix (without .bin/.idx)")
@click.option("--daily-dir", default=None, help="optional output dir for dates.npy/symbols.npy/ohlcv.npy daily bars")
@click.option("--universe-csv", default=None, help="optional CSV of selected instruments (PIT metadata)")
@click.option("--start", default=20150101, type=int, show_default=True, help="first date_int inclusive")
@click.option("--end", default=20251231, type=int, show_default=True, help="last date_int inclusive (default keeps test period)")
@click.option("--exchanges", default="SH,SZ", show_default=True, help="comma-separated exchanges (e.g. SH,SZ or SH,SZ,BJ)")
@click.option("--max-symbols", default=None, type=int, help="optional cap for smoke tests (first N in exchange+symbol order)")
@click.option("--batch-symbols", default=64, type=int, show_default=True, help="symbols downloaded/scattered per batch")
@click.option("--download-workers", default=8, type=int, show_default=True, help="concurrent HTTP download threads")
@click.option("--block-size", default=64, type=int, show_default=True)
@click.option("--revision", default=None, help="HF commit SHA / revision to pin (default main)")
def main(
    out_prefix: str,
    daily_dir: str | None,
    universe_csv: str | None,
    start: int,
    end: int,
    exchanges: str,
    max_symbols: int | None,
    batch_symbols: int,
    download_workers: int,
    block_size: int,
    revision: str | None,
):
    out_prefix = os.path.expanduser(out_prefix)
    Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)
    if MMapIndexedDatasetV4.exists(out_prefix):
        data = MMapIndexedDatasetV4(out_prefix)
        print(f"{out_prefix} already complete ({data.num_symbols} symbols, {data.num_timestamps} timestamps), skipping")
        return

    meta_dir = Path(out_prefix).parent / f"{Path(out_prefix).name}_hf_meta"
    dates, cov, base = load_metadata(meta_dir, start, end, set(exchanges.split(",")), max_symbols, revision)
    timeline = (dates[:, None] * 1_000_000 + CANONICAL_TODS[None, :]).astype(np.int64).ravel()
    assert np.all(np.diff(timeline) > 0)

    symbols = [f"{r.symbol}.{r.exchange}" for r in cov.itertuples(index=False)]
    date_lut_min = int(dates[0])
    date_lut = np.full(int(dates[-1]) - date_lut_min + 1, -1, dtype=np.int64)
    date_lut[dates - date_lut_min] = np.arange(len(dates), dtype=np.int64)

    features = {k: STORAGE_DTYPES[k] for k in ("open", "high", "low", "close", "volume")}
    progress_path = Path(out_prefix + ".build_progress.json")
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    start_batch = int(progress.get("next_batch", 0))
    sig = f"{len(symbols)}:{len(timeline)}:{start}:{end}:{exchanges}"
    if progress and progress.get("sig") != sig:
        print("build signature changed; restarting mmap from scratch")
        for suffix in (".bin.tmp", ".idx.tmp"):
            p = Path(out_prefix + suffix)
            if p.exists():
                p.unlink()
        start_batch = 0
    resume = start_batch > 0
    if resume:
        # Never skip batches on a missing/truncated .bin.tmp: OutOfCoreV4Writer(resume=True) would silently
        # recreate a fresh zero-filled sparse file and leave batches < start_batch empty.
        B = block_size
        nblocks = -(-len(timeline) // B)
        cells = nblocks * len(symbols) * B
        align = lambda n: (n + 4095) // 4096 * 4096  # noqa: E731
        exp_bytes = align(cells) + sum(align(cells * np.dtype(dt).itemsize) for dt in features.values())
        tmp_bin = out_prefix + ".bin.tmp"
        actual = os.path.getsize(tmp_bin) if os.path.exists(tmp_bin) else -1
        if actual != exp_bytes:
            print(f"[resume] .bin.tmp size {actual} != expected {exp_bytes}; restarting build from batch 0")
            start_batch, resume = 0, False
    progress.update({"sig": sig, "next_batch": start_batch, "total_symbols": len(symbols), "total_timestamps": len(timeline)})
    progress_path.write_text(json.dumps(progress, indent=2))
    print(
        f"Universe: {len(symbols)} stocks ({exchanges}, incl. delisted), {len(dates)} trading days, "
        f"{len(timeline)} canonical bars, resuming at batch {start_batch}/{-(-len(symbols) // batch_symbols)}"
    )

    if universe_csv:
        Path(universe_csv).parent.mkdir(parents=True, exist_ok=True)
        cov.assign(full_symbol=symbols).to_csv(universe_csv, index=False)

    # compact daily bars table [D, S, 5] float32 (~300 MB for full A-share) accumulated in pass
    D, S = len(dates), len(symbols)
    ohlcv_mm_path = Path(out_prefix + ".daily_ohlcv.tmp.npy")
    from numpy.lib.format import open_memmap

    if daily_dir:
        ohlcv_arr = open_memmap(str(ohlcv_mm_path), mode="w+" if not resume else "r+", dtype=np.float32, shape=(D, S, 5))
        if not resume:
            ohlcv_arr[:] = np.nan
    else:
        ohlcv_arr = None

    all_batches = list(range(0, len(symbols), batch_symbols))
    grid_names = ["valid", *features.keys()]
    t_start = time.time()
    with OutOfCoreV4Writer(out_prefix, symbols, timeline, features, block_size=block_size, resume=resume) as writer:
        with writer.open_many(grid_names) as grids:
            flat_grids = {name: grids[name].reshape(-1) for name in grid_names}
            for b_idx in range(start_batch // batch_symbols, len(all_batches)):
                b_start = all_batches[b_idx]
                sub_cov = cov.iloc[b_start : b_start + batch_symbols]
                # download concurrently, process deterministically in sorted symbol order
                results: list = [None] * len(sub_cov)
                with ThreadPoolExecutor(max_workers=download_workers) as pool:
                    futures = {
                        pool.submit(
                            _fetch_one_stock, base, row.file, start, end, dates, date_lut_min, date_lut
                        ): i
                        for i, row in enumerate(sub_cov.itertuples(index=False))
                    }
                    for fut in as_completed(futures):
                        i = futures[fut]
                        try:
                            results[i] = fut.result()
                        except Exception as e:
                            print(f"  [WARN] download/parse failed for {symbols[b_start + i]}: {e}; retrying inline")
                            try:
                                results[i] = _fetch_one_stock(base, sub_cov.iloc[i].file, start, end, dates, date_lut_min, date_lut)
                            except Exception as e2:
                                print(f"  [ERROR] skipping {symbols[b_start + i]} after retry: {e2}")
                                results[i] = None

                for j, res in enumerate(results):
                    sid = b_start + j
                    if res is None:
                        continue
                    time_ids, vals = res
                    cells = writer.cell_index(time_ids, np.full(len(time_ids), sid, dtype=np.int64))
                    flat_grids["valid"][cells] = 1
                    for name, dtype in features.items():
                        flat_grids[name][cells] = cast_checked(name, vals[name], dtype)
                    if ohlcv_arr is not None and len(time_ids):
                        d_pos = time_ids // len(CANONICAL_TODS)
                        starts = np.flatnonzero(np.r_[True, d_pos[1:] != d_pos[:-1]])
                        ends = np.r_[starts[1:], len(d_pos)]
                        vol = vals["volume"].astype(np.float64)
                        ohlcv_arr[d_pos[starts], sid, 0] = vals["open"][starts].astype(np.float32)
                        ohlcv_arr[d_pos[starts], sid, 1] = np.fmax.reduceat(vals["high"], starts)
                        ohlcv_arr[d_pos[starts], sid, 2] = np.fmin.reduceat(vals["low"], starts)
                        ohlcv_arr[d_pos[starts], sid, 3] = vals["close"][ends - 1].astype(np.float32)
                        ohlcv_arr[d_pos[starts], sid, 4] = np.add.reduceat(vol, starts).astype(np.float32)

                next_batch = all_batches[b_idx] + batch_symbols
                progress["next_batch"] = next_batch
                tmp_json = Path(str(progress_path) + ".tmp")
                tmp_json.write_text(json.dumps(progress, indent=2))
                os.replace(tmp_json, progress_path)
                done_symbols = min(next_batch, len(symbols))
                if (b_idx + 1) % 5 == 0 or b_idx + 1 == len(all_batches):
                    dt = time.time() - t_start
                    print(f"[build] {done_symbols}/{S} symbols scattered, elapsed {dt/60:.1f} min", flush=True)
        # memmaps closed & flushed by open_many exit: write .idx.tmp and atomically rename .bin.tmp / .idx.tmp
        writer.finalize(
            metadata={
                "source": f"hf://datasets/{REPO_ID}@{revision or 'main'}",
                "time_interval": 1,
                "feature_set": "ohlcv",
                "start": start,
                "end": end,
                "exchanges": exchanges,
                "price_adjustment": "none (official MC-JEPA raw convention)",
                "bars_per_day": 240,
            }
        )

    if ohlcv_arr is not None:
        ohlcv_arr.flush()
        del ohlcv_arr
        assert daily_dir is not None
        Path(daily_dir).mkdir(parents=True, exist_ok=True)
        np.save(os.path.join(daily_dir, "dates.npy"), dates.astype(np.int32))
        np.save(os.path.join(daily_dir, "symbols.npy"), np.asarray(symbols))
        import shutil

        shutil.move(str(ohlcv_mm_path), os.path.join(daily_dir, "ohlcv.npy"))

    if progress_path.exists():
        os.remove(progress_path)
    _report(out_prefix)


def _report(prefix: str) -> None:
    data = MMapIndexedDatasetV4(prefix)
    size = os.path.getsize(f"{prefix}.bin") + os.path.getsize(f"{prefix}.idx")
    print(
        f"{prefix}: {data.num_symbols} symbols, {data.num_timestamps} timestamps, "
        f"{len(data.feature_names)} features, block {data.block_size}, {size / 2**30:.2f} GiB"
    )
    assert data.num_timestamps % 240 == 0, f"timeline length {data.num_timestamps} not a multiple of 240"


if __name__ == "__main__":
    main()
