"""Convert the by-symbol 1-min OHLCV parquet chunks into one v4 dataset (mc_jepa/datasets/v4/indexed_dataset.py).

Each ``chunk_*.parquet`` holds whole symbols, rows grouped by ``stock_symbol`` and sorted by
(``date_int``, ``time_int``) within a symbol. Each feature is stored with its dtype from
tools/feature_constants.py. ``--feature-set`` keeps a subset from the same file and ``--start``/``--end``
keep an inclusive ``date_int`` range (by default ALL dates, 2015-2025 included, are kept).

v4 grids are dense in time x symbol. The grids are written out of core via ``OutOfCoreV4Writer``: a sparse
``{prefix}.bin.tmp`` file is pre-sized on disk and mapped one grid at a time, scattering small row batches
(``--batch-rows``) directly to disk. Peak Python RSS stays around one parquet chunk's metadata rather than a
13 GiB RAM grid per feature, so the full A-share market builds inside a 12.7 GiB Colab runtime.

    PYTHONPATH=. python tools/mmap/process_mmap_v4_dataset.py \
        --src-dir <by-symbol parquet dir> \
        --out-prefix <output prefix> \
        --feature-set ohlcv --start 20150101
"""

import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click
import numpy as np
import polars as pl
from tqdm import tqdm

from mc_jepa.datasets.v4.indexed_dataset import (
    MMapIndexedDatasetV4,
    OutOfCoreV4Writer,
    cast_checked,
    make_timestamps,
)
from tools.feature_constants import FEATURE_SUBSETS, FEATURES

SYMBOL_COLUMN = "stock_symbol"
TIME_COLUMNS = ["date_int", "time_int"]
FEATURE_DTYPES = {f.name: np.dtype(f.dtype) for f in FEATURES}


def _chunk_files(src_dir: str) -> list[str]:
    files = list(Path(src_dir).glob("chunk_*.parquet"))
    assert files, f"no chunk_*.parquet under {src_dir}"
    return [str(f) for f in sorted(files, key=lambda f: int(f.stem.removeprefix("chunk_")))]


def _feature_dtypes(feature_set: str) -> dict[str, np.dtype]:
    """Feature -> storage dtype, as defined in tools/feature_constants.py."""
    names = FEATURE_SUBSETS[feature_set]
    missing = [name for name in names if name not in FEATURE_DTYPES]
    if missing:
        raise ValueError(f"no dtype defined in tools/feature_constants.py for {missing}")
    return {name: FEATURE_DTYPES[name] for name in names}


def _read_chunk(file: str, columns: list[str], start: int | None, end: int | None) -> pl.DataFrame:
    # stock_symbol and time_int are always read because _chunk_sids_and_ts derives sids and timestamps from them
    cols = list(dict.fromkeys([SYMBOL_COLUMN, *TIME_COLUMNS, *columns]))
    df = pl.read_parquet(file, columns=cols)
    if start is not None:
        df = df.filter(pl.col("date_int") >= start)
    if end is not None:
        df = df.filter(pl.col("date_int") <= end)
    return df


def _iter_chunks(files: list[str], read: Callable[[str], pl.DataFrame], desc: str) -> Iterator[pl.DataFrame]:
    """Yield ``read(file)`` per file, reading the next file while the caller processes the current one."""
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(read, files[0])
        for i in tqdm(range(len(files)), desc=desc):
            df = future.result()
            if i + 1 < len(files):
                future = pool.submit(read, files[i + 1])
            yield df


def _run_lengths(syms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-numpy run-length starts and lengths (avoids polars rle struct field renames across versions)."""
    if len(syms) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, syms[1:] != syms[:-1]])
    lengths = np.diff(np.r_[starts, len(syms)])
    return starts, lengths


def _chunk_sids_and_ts(df: pl.DataFrame, expected_offset: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-row global symbol ids (int32) and timestamps (int64), with chunk layout checks."""
    syms = df[SYMBOL_COLUMN].to_numpy()
    starts, lengths = _run_lengths(syms)
    n_runs = len(starts)
    if len(np.unique(syms)) != n_runs:
        raise ValueError("rows of a symbol must be contiguous within a chunk")
    sids = np.repeat(np.arange(n_runs, dtype=np.int32) + expected_offset, lengths)
    ts = make_timestamps(df["date_int"].to_numpy(), df["time_int"].to_numpy())
    same_symbol = sids[1:] == sids[:-1]
    if np.any(np.diff(ts)[same_symbol] <= 0):
        raise ValueError("timestamps must be strictly increasing within a symbol")
    return sids, ts, n_runs


def _scan_bars(files: list[str], start: int | None, end: int | None) -> tuple[list[str], np.ndarray]:
    """First pass: symbol names and sorted unique timeline. Per-bar arrays are freed per chunk."""
    symbols: list[str] = []
    uniques: list[np.ndarray] = []
    read = lambda f: _read_chunk(f, [SYMBOL_COLUMN, *TIME_COLUMNS], start, end)  # noqa: E731
    for df in _iter_chunks(files, read, "scan"):
        sids, ts, n_runs = _chunk_sids_and_ts(df, len(symbols))
        del sids
        syms = df[SYMBOL_COLUMN].to_numpy()
        starts, _ = _run_lengths(syms)
        symbols.extend(syms[starts].tolist())
        del syms, starts
        if len(ts):
            uniques.append(np.unique(ts))
        del df, ts
    if len(set(symbols)) != len(symbols):
        raise ValueError("a symbol appears in more than one chunk")
    if not uniques:
        raise ValueError(f"no bars in date_int range [{start}, {end}]")
    timeline = np.unique(np.concatenate(uniques))
    return symbols, timeline


def _scatter_feature(
    writer: OutOfCoreV4Writer,
    files: list[str],
    name: str,
    start: int | None,
    end: int | None,
    batch_rows: int,
) -> None:
    dtype = np.dtype(FEATURE_DTYPES[name])
    with writer.open_grid(name) as grid:
        flat = grid.reshape(-1)
        offset = 0
        read = lambda f: _read_chunk(f, [name], start, end)  # noqa: E731
        for df in _iter_chunks(files, read, f"scatter {name}"):
            sids, ts, n_runs = _chunk_sids_and_ts(df, offset)
            vals = df[name].to_numpy()
            del df
            tids_all = np.searchsorted(writer.timeline, ts)  # exact timestamps are in the union timeline
            for a in range(0, len(ts), batch_rows):
                b = min(a + batch_rows, len(ts))
                cells = writer.cell_index(tids_all[a:b], sids[a:b])
                flat[cells] = cast_checked(name, vals[a:b], dtype)
            offset += n_runs
            del sids, ts, vals, tids_all


@click.command()
@click.option("--src-dir", required=True)
@click.option("--out-prefix", required=True)
@click.option("--time-interval", default=1, type=int, help="bar length in minutes, stored as metadata")
@click.option("--feature-set", default="ohlcv", type=click.Choice(list(FEATURE_SUBSETS)), help="features to keep")
@click.option("--start", default=None, type=int, help="first date_int (YYYYMMDD) to keep, inclusive")
@click.option("--end", default=None, type=int, help="last date_int (YYYYMMDD) to keep, inclusive (default: all dates)")
@click.option("--block-size", default=64, type=int, help="timestamps per storage block")
@click.option("--batch-rows", default=5_000_000, type=int, help="rows per scatter batch (caps peak RAM)")
@click.option("--max-memory-gb", default=None, type=float, help="deprecated: kept for CLI compatibility (out-of-core now)")
def main(
    src_dir: str,
    out_prefix: str,
    time_interval: int,
    feature_set: str,
    start: int | None,
    end: int | None,
    block_size: int,
    batch_rows: int,
    max_memory_gb: float | None,
):
    """Convert by-symbol 1-min OHLCV parquet chunks into an out-of-core v4 dataset."""
    del max_memory_gb
    src_dir, out_prefix = os.path.expanduser(src_dir), os.path.expanduser(out_prefix)
    if MMapIndexedDatasetV4.exists(out_prefix):
        print(f"{out_prefix} already exists, skipping")
        return
    files = _chunk_files(src_dir)
    features = _feature_dtypes(feature_set)
    print(f"{len(files)} chunks, {len(features)} features ({feature_set}), date_int in [{start}, {end}]")

    symbols, timeline = _scan_bars(files, start, end)
    print(f"{len(symbols)} symbols, {len(timeline)} timestamps ({timeline[0]} .. {timeline[-1]}), end={end}")

    with OutOfCoreV4Writer(out_prefix, symbols, timeline, features, block_size) as writer:
        with writer.open_grid("valid") as grid:
            flat = grid.reshape(-1)
            offset = 0
            read = lambda f: _read_chunk(f, [], start, end)  # noqa: E731
            for df in _iter_chunks(files, read, "valid"):
                sids, ts, n_runs = _chunk_sids_and_ts(df, offset)
                tids_all = np.searchsorted(timeline, ts)
                for a in range(0, len(ts), batch_rows):
                    b = min(a + batch_rows, len(ts))
                    flat[writer.cell_index(tids_all[a:b], sids[a:b])] = 1
                offset += n_runs
                del df, sids, ts, tids_all
        for name in features:
            _scatter_feature(writer, files, name, start, end, batch_rows)
        writer.finalize(
            metadata={
                "source": src_dir,
                "time_interval": time_interval,
                "feature_set": feature_set,
                "start": start,
                "end": end,
            }
        )
    _report(out_prefix)


def _report(prefix: str) -> None:
    data = MMapIndexedDatasetV4(prefix)
    size = os.path.getsize(f"{prefix}.bin") + os.path.getsize(f"{prefix}.idx")
    print(
        f"{prefix}: {data.num_symbols} symbols, {data.num_timestamps} timestamps, "
        f"{len(data.feature_names)} features, block {data.block_size}, {size / 2**30:.2f} GiB"
    )


if __name__ == "__main__":
    main()
