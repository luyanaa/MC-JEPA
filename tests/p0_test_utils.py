"""Shared synthetic market data builders for stdlib unittest P0 tests (no network, small RAM)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mc_jepa.datasets.v4.indexed_dataset import (
    MMapIndexedDatasetV4Builder,
    OutOfCoreV4Writer,
    make_timestamps,
)
from tools.feature_constants import FEATURES

FEATURE_NAMES = ["open", "high", "low", "close", "volume"]
FEATURE_DTYPES = {f.name: np.dtype(f.dtype) for f in FEATURES}


def canonical_tods() -> np.ndarray:
    out = []
    for a, b in ((9 * 60 + 31, 11 * 60 + 30), (13 * 60 + 1, 15 * 60)):
        for m in range(a, b + 1):
            out.append((m // 60) * 10000 + (m % 60) * 100)
    return np.asarray(out, dtype=np.int64)


def make_synthetic_bars(
    n_days: int = 130,
    n_symbols: int = 6,
    start_date: str = "2019-01-02",
    seed: int = 7,
    with_halts: bool = True,
    with_corp_action: bool = True,
):
    """Return (symbols, dates, tods, per_symbol dict with ts/open/high/low/close/volume) on canonical 240 bars/day."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, periods=n_days).strftime("%Y%m%d").astype(np.int64).to_numpy()
    tods = canonical_tods()
    full_ts = make_timestamps(np.repeat(dates, len(tods)), np.tile(tods, len(dates)))
    t_grid = np.tile(tods, len(dates))  # HHMMSS per full grid slot

    symbols = [f"{600000 + i}.SH" for i in range(n_symbols)]
    per_symbol = {}
    for s, sym in enumerate(symbols):
        # random walk prices, positive volumes with intraday U-shape
        base = 10.0 + s * 3.0
        rets = rng.normal(0, 0.0015, size=len(full_ts))
        close = base * np.exp(np.cumsum(rets))
        open_ = close * (1.0 + rng.normal(0, 0.0004, size=len(full_ts)))
        high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0, 0.0005, size=len(full_ts))))
        low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0, 0.0005, size=len(full_ts))))
        tod_h = t_grid // 10000
        u_shape = 1.0 + 1.5 * ((tod_h < 10) | (tod_h >= 14))
        volume = np.round((5e4 + 5e4 * rng.random(len(full_ts))) * u_shape).astype(np.int64)

        keep = np.ones(len(full_ts), dtype=bool)
        if with_halts and s == 1:
            # suspension: stock 1 misses 8 whole trading days
            day_arr = np.repeat(dates, len(tods))
            halted_days = set(dates[[10, 11, 40, 41, 42, 90, 91, 92]].tolist())
            keep &= np.array([d not in halted_days for d in day_arr])
        elif with_halts and s == 2:
            # scattered missing minutes: stock 2 misses 8% of slots
            keep &= rng.random(len(full_ts)) >= 0.08

        if with_corp_action and s == 3:
            # 50% price halving on day 60 (corporate action without adjustment factor)
            day_idx_grid = np.arange(len(full_ts)) // len(tods)
            close[day_idx_grid >= 60] *= 0.5
            open_[day_idx_grid >= 60] *= 0.5
            high[day_idx_grid >= 60] *= 0.5
            low[day_idx_grid >= 60] *= 0.5

        ts = full_ts[keep]
        per_symbol[sym] = {
            "ts": ts,
            "open": open_[keep].astype(np.float32),
            "high": high[keep].astype(np.float32),
            "low": low[keep].astype(np.float32),
            "close": close[keep].astype(np.float32),
            "volume": volume[keep].astype(np.int32),
        }
    return symbols, dates, tods, per_symbol, full_ts


def write_v3_dataset(prefix: str, symbols: list[str], per_symbol: dict) -> str:
    from mc_jepa.datasets.v3.indexed_dataset import MMapIndexedDatasetV3Builder

    builder = MMapIndexedDatasetV3Builder(prefix, {k: FEATURE_DTYPES[k] for k in FEATURE_NAMES})
    for sym in symbols:
        b = per_symbol[sym]
        builder.add_symbol(
            sym,
            b["ts"],
            {k: b[k] for k in FEATURE_NAMES},
        )
    builder.finalize(metadata={"time_interval": 1})
    return prefix


def write_v4_dataset(prefix: str, symbols: list[str], timeline: np.ndarray, per_symbol: dict, block_size: int = 64, out_of_core: bool = True) -> str:
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    features = {k: FEATURE_DTYPES[k] for k in FEATURE_NAMES}
    sym_to_id = {s: i for i, s in enumerate(symbols)}
    if out_of_core:
        with OutOfCoreV4Writer(prefix, symbols, timeline, features, block_size=block_size) as w:
            cells_all = []
            with w.open_grid("valid") as grid:
                flat = grid.reshape(-1)
                for sym in symbols:
                    b = per_symbol[sym]
                    tids = np.searchsorted(timeline, b["ts"])
                    cells = w.cell_index(tids, np.full(len(tids), sym_to_id[sym], dtype=np.int64))
                    flat[cells] = 1
                    cells_all.append((cells, sym))
            for name in FEATURE_NAMES:
                with w.open_grid(name) as grid:
                    flat = grid.reshape(-1)
                    for cells, sym in cells_all:
                        b = per_symbol[sym]
                        tids = np.searchsorted(timeline, b["ts"])
                        c = w.cell_index(tids, np.full(len(tids), sym_to_id[sym], dtype=np.int64))
                        flat[c] = b[name]
            w.finalize(metadata={"time_interval": 1})
    else:
        b0 = MMapIndexedDatasetV4Builder(prefix, symbols, timeline, block_size=block_size)
        n_cells = b0.num_blocks * len(symbols) * block_size
        valid = np.zeros(b0.grid_shape, dtype=np.uint8)
        for sym in symbols:
            b = per_symbol[sym]
            sid = sym_to_id[sym]
            tids = np.searchsorted(timeline, b["ts"])
            valid.reshape(-1)[b0.cell_index(tids, np.full(len(tids), sid, dtype=np.int64))] = 1
        b0.add_valid(valid)
        for name in FEATURE_NAMES:
            grid = b0.new_grid(features[name])
            for sym in symbols:
                b = per_symbol[sym]
                sid = sym_to_id[sym]
                tids = np.searchsorted(timeline, b["ts"])
                grid.reshape(-1)[b0.cell_index(tids, np.full(len(tids), sid, dtype=np.int64))] = b[name]
            b0.add_feature(name, grid)
        b0.finalize(metadata={"time_interval": 1})
        del n_cells
    return prefix
