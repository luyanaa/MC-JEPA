"""Per-stock windows of the v3 ``StockSeriesDataset``, read from a v4 time-major dataset one decision time at a time.

Each item is one decision time with every stock that has a bar there and at least ``lookback`` bars before it (its
own last ``lookback`` bars, however far back they reach). This is the v3 window rule, where a window is the stock's
last ``lookback`` rows with no check for gaps, so a v4 copy of the same bars gives the same (stock, time) rows.
Stocks whose bars fit in ``span_ratio`` x ``lookback`` timestamps are read as one panel (whole blocks); the few left
(halts, suspensions) are read over up to ``max_span`` timestamps, and dropped if they still miss bars.
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from mc_jepa.datasets.daily import DailyBars
from mc_jepa.datasets.fund import FundFeatures
from mc_jepa.datasets.v4.indexed_dataset import MMapIndexedDatasetV4


class CrossSectionSeriesDataset(Dataset):
    """Items are decision times; ``collate_fn`` stacks their windows like ``series_collate_fn`` (one-stock panels).

    An item holds ``symbol_id`` [N], ``timestamp`` [N], ``context`` [N, lookback, F] and, with ``normalize``,
    ``mean`` / ``std`` [N, F] (context statistics, as in v3), plus ``daily`` with ``daily_lookback``.
    """

    def __init__(
        self,
        data_prefix: str,
        features: Sequence[str],
        lookback: int,
        times_of_day: Sequence[int] | None = None,
        start_timestamp: int | None = None,
        end_timestamp: int | None = None,
        span_ratio: float = 2.0,
        max_span: int = 30_000,
        normalize: bool = True,
        daily_dir: str | None = None,
        daily_lookback: int = 0,
        daily_feature_set: str = "features-1",
        fund_path: str | None = None,
        fund_columns: Sequence[str] | None = None,
    ):
        self.data = MMapIndexedDatasetV4(data_prefix)
        self.features = list(features)
        missing = [f for f in self.features if f not in self.data.feature_dtypes]
        if missing:
            raise KeyError(f"features {missing} not in {data_prefix}")
        self.lookback = lookback
        self.span_ratio = span_ratio
        self.max_span = max_span
        self.normalize = normalize
        self.daily = None
        if daily_lookback > 0:
            assert daily_dir is not None, "daily_lookback needs daily_dir"
            self.daily = DailyBars(daily_dir, self.data.symbols, daily_lookback, daily_feature_set)
        self.fund = None
        if fund_path is not None:
            self.fund = FundFeatures(fund_path, self.data.symbols, fund_columns)
        timeline = self.data.timeline
        time_mask = np.ones(len(timeline), dtype=bool)
        if times_of_day is not None:
            time_mask &= np.isin(timeline % 1_000_000, list(times_of_day))
        if start_timestamp is not None:
            time_mask &= timeline >= start_timestamp
        if end_timestamp is not None:
            time_mask &= timeline < end_timestamp
        self.time_ids = np.flatnonzero(time_mask)
        self.time_ids = self.time_ids[self.time_ids >= lookback - 1]

    def __len__(self) -> int:
        return len(self.time_ids)

    def _read_wide(self, time_id: int, symbol_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Last ``lookback`` bars of a few symbols over up to ``max_span`` timestamps; those with fewer are dropped."""
        t0 = max(0, time_id + 1 - self.max_span)
        valid = self.data.valid(t0, time_id + 1, symbol_ids)
        rank = np.cumsum(valid[:, ::-1], axis=1)[:, ::-1]  # bars from here to t, inclusive
        keep = rank[:, 0] >= self.lookback
        n_keep = int(keep.sum())
        if n_keep == 0:
            return symbol_ids[keep], np.empty((0, self.lookback, len(self.features)), dtype=np.float32)
        select = valid[keep] & (rank[keep] <= self.lookback)
        values = np.empty((n_keep, self.lookback, len(self.features)), dtype=np.float32)
        for j, name in enumerate(self.features):
            grid = self.data.grid(name, t0, time_id + 1, symbol_ids[keep])
            values[:, :, j] = grid[select].reshape(n_keep, self.lookback)
        return symbol_ids[keep], values

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        time_id = int(self.time_ids[idx])
        data = self.data
        symbol_ids = data.eligible_symbols(time_id, self.lookback, 0, span_ratio=self.span_ratio)
        values = data.read_panel(time_id, symbol_ids, self.lookback, 0, self.features, self.span_ratio).values
        at_t = np.flatnonzero(data.valid(time_id, time_id + 1)[:, 0])
        rest = np.setdiff1d(at_t, symbol_ids)  # a bar at t but fewer than lookback in the span
        if len(rest):
            rest, rest_values = self._read_wide(time_id, rest)
            symbol_ids = np.concatenate([symbol_ids, rest])
            values = np.concatenate([values, rest_values])
            order = np.argsort(symbol_ids)
            symbol_ids, values = symbol_ids[order], values[order]
        timestamp = int(data.timeline[time_id])
        item = {
            "symbol_id": torch.from_numpy(symbol_ids),
            "timestamp": torch.full((len(symbol_ids),), timestamp, dtype=torch.long),
        }
        if self.daily is not None:
            item["daily"] = torch.from_numpy(self.daily(symbol_ids, timestamp // 1_000_000))
        if self.fund is not None:
            item["fund"] = torch.from_numpy(self.fund(symbol_ids, timestamp // 1_000_000))
        if self.normalize:
            mean = values.mean(axis=1, keepdims=True)
            std = values.std(axis=1, keepdims=True) + 1e-5
            values = (values - mean) / std
            item.update(mean=torch.from_numpy(mean[:, 0]), std=torch.from_numpy(std[:, 0]))
        item["context"] = torch.from_numpy(np.ascontiguousarray(values))
        return item

    @staticmethod
    def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Concatenate decision times into one-stock panels: context [N, 1, lookback, F], symbol_mask [N, 1]."""
        cat = {k: torch.cat([item[k] for item in batch]) for k in batch[0]}
        out = {"timestamp": cat.pop("timestamp"), "symbol_ids": cat.pop("symbol_id")[:, None]}
        out.update({k: v[:, None] for k, v in cat.items()})
        out["symbol_mask"] = torch.ones(len(out["timestamp"]), 1, dtype=torch.bool)
        return out


class StockSeriesDatasetV4(Dataset):
    """``StockSeriesDataset`` (v3 row-window semantics) read from a v4 time-major dataset.

    Each item is one ``(stock, decision timestamp)`` window: the stock's own last ``lookback`` bars up to and
    including the anchor bar and its next ``lookahead`` bars, skipping market timestamps where the stock has no
    bar (halts / suspensions). Used by ``data.format: series`` runs when only a v4 mmap is available.
    """

    def __init__(
        self,
        data_prefix: str,
        features: Sequence[str],
        lookback: int,
        lookahead: int = 0,
        times_of_day: Sequence[int] | None = None,
        start_timestamp: int | None = None,
        end_timestamp: int | None = None,
        symbols: Sequence[str] | None = None,
        num_samples: int | None = None,
        seed: int = 0,
        normalize: bool = True,
        warmup: bool = False,
        daily_dir: str | None = None,
        daily_lookback: int = 0,
        daily_feature_set: str = "features-1",
        fund_path: str | None = None,
        fund_columns: Sequence[str] | None = None,
        max_span: int = 30_000,
    ):
        self.data = MMapIndexedDatasetV4(data_prefix, warmup=warmup)
        self.features = list(features)
        missing = [f for f in self.features if f not in self.data.feature_dtypes]
        if missing:
            raise KeyError(f"features {missing} not in {data_prefix}")
        self.lookback = lookback
        self.lookahead = lookahead
        self.normalize = normalize
        self.max_span = max_span
        self.daily = None
        if daily_lookback > 0:
            assert daily_dir is not None, "daily_lookback needs daily_dir"
            self.daily = DailyBars(daily_dir, self.data.symbols, daily_lookback, daily_feature_set)
        self.fund = None
        if fund_path is not None:
            self.fund = FundFeatures(fund_path, self.data.symbols, fund_columns)

        timeline = self.data.timeline
        time_mask = np.ones(len(timeline), dtype=bool)
        if times_of_day is not None:
            time_mask &= np.isin(timeline % 1_000_000, list(times_of_day))
        if start_timestamp is not None:
            time_mask &= timeline >= start_timestamp
        if end_timestamp is not None:
            time_mask &= timeline < end_timestamp

        if symbols is None:
            sids = np.arange(self.data.num_symbols, dtype=np.int64)
        else:
            keep_sym = np.isin(np.asarray(self.data.symbols), list(symbols))
            sids = np.flatnonzero(keep_sym).astype(np.int64)

        chunk_keys = []
        # scan validity 64 symbols at a time so RAM stays bounded; pack (symbol_id, time_id) into one int64
        # per anchor ((sid << 32) | time_id) so the full A-share index is ~2.5 GB (same as v3's anchor_rows) and
        # sorts in place with no lexsort temporary arrays or second array.
        for s0 in range(0, len(sids), 64):
            chunk_sids = sids[s0 : s0 + 64]
            valid = self.data.valid(0, self.data.num_timestamps, chunk_sids)  # [len(chunk_sids), T]
            for row, sid in zip(valid, chunk_sids):
                tids = np.flatnonzero(row)
                if len(tids) < lookback + lookahead:
                    continue
                lo, hi = lookback - 1, len(tids) - lookahead  # positions in tids of eligible anchors
                anchor_t = tids[lo:hi]
                anchor_t = anchor_t[time_mask[anchor_t]]
                chunk_keys.append((np.int64(sid) << np.int64(32)) | anchor_t.astype(np.int64))
            del valid
        if chunk_keys:
            keys = np.sort(np.concatenate(chunk_keys))  # (symbol, time) order like v3 row indices
        else:
            keys = np.empty(0, dtype=np.int64)
        if num_samples is not None and num_samples < len(keys):
            pick = np.random.default_rng(seed).choice(len(keys), num_samples, replace=False)
            keys = np.sort(keys[pick])
        self.anchor_keys = keys

    def __len__(self) -> int:
        return len(self.anchor_keys)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        key = int(self.anchor_keys[idx])
        sid, time_id = key >> 32, key & 0xFFFFFFFF
        data = self.data
        need = self.lookback + self.lookahead
        # expand the timeline window around the anchor until enough of the stock's bars are inside it
        span = need + 64
        while True:
            t0 = max(0, time_id - span // 2)
            t1 = min(data.num_timestamps, time_id + span // 2 + 1)
            valid = data.valid(t0, t1, np.array([sid], dtype=np.int64))[0]
            positions = np.flatnonzero(valid)
            center = int(np.searchsorted(t0 + positions, time_id))
            if center < len(positions) and t0 + positions[center] == time_id and center >= self.lookback - 1 and len(positions) - center - 1 >= self.lookahead:
                break
            if (t0 == 0 and t1 == data.num_timestamps) or span >= self.max_span:
                raise IndexError(f"insufficient bars for anchor time_id={time_id}, symbol={sid}")
            span *= 2
        sel_tids = t0 + positions[center - self.lookback + 1 : center + self.lookahead + 1]
        ta, tb = int(sel_tids[0]), int(sel_tids[-1]) + 1
        local = sel_tids - ta
        values = np.empty((need, len(self.features)), dtype=np.float32)
        for j, name in enumerate(self.features):
            grid = data.grid(name, ta, tb, np.array([sid], dtype=np.int64))[0]
            values[:, j] = grid[local]
        context = values[: self.lookback]
        item: dict[str, torch.Tensor] = {
            "symbol_id": torch.tensor(sid, dtype=torch.long),
            "timestamp": torch.tensor(int(data.timeline[time_id]), dtype=torch.long),
        }
        if self.daily is not None:
            item["daily"] = torch.from_numpy(self.daily(np.array([sid]), int(data.timeline[time_id]) // 1_000_000)[0])
        if self.fund is not None:
            item["fund"] = torch.from_numpy(self.fund(np.array([sid]), int(data.timeline[time_id]) // 1_000_000)[0])
        if self.normalize:
            mean = context.mean(axis=0, keepdims=True)
            std = context.std(axis=0, keepdims=True) + 1e-5
            values = (values - mean) / std
            item["mean"] = torch.from_numpy(mean[0])
            item["std"] = torch.from_numpy(std[0])
        item["context"] = torch.from_numpy(np.ascontiguousarray(values[: self.lookback]))
        if self.lookahead > 0:
            item["future"] = torch.from_numpy(np.ascontiguousarray(values[self.lookback :]))
        return item
