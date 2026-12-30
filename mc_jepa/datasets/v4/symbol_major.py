"""Symbol-major contiguous mirror of a v4 grid for fast random panel reads and per-stock jobs.

The canonical v4 layout is ``[K, S, B]`` (block-major): one stock's 1,229-bar window is scattered as ~77 runs of
64 bytes separated by ``S * 16 * 4`` (~346 KB for full A-share), touching thousands of distinct 4 KiB pages per
panel item. With 5,415 stocks on a 12 GiB-RAM VM, random decision times therefore fault ~0.5 s per item.

``SymbolMajorStore`` stores OHLCV as a C-contiguous float32 ``[S, T, F]`` memmap plus a uint8 ``[S, T]`` ``valid``
mask (and ``timeline.npy`` / ``symbols.json``), so one stock's window is a single contiguous 24 KB ``pread`` and a
symbol's entire history is one contiguous slice. Values and eligibility semantics are identical to
``MMapIndexedDatasetV4`` and ``CrossSectionPanelDataset``; only the physical layout differs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np

MIRROR_META_NAME = "mirror_meta.json"


class SymbolMajorStore:
    """Read-only accessor over a symbol-major mirror directory built by ``tools/build_symbol_major_mirror.py``."""

    def __init__(self, directory: str | os.PathLike):
        self.dir = Path(directory)
        meta = json.loads((self.dir / MIRROR_META_NAME).read_text())
        self.num_symbols = int(meta["num_symbols"])
        self.num_timestamps = int(meta["num_timestamps"])
        self.feature_names = list(meta["feature_names"])
        self.symbols = json.loads((self.dir / "symbols.json").read_text())
        self.timeline = np.load(self.dir / "timeline.npy", mmap_mode="r")
        self.ohlcv = np.load(self.dir / "ohlcv.npy", mmap_mode="r")  # [S, T, F] float32
        self.valid_mm = np.load(self.dir / "valid.npy", mmap_mode="r")  # [S, T] uint8
        assert self.ohlcv.shape == (self.num_symbols, self.num_timestamps, len(self.feature_names))
        assert self.valid_mm.shape == (self.num_symbols, self.num_timestamps)
        self._hdr_o = self._header_bytes(self.dir / "ohlcv.npy")
        self._hdr_v = self._header_bytes(self.dir / "valid.npy")
        self._fd = -1
        self._fd_pid = -1
        self._vfd = -1

    def _fds(self) -> tuple[int, int]:
        if self._fd_pid != os.getpid() or self._fd < 0:
            self._fd = os.open(self.dir / "ohlcv.npy", os.O_RDONLY)
            self._vfd = os.open(self.dir / "valid.npy", os.O_RDONLY)
            self._fd_pid = os.getpid()
        return self._fd, self._vfd

    def close(self) -> None:
        for fd in (self._fd, self._vfd):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._fd = self._vfd = self._fd_pid = -1

    @staticmethod
    def _header_bytes(path: Path) -> int:
        import struct

        with open(path, "rb") as f:
            magic = f.read(8)
            assert magic[:6] == b"\x93NUMPY", path
            major = magic[6]
            if major == 1:
                hlen = struct.unpack("<H", f.read(2))[0]
            else:
                hlen = struct.unpack("<I", f.read(4))[0]
            return 8 + (2 if major == 1 else 4) + hlen

    def read_values(self, sids: np.ndarray, t0: int, t1: int) -> np.ndarray:
        """Contiguous per-symbol ``pread`` returning ``[len(sids), t1 - t0, F]`` float32."""
        n = len(sids)
        L = t1 - t0
        F = len(self.feature_names)
        out = np.empty((n, L, F), dtype=np.float32)
        if n == 0:
            return out
        fd, _ = self._fds()
        hdr_o = self._hdr_o
        row_bytes = self.num_timestamps * F * 4
        seg_bytes = L * F * 4
        for i, s in enumerate(sids):
            off = hdr_o + int(s) * row_bytes + t0 * F * 4
            raw = os.pread(fd, seg_bytes, off)
            if len(raw) != seg_bytes:
                raise IOError(f"short pread on ohlcv.npy for symbol {s}: {len(raw)} != {seg_bytes}")
            out[i] = np.frombuffer(raw, dtype=np.float32).reshape(L, F)
        return out

    def read_valid(self, sids: np.ndarray, t0: int, t1: int) -> np.ndarray:
        """Return bool ``[len(sids), t1 - t0]`` via contiguous per-symbol ``pread``."""
        n = len(sids)
        L = t1 - t0
        out = np.empty((n, L), dtype=bool)
        if n == 0:
            return out
        _, vfd = self._fds()
        hdr_v = self._hdr_v
        row_bytes = self.num_timestamps
        for i, s in enumerate(sids):
            raw = os.pread(vfd, L, hdr_v + int(s) * row_bytes + t0)
            out[i] = np.frombuffer(raw, dtype=np.uint8) != 0
        return out

    def read_panel(
        self,
        time_id: int,
        symbol_ids: np.ndarray,
        lookback: int,
        lookahead: int = 0,
        feature_indices: Sequence[int] | None = None,
        span_ratio: float = 1.0,
    ) -> np.ndarray:
        """Same values as ``MMapIndexedDatasetV4.read_panel`` for given symbol ids, shape ``[N, L, len(fi)]``."""
        back, ahead = int(np.ceil(lookback * span_ratio)), int(np.ceil(lookahead * span_ratio))
        t0, t1 = time_id - back + 1, time_id + ahead + 1
        L = lookback + lookahead
        n = len(symbol_ids)
        fi = list(range(len(self.feature_names))) if feature_indices is None else list(feature_indices)
        values = np.empty((n, L, len(fi)), dtype=np.float32)
        if n == 0:
            return values
        full = self.read_values(symbol_ids, t0, t1)
        if (back, ahead) != (lookback, lookahead):
            valid = self.read_valid(symbol_ids, t0, t1)
            past, future = valid[:, :back], valid[:, back:]
            past_rank = np.cumsum(past[:, ::-1], axis=1)[:, ::-1]
            select = np.concatenate(
                [past & (past_rank <= lookback), future & (np.cumsum(future, axis=1) <= lookahead)], axis=1
            )
            values[:] = full[select].reshape(n, L, full.shape[2])[:, :, fi]
            return values
        return full if fi == list(range(len(self.feature_names))) else full[:, :, fi]

    def compute_eligibility_table(
        self,
        anchors: np.ndarray,
        lookback: int,
        lookahead: int = 0,
        symbol_mask: np.ndarray | None = None,
        span_ratio: float = 1.0,
        chunk_symbols: int = 256,
    ) -> np.ndarray:
        """Boolean table ``[len(anchors), S]`` matching ``MMapIndexedDatasetV4.eligible_symbols`` per anchor.

        Reads ``valid.npy`` in symbol-contiguous chunks (sequential memcpy per row) and computes rolling bar
        counts via cumsum per chunk. Returns a C-contiguous bool matrix safe to share read-only across forked
        DataLoader workers via copy-on-write (~236 MB for full A-share train split).
        """
        anchors = np.asarray(anchors, dtype=np.int64)
        back, ahead = int(np.ceil(lookback * span_ratio)), int(np.ceil(lookahead * span_ratio))
        S, T = self.num_symbols, self.num_timestamps
        out = np.zeros((len(anchors), S), dtype=bool)
        if len(anchors) == 0:
            return out
        sm = np.ones(S, dtype=bool) if symbol_mask is None else np.asarray(symbol_mask, dtype=bool)
        lo = int(anchors.min()) - back + 1
        hi = int(anchors.max()) + ahead + 1
        if lo < 0 or hi > T:
            # handle out-of-range anchors (they get False, just like eligible_symbols returns empty)
            valid_mask = (anchors - back + 1 >= 0) & (anchors + ahead + 1 <= T)
            if not valid_mask.any():
                return out
            valid_idx = np.flatnonzero(valid_mask)
            sub_table = self.compute_eligibility_table(
                anchors[valid_idx], lookback, lookahead, symbol_mask, span_ratio, chunk_symbols
            )
            out[valid_idx] = sub_table
            return out
        rel = anchors - lo  # anchor position inside block (column lo corresponds to global index lo)
        vmm = self.valid_mm  # [S, T] uint8 contiguous rows
        for s0 in range(0, S, chunk_symbols):
            s1 = min(s0 + chunk_symbols, S)
            block = np.asarray(vmm[s0:s1, lo:hi])  # contiguous slice per row
            Lw = block.shape[1]
            cs = np.zeros((s1 - s0, Lw + 1), dtype=np.int32)
            np.cumsum(block, axis=1, out=cs[:, 1:])
            # window of length back ending at anchor (index rel inclusive): cs[rel+1] - cs[rel+1-back]
            past_cnt = cs[:, rel + 1] - cs[:, rel + 1 - back]
            fut_cnt = cs[:, rel + ahead + 1] - cs[:, rel + 1]
            ok = (block[:, rel] != 0) & (past_cnt >= lookback) & (fut_cnt >= lookahead) & sm[s0:s1, None]
            out[:, s0:s1] = ok.T
        return out
