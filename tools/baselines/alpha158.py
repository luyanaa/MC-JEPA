"""Qlib's Alpha158 factors on daily bars aggregated from the v3 1-min data.

Follows ``qlib.contrib.data.loader.Alpha158DL`` with its default config: 9 K-bar features, OPEN0 / HIGH0 / LOW0 /
VWAP0, and 29 rolling operators over 5 / 10 / 20 / 30 / 60 trading days (158 in all). Rolling windows take the
available history (qlib's ``min_periods=1``). Differences from qlib:

- prices are not adjusted for corporate actions (the 1-min data has no adjustment factor), so a split or bonus
  issue shows up as a jump in the windows that span it;
- VWAP is the volume-weighted mean of the day's 1-min closes (there is no amount column);
- the day's bar is the 09:30-15:00 session, so day t's features use exactly the data up to the 15:00 decision time;
- ``history`` (optional) limits day t's features to its last ``history`` trading days, e.g. 4 for the 960-bar
  encoder window: rolling windows shrink to it, and a change from the day before is dropped where that day is out.

``normalize`` is qlib's default ``RobustZScoreNorm(clip_outlier=True)`` + ``Fillna``: per-feature median and MAD
over the fit rows, clipped to +-3, missing values set to 0.
"""

import os
import shutil
import tempfile
import warnings
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from tqdm import tqdm

from mc_jepa.datasets.v3.indexed_dataset import MMapIndexedDatasetV3

WINDOWS = (5, 10, 20, 30, 60)
ROLLING = (
    "ROC", "MA", "STD", "BETA", "RSQR", "RESI", "MAX", "MIN", "QTLU", "QTLD", "RANK", "RSV", "IMAX", "IMIN", "IMXD",
    "CORR", "CORD", "CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD", "VMA", "VSTD", "WVMA", "VSUMP", "VSUMN", "VSUMD",
)  # fmt: skip
NAMES = [
    "KMID",
    "KLEN",
    "KMID2",
    "KUP",
    "KUP2",
    "KLOW",
    "KLOW2",
    "KSFT",
    "KSFT2",
    "OPEN0",
    "HIGH0",
    "LOW0",
    "VWAP0",
] + [f"{op}{d}" for op in ROLLING for d in WINDOWS]
EPS = 1e-12

_data: MMapIndexedDatasetV3 | None = None


def daily_bars(data: MMapIndexedDatasetV3, s: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Dates and daily open / high / low / close / volume / vwap of symbol ``s``; non-positive prices are NaN."""
    a, b = data.symbol_range(s)
    bars = data.read(a, b, ["open", "high", "low", "close", "volume"], dtype=np.float64)
    date = data.timeline[np.asarray(data.time_ids[a:b])] // 1_000_000
    return bars_from_1min(date, bars)


def bars_from_1min(date: np.ndarray, bars: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Daily bars from per-bar ``date`` (YYYYMMDD) and ``bars`` [N, 5] (open, high, low, close, volume)."""
    price = np.where(bars[:, :4] > 0, bars[:, :4], np.nan)
    volume = bars[:, 4]
    starts = np.flatnonzero(np.r_[True, date[1:] != date[:-1]])
    ends = np.r_[starts[1:], len(date)]
    traded = np.where(np.isfinite(price[:, 3]), volume, 0.0)
    day_volume = np.add.reduceat(volume, starts)
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = np.add.reduceat(np.nan_to_num(price[:, 3]) * traded, starts) / np.add.reduceat(traded, starts)
    bars = {
        "open": price[starts, 0],
        "high": np.fmax.reduceat(price[:, 1], starts),
        "low": np.fmin.reduceat(price[:, 2], starts),
        "close": price[ends - 1, 3],
        "volume": day_volume,
    }
    bars["vwap"] = np.where(np.isfinite(vwap), vwap, bars["close"])
    return date[starts].astype(np.int32), bars


def _win(x: np.ndarray, d: int, drop_first: bool = False) -> np.ndarray:
    """[T, d] trailing windows of x, NaN before the series starts (and at the oldest position with ``drop_first``)."""
    w = sliding_window_view(np.r_[np.full(d - 1, np.nan), x], d)
    return np.c_[np.full(len(w), np.nan), w[:, 1:]] if drop_first else w


def _ref(x: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(x))
    return np.r_[np.full(k, np.nan), x[: len(x) - k]]


def _std(w: np.ndarray) -> np.ndarray:
    return np.nanstd(w, axis=1, ddof=1)


def _sum(w: np.ndarray) -> np.ndarray:
    """Window sum, NaN when the window has no value (pandas' ``rolling(min_periods=1).sum``)."""
    return np.where(np.isfinite(w).any(axis=1), np.nansum(w, axis=1), np.nan)


def _corr(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
    """Per-row Pearson correlation over the positions where both windows are finite."""
    ok = np.isfinite(wx) & np.isfinite(wy)
    n = ok.sum(axis=1)
    x, y = np.where(ok, wx, 0.0), np.where(ok, wy, 0.0)
    mx, my = x.sum(axis=1) / n, y.sum(axis=1) / n
    dx, dy = np.where(ok, x - mx[:, None], 0.0), np.where(ok, y - my[:, None], 0.0)
    return np.where(n >= 2, (dx * dy).sum(axis=1) / np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1)), np.nan)


def _regress(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slope, R^2 and last-point residual of the window values on their position."""
    ok = np.isfinite(w)
    n = ok.sum(axis=1)
    p = np.broadcast_to(np.arange(w.shape[1], dtype=np.float64), w.shape)
    y = np.where(ok, w, 0.0)
    mp, my = np.where(ok, p, 0.0).sum(axis=1) / n, y.sum(axis=1) / n
    dp, dy = np.where(ok, p - mp[:, None], 0.0), np.where(ok, y - my[:, None], 0.0)
    sxx, sxy, syy = (dp * dp).sum(axis=1), (dp * dy).sum(axis=1), (dy * dy).sum(axis=1)
    slope = np.where(n >= 2, sxy / sxx, np.nan)
    rsqr = np.where(n >= 2, sxy * sxy / (sxx * syy), np.nan)
    resi = w[:, -1] - (my + slope * (w.shape[1] - 1 - mp))
    return slope, rsqr, resi


def _idx(w: np.ndarray, fill: float, arg) -> np.ndarray:
    """1-based position of the window max / min counted from the first available day, as qlib's IdxMax / IdxMin."""
    ok = np.isfinite(w)
    pad = (~ok).cumprod(axis=1).sum(axis=1)  # leading NaNs (history shorter than the window)
    return np.where(ok.any(axis=1), arg(np.where(ok, w, fill), axis=1) - pad + 1.0, np.nan)


def features(bars: dict[str, np.ndarray], history: int | None = None) -> np.ndarray:
    """[T, 158] Alpha158 of one stock's daily bars, columns in ``NAMES`` order; each row sees ``history`` days."""
    o, h, low, c, v, vwap = (bars[k] for k in ("open", "high", "low", "close", "volume", "vwap"))
    hl = h - low + EPS
    out = [
        (c - o) / o,
        (h - low) / o,
        (c - o) / hl,
        (h - np.fmax(o, c)) / o,
        (h - np.fmax(o, c)) / hl,
        (np.fmin(o, c) - low) / o,
        (np.fmin(o, c) - low) / hl,
        (2 * c - h - low) / o,
        (2 * c - h - low) / hl,
        o / c,
        h / c,
        low / c,
        vwap / c,
    ]
    c1, v1 = _ref(c, 1), _ref(v, 1)
    up, down, move = np.fmax(c - c1, 0), np.fmax(c1 - c, 0), np.abs(c - c1)
    vup, vdown, vmove = np.fmax(v - v1, 0), np.fmax(v1 - v, 0), np.abs(v - v1)
    log_v1 = np.log(v + 1)
    log_dv = np.log(v / v1 + 1)
    wv = np.abs(c / c1 - 1) * v
    has_prev = np.isfinite(c1) & np.isfinite(c)
    gt, lt = np.where(has_prev, c > c1, np.nan), np.where(has_prev, c < c1, np.nan)
    by_op = {op: [] for op in ROLLING}
    for d in WINDOWS:
        e = d if history is None else min(d, history)
        # windows of a day-over-day change; at full history the oldest day's change needs the day before it
        dwin = partial(_win, d=e, drop_first=e == history)

        wc, wh, wl = _win(c, e), _win(h, e), _win(low, e)
        hi, lo = np.nanmax(wh, axis=1), np.nanmin(wl, axis=1)
        slope, rsqr, resi = _regress(wc)
        n = np.isfinite(wc).sum(axis=1)
        rank = ((wc < c[:, None]).sum(axis=1) + (wc <= c[:, None]).sum(axis=1) + 1) / (2 * n)
        imax, imin = _idx(wh, -np.inf, np.argmax), _idx(wl, np.inf, np.argmin)
        cntp, cntn = np.nanmean(dwin(gt), axis=1), np.nanmean(dwin(lt), axis=1)
        sump, sumn = _sum(dwin(up)), _sum(dwin(down))
        summ = _sum(dwin(move)) + EPS
        vsump, vsumn = _sum(dwin(vup)), _sum(dwin(vdown))
        vsumm = _sum(dwin(vmove)) + EPS
        wwv = dwin(wv)
        values = {
            "ROC": _ref(c, d) / c if history is None or d < history else np.full_like(c, np.nan),
            "MA": np.nanmean(wc, axis=1) / c,
            "STD": _std(wc) / c,
            "BETA": slope / c,
            "RSQR": rsqr,
            "RESI": resi / c,
            "MAX": hi / c,
            "MIN": lo / c,
            "QTLU": np.nanquantile(wc, 0.8, axis=1) / c,
            "QTLD": np.nanquantile(wc, 0.2, axis=1) / c,
            "RANK": np.where(np.isfinite(c), rank, np.nan),
            "RSV": (c - lo) / (hi - lo + EPS),
            "IMAX": imax / d,
            "IMIN": imin / d,
            "IMXD": (imax - imin) / d,
            "CORR": _corr(wc, _win(log_v1, e)),
            "CORD": _corr(dwin(c / c1), dwin(log_dv)),
            "CNTP": cntp,
            "CNTN": cntn,
            "CNTD": cntp - cntn,
            "SUMP": sump / summ,
            "SUMN": sumn / summ,
            "SUMD": (sump - sumn) / summ,
            "VMA": np.nanmean(_win(v, e), axis=1) / (v + EPS),
            "VSTD": _std(_win(v, e)) / (v + EPS),
            "WVMA": _std(wwv) / (np.nanmean(wwv, axis=1) + EPS),
            "VSUMP": vsump / vsumm,
            "VSUMN": vsumn / vsumm,
            "VSUMD": (vsump - vsumn) / vsumm,
        }
        for op in ROLLING:
            by_op[op].append(values[op])
    out += [x for op in ROLLING for x in by_op[op]]
    x = np.stack(out, axis=1)
    return np.where(np.isfinite(x), x, np.nan).astype(np.float32)


def _symbol(args: tuple[int, int, int, int | None]) -> tuple[int, np.ndarray, np.ndarray]:
    s, start, end, history = args
    date, bars = daily_bars(_data, s)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
        x = features(bars, history)
    keep = (date >= start) & (date < end)
    return s, date[keep], x[keep]


def _init(prefix: str):
    global _data
    _data = MMapIndexedDatasetV3(prefix)


def compute(
    prefix: str, start: int, end: int, num_workers: int = 16, history: int | None = None
) -> dict[str, np.ndarray]:
    """Raw Alpha158 of every (symbol, trading day) in ``[start, end)``; the windows also use the days before."""
    data = MMapIndexedDatasetV3(prefix)
    jobs = [(s, start, end, history) for s in range(data.num_symbols)]
    symbols, dates, xs = [], [], []
    with Pool(num_workers, initializer=_init, initargs=(prefix,)) as pool:
        for s, date, x in tqdm(pool.imap(_symbol, jobs, chunksize=8), total=len(jobs), desc="alpha158"):
            symbols.append(np.full(len(date), data.symbols[s]))
            dates.append(date)
            xs.append(x)
    return {"symbol": np.concatenate(symbols), "date": np.concatenate(dates), "alpha158": np.concatenate(xs)}


def normalize(x: np.ndarray, fit: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """qlib's RobustZScoreNorm(clip_outlier=True) + Fillna, fit on the rows where ``fit``; in place, returns x."""
    for j in range(x.shape[1]):
        col = x[:, j]
        median = np.nanmedian(col[fit])
        mad = np.nanmedian(np.abs(col[fit] - median)) * 1.4826
        col -= median
        col /= mad + EPS
        np.clip(col, -clip, clip, out=col)
        col[~np.isfinite(col)] = 0.0
    return x


_SM_CTX: dict = {}


def _sm_worker_init(symbol_major_dir: str) -> None:
    _SM_CTX["ohlcv"] = np.load(str(Path(symbol_major_dir) / "ohlcv.npy"), mmap_mode="r")
    _SM_CTX["valid"] = np.load(str(Path(symbol_major_dir) / "valid.npy"), mmap_mode="r")
    _SM_CTX["timeline"] = np.load(str(Path(symbol_major_dir) / "timeline.npy"), mmap_mode="r")


def _sm_worker_one(job: tuple) -> tuple[int, int] | None:
    """Compute Alpha158 for one symbol from its contiguous mirror row and write part .npy files."""
    sid, start, end, history, tmp_dir_s, sym_str, sym_width, fidx = job
    ohlcv, valid_mm, timeline = _SM_CTX["ohlcv"], _SM_CTX["valid"], _SM_CTX["timeline"]
    vrow = np.asarray(valid_mm[sid]) != 0  # contiguous [T] uint8 row
    if int(vrow.sum()) < 2:
        return None
    # contiguous row slice [T, F] (one ~12.8 MB linear read), then select valid minutes
    mat_sm = np.asarray(ohlcv[sid][vrow], dtype=np.float64)
    mat = mat_sm[:, list(fidx)] if list(fidx) != [0, 1, 2, 3, 4] else mat_sm
    date = np.asarray(timeline[vrow], dtype=np.int64) // 1_000_000
    d_int, b_dict = bars_from_1min(date, mat)
    keep = (d_int >= start) & (d_int < end)
    if not keep.any():
        return None
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        x = features(b_dict, history)
    d_arr = d_int[keep].astype(np.int32)
    x_arr = x[keep]
    tmp_dir = Path(tmp_dir_s)
    sym_arr = np.full(len(d_arr), sym_str, dtype=f"<U{sym_width}")
    np.save(tmp_dir / f"sym_{sid}.npy", sym_arr)
    np.save(tmp_dir / f"date_{sid}.npy", d_arr)
    np.save(tmp_dir / f"x_{sid}.npy", x_arr)
    return sid, len(d_arr)


def compute_streaming(
    prefix: str, start: int, end: int, history: int | None = None, work_dir: str | Path | None = None,
    chunk_symbols: int = 32, slice_t: int = 16384, progress: bool = True,
    symbol_major_dir: str | Path | None = None, num_workers: int = 1,
) -> tuple[dict[str, np.ndarray], Path]:
    """Memmap-backed raw Alpha158 for v3 or v4 mmap prefixes, with bounded RAM.

    Returns ``(arrays, tmp_dir)`` where ``arrays['alpha158']`` is a writable float32 ``np.memmap`` of shape
    ``[N, 158]``; the caller MUST remove ``tmp_dir`` after saving ``arrays``.
    """
    from numpy.lib.format import open_memmap

    from mc_jepa.datasets.v4.indexed_dataset import MAGIC as V4_MAGIC
    from mc_jepa.datasets.v4.indexed_dataset import MMapIndexedDatasetV4

    tmp_dir = Path(tempfile.mkdtemp(prefix="alpha158_mm_", dir=None if work_dir is None else str(work_dir)))
    try:
        is_v4 = False
        idx_path = prefix + ".idx"
        if os.path.exists(idx_path):
            with open(idx_path, "rb") as f:
                is_v4 = f.read(len(V4_MAGIC)) == V4_MAGIC
        data = MMapIndexedDatasetV4(prefix) if is_v4 else MMapIndexedDatasetV3(prefix)
        symbols_list = data.symbols
        sym_width = max((len(str(s)) for s in symbols_list), default=1)
        cols_o = ("open", "high", "low", "close", "volume")

        def _iter_one(sid: int):
            s = int(sid)
            if not is_v4:
                a, b = data.symbol_range(s)
                if b - a < 2:
                    return None
                bars = data.read(a, b, list(cols_o), dtype=np.float64)
                date = data.timeline[np.asarray(data.time_ids[a:b])] // 1_000_000
                d_int, b_dict = bars_from_1min(date, bars)
            else:
                parts: list[list[np.ndarray]] = [[] for _ in range(6)]  # date, o, h, l, c, v (concat later)
                timeline = data.timeline
                sids = np.array([s], dtype=np.int64)
                for ta in range(0, data.num_timestamps, slice_t):
                    tb = min(ta + slice_t, data.num_timestamps)
                    # data.valid returns bool [1, t1-t0]; raw grid("valid") is uint8 and would do fancy indexing.
                    valid = data.valid(ta, tb, sids)[0]
                    if not valid.any():
                        continue
                    ts_s = timeline[ta:tb][valid]
                    parts[0].append(ts_s // 1_000_000)
                    for j, name in enumerate(cols_o):
                        g = data.grid(name, ta, tb, sids, dtype=np.float64)[0][valid]
                        parts[j + 1].append(g)
                if not parts[0]:
                    return None
                date = np.concatenate(parts[0])
                mat = np.column_stack([np.concatenate(parts[j]) for j in range(1, 6)])
                d_int, b_dict = bars_from_1min(date, mat)
            keep = (d_int >= start) & (d_int < end)
            if not keep.any():
                return None
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                x = features(b_dict, history)
            return s, d_int[keep].astype(np.int32), x[keep]

        sym_parts, date_parts, x_parts = [], [], []
        total = 0
        if symbol_major_dir is not None:

            from mc_jepa.datasets.v4.symbol_major import SymbolMajorStore

            store = SymbolMajorStore(symbol_major_dir)
            assert list(store.symbols) == list(symbols_list), "symbol-major mirror symbol order differs from v4"
            sm_names = store.feature_names
            fidx = [sm_names.index(n) for n in cols_o]
            jobs = [
                (sid, start, end, history, str(tmp_dir), str(symbols_list[sid]), sym_width, fidx)
                for sid in range(data.num_symbols)
            ]
            if num_workers and num_workers > 1:
                with Pool(processes=num_workers, initializer=_sm_worker_init, initargs=(str(symbol_major_dir),)) as pool:
                    results = pool.imap(_sm_worker_one, iter(jobs), chunksize=2)
                    if progress:
                        results = tqdm(results, total=len(jobs), desc="alpha158(sm)")
                    for res in results:
                        if res is None:
                            continue
                        s, cnt = res
                        sym_parts.append(tmp_dir / f"sym_{s}.npy")
                        date_parts.append(tmp_dir / f"date_{s}.npy")
                        x_parts.append(tmp_dir / f"x_{s}.npy")
                        total += cnt
            else:
                _sm_worker_init(str(symbol_major_dir))
                for res in (jobs if not progress else tqdm(jobs, total=len(jobs), desc="alpha158(sm)")):
                    out = _sm_worker_one(res)
                    if out is None:
                        continue
                    s, cnt = out
                    sym_parts.append(tmp_dir / f"sym_{s}.npy")
                    date_parts.append(tmp_dir / f"date_{s}.npy")
                    x_parts.append(tmp_dir / f"x_{s}.npy")
                    total += cnt
        else:
            it = range(0, data.num_symbols, chunk_symbols)
            if progress:
                it = tqdm(it, desc="alpha158")
            for s0 in it:
                for sid in range(s0, min(s0 + chunk_symbols, data.num_symbols)):
                    res = _iter_one(sid)
                    if res is None:
                        continue
                    s, d_arr, x_arr = res
                    sym_arr = np.full(len(d_arr), str(symbols_list[s]), dtype=f"<U{sym_width}")
                    # write per-symbol blocks directly as small npy part files (keeps Python list RAM minimal)
                    p_sym = tmp_dir / f"sym_{s}.npy"
                    p_date = tmp_dir / f"date_{s}.npy"
                    p_x = tmp_dir / f"x_{s}.npy"
                    np.save(p_sym, sym_arr)
                    np.save(p_date, d_arr)
                    np.save(p_x, x_arr)
                    sym_parts.append(p_sym)
                    date_parts.append(p_date)
                    x_parts.append(p_x)
                    total += len(d_arr)
                    del sym_arr, d_arr, x_arr

        if total == 0:
            raise ValueError(f"no Alpha158 rows in [{start}, {end})")
        out_sym = open_memmap(str(tmp_dir / "symbol.npy"), mode="w+", dtype=f"<U{sym_width}", shape=(total,))
        out_date = open_memmap(str(tmp_dir / "date.npy"), mode="w+", dtype=np.int32, shape=(total,))
        out_x = open_memmap(str(tmp_dir / "alpha158.npy"), mode="w+", dtype=np.float32, shape=(total, len(NAMES)))
        pos = 0
        for p_s, p_d, p_x in zip(sym_parts, date_parts, x_parts, strict=True):
            a_s = np.load(p_s, mmap_mode="r")
            a_d = np.load(p_d, mmap_mode="r")
            a_x = np.load(p_x, mmap_mode="r")
            out_sym[pos : pos + len(a_d)] = a_s
            out_date[pos : pos + len(a_d)] = a_d
            out_x[pos : pos + len(a_d)] = a_x
            pos += len(a_d)
            del a_s, a_d, a_x
            p_s.unlink(); p_d.unlink(); p_x.unlink()
        out_sym.flush(); out_date.flush(); out_x.flush()
        del out_sym, out_date, out_x
        return (
            {
                "symbol": np.load(tmp_dir / "symbol.npy", mmap_mode="r"),
                "date": np.load(tmp_dir / "date.npy", mmap_mode="r"),
                "alpha158": np.load(tmp_dir / "alpha158.npy", mmap_mode="r+"),
            },
            tmp_dir,
        )
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def normalize_streaming(x: np.ndarray, fit: np.ndarray, clip: float = 3.0, max_fit_rows: int = 500_000) -> np.ndarray:
    """``normalize`` on a large (memmap) array: median/MAD from an evenly spaced fit-row subsample, then block-wise
    in-place normalization so peak RAM stays bounded (~100 MB) regardless of row count."""
    fit_idx = np.flatnonzero(fit)
    if len(fit_idx) > max_fit_rows:
        sel = np.linspace(0, len(fit_idx) - 1, max_fit_rows).astype(np.int64)
        fit_idx = fit_idx[sel]
    sub = np.asarray(x[fit_idx], dtype=np.float32)  # [<=max_fit_rows, 158] in RAM
    medians = np.zeros(x.shape[1], dtype=np.float32)
    scales = np.zeros(x.shape[1], dtype=np.float32)
    for j in range(x.shape[1]):
        col = sub[:, j]
        col = col[np.isfinite(col)]
        if len(col):
            med = np.median(col)
            mad = np.median(np.abs(col - med)) * 1.4826
            medians[j], scales[j] = med, mad + EPS
        else:
            medians[j], scales[j] = 0.0, 1.0
    del sub, fit_idx
    block = 65536
    for a in range(0, len(x), block):
        b = min(a + block, len(x))
        chunk = np.asarray(x[a:b], dtype=np.float32)
        chunk = (chunk - medians[None, :]) / scales[None, :]
        np.clip(chunk, -clip, clip, out=chunk)
        chunk[~np.isfinite(chunk)] = 0.0
        x[a:b] = chunk
    if hasattr(x, "flush"):
        x.flush()
    return x
