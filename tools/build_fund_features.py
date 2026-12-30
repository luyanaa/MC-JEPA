"""Build point-in-time fundamental / valuation / event features for ``model.fund_features`` and ``probe --extra``.

Run from the repository root (uses the v3 or v4 mmap only for its exchange trading calendar and symbol universe):

    python -m tools.build_fund_features \
      --prefix /data/mmap/v3/all-ohlcv \
      --snapshots /data/pit/fundamental_snapshots.parquet \
      --events /data/pit/events.parquet \
      --feature-cols ep,bp,roe,rev_yoy,profit_yoy,cons_eps_chg_1m \
      --industry-col industry \
      --start 20150101 --end 20251231 \
      --out /data/fund/ohlcv-fund \
      --probe-embeddings /runs/mc_jepa/probe/embeddings.npz

Inputs (schemas)
----------------
``--snapshots`` parquet (optional if --events is given; one or both required): one row per point-in-time disclosure
of fundamental/valuation metrics, with columns:
    symbol: str
    announce_date: int YYYYMMDD (date-only announcements are treated as published after market close, i.e. nominal
        availability ``announce_date 15:00:00``), OR announce_datetime: int YYYYMMDDHHMMSS or datetime64 (exact
        publication timestamp; a record is visible only when announce_datetime < cutoff). Only one of the two
        is required (``announce_datetime`` wins when both exist).
    <feature-cols>: numeric metric values (already computed ratios, e.g. EP=1/PE, BP, ROE, YoY growth, consensus
        revision — compute them BEFORE handoff from raw PIT filings so restatements never overwrite history).
    industry (optional, named by --industry-col): point-in-time industry label valid from that announcement.

``--events`` parquet (optional): corporate / disclosure event stream with columns:
    symbol: str
    event_date: int YYYYMMDD (after-close convention -> visible next trading day) OR event_datetime (like above).
    event_type: str (e.g. earnings, guidance, buyback, unlock, dividend)
    value: float (signed magnitude such as SUE or buyback / float-market-cap ratio; NaN treated as 0)

Leakage & alignment rules (identical between the training parquet and the probe npz -> zero train/serve skew)
----------------------------------------------------------------------------------------------------------
Row ``(symbol, date=d)`` represents information public BEFORE market open of trading day ``d``:
visibility cutoff is ``d 09:15:00`` (``cutoff_key = d * 1_000_000 + 91500``) and a record is visible iff
``avail_key < cutoff_key`` (strict). Therefore:
  * date-only announcements on day d-1 after close (``d-1 15:00:00``) ARE visible on day d at EVERY intraday anchor
    (including 09:40), while anything dated day d (``d 15:00:00``) is NOT visible on day d;
  * exact-timestamp records dated before 09:15:00 on day d ARE visible on day d;
  * the SAME vector is used for all decision times on day d (training panel anchors and 15:00 / 11:30 probes alike).

Cross-sectional normalization is done per ``date`` across all selected symbols: quantile winsorization, optional
within-industry demeaning (industries with >= --min-industry-size stocks, else global mean fallback), z-score
(ddof=0) clipped to +/- --clip-z, NaN -> 0. Missing values never become large negative signals by accident.

Outputs in ``--out`` directory:
    fund_table.parquet   columns (symbol:str, date:int32, <feature_columns... in exact order>) -> set data.fund_path
    fund_meta.json       feature_columns, fund_features (count), suggested fund_tokens, normalization settings
    fund_extra.npz       (when --extra-npz is given or --probe-embeddings is set): keys symbol, date, fund [N, F]
                         float32 (and optional scalar decision_time) -> pass to tools.eval_jepa_probe probe --extra
"""

import json
import os
import re
from pathlib import Path

import click
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from mc_jepa.datasets.v3.indexed_dataset import MMapIndexedDatasetV3
from mc_jepa.datasets.v4.indexed_dataset import MAGIC as V4_MAGIC
from mc_jepa.datasets.v4.indexed_dataset import MMapIndexedDatasetV4


def _load_mmap_any(prefix: str):
    with open(index_file_path_check(prefix), "rb") as f:
        if f.read(len(V4_MAGIC)) == V4_MAGIC:
            return MMapIndexedDatasetV4(prefix)
    return MMapIndexedDatasetV3(prefix)


def index_file_path_check(prefix: str) -> str:
    return prefix + ".idx"

KEY_COLS = ("symbol", "date")
PREOPEN_HHMMSS = 91500  # 09:15:00 pre-open cutoff on the decision date


def load_symbols_arg(symbols: str | None) -> list[str] | None:
    if symbols is None:
        return None
    if os.path.isfile(os.path.expanduser(symbols)):
        with open(os.path.expanduser(symbols)) as f:
            return [line.strip() for line in f if line.strip()]
    return [s.strip() for s in symbols.split(",") if s.strip()]


def availability_keys(df: pd.DataFrame, date_col: str | None, dt_col: str | None) -> np.ndarray:
    """int64 YYYYMMDDHHMMSS availability keys: exact datetimes kept exact, date-only mapped to 15:00 of that day."""
    if dt_col is not None and dt_col in df.columns and df[dt_col].notna().any():
        vals = df[dt_col]
        if np.issubdtype(vals.dtype, np.datetime64):
            has_exact = vals.notna().to_numpy()
            ts = pd.to_datetime(vals.fillna(pd.Timestamp("1970-01-01")))
            out = (ts.dt.year * 10**10 + ts.dt.month * 10**8 + ts.dt.day * 10**6
                   + ts.dt.hour * 10**4 + ts.dt.minute * 10**2 + ts.dt.second).to_numpy(dtype=np.int64)
        elif pd.api.types.is_object_dtype(vals.dtype) and any(hasattr(v, "year") for v in vals.dropna().iloc[:16]):
            has_exact = vals.notna().to_numpy()
            ts = pd.to_datetime(vals.fillna(pd.Timestamp("1970-01-01")))
            out = (ts.dt.year * 10**10 + ts.dt.month * 10**8 + ts.dt.day * 10**6
                   + ts.dt.hour * 10**4 + ts.dt.minute * 10**2 + ts.dt.second).to_numpy(dtype=np.int64)
        else:
            raw = pd.to_numeric(vals, errors="coerce").fillna(0).to_numpy(dtype=np.int64)
            # Support YYYYMMDD (8 digits), YYYYMMDDHHMM (12 digits) and YYYYMMDDHHMMSS (14 digits).
            ymdhms = np.where(
                raw < 10_000_000_000,
                raw * 1_000_000 + 150_000,
                np.where(raw < 10**12, (raw // 100) * 10_000 + (raw % 100) * 100, raw),
            )
            has_exact = raw >= 10_000_000_000
            out = ymdhms
        if date_col is not None and date_col in df.columns:
            dates = pd.to_numeric(df[date_col], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
            out = np.where(has_exact, out, dates * 1_000_000 + 150_000)
        elif not has_exact.all():
            raise ValueError(f"{dt_col} has missing values but no {date_col} fallback column")
        return out
    if date_col is None or date_col not in df.columns:
        raise ValueError(f"need either {dt_col} or {date_col} column for point-in-time availability")
    dates = df[date_col].astype(np.int64).to_numpy()
    return dates * 1_000_000 + 150_000


def cross_sectional_standardize(
    vals: np.ndarray,
    ind_codes: np.ndarray | None,
    winsor_q: float,
    industry_neutral: bool,
    min_industry_size: int,
    clip_z: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize one date's [n, F] raw feature block; returns (z [n, F] float32, missing [n, F] float32)."""
    vals = np.array(vals, dtype=np.float64, copy=True)
    missing = (~np.isfinite(vals)).astype(np.float32)
    n, f = vals.shape
    if n == 0:
        return np.zeros((0, f), dtype=np.float32), missing

    # Per-column quantile winsorization on non-NaN entries.
    for j in range(f):
        m = np.isfinite(vals[:, j])
        cnt = int(m.sum())
        if cnt >= 5 and winsor_q > 0:
            lo, hi = np.quantile(vals[m, j], [winsor_q, 1.0 - winsor_q])
            vals[m, j] = np.clip(vals[m, j], lo, hi)

    means = np.broadcast_to(np.nan_to_num(np.nanmean(vals, axis=0), nan=0.0), (n, f)).copy()
    if industry_neutral and ind_codes is not None:
        for code in np.unique(ind_codes):
            idx = np.flatnonzero(ind_codes == code)
            if code < 0 or len(idx) < min_industry_size:
                continue  # keep global mean fallback for unknown or tiny industry groups
            sub = vals[idx]
            cnt = np.isfinite(sub).sum(axis=0)
            safe_sum = np.nansum(sub, axis=0)
            g_mean = np.where(cnt > 0, safe_sum / np.maximum(cnt, 1), means[idx[0]])
            means[idx] = g_mean[None, :]

    resid = vals - means
    out = np.zeros_like(resid)
    for j in range(f):
        m = np.isfinite(resid[:, j])
        cnt = int(m.sum())
        if cnt >= 2:
            mu = resid[m, j].mean()
            sd = np.sqrt(((resid[m, j] - mu) ** 2).mean())
            if sd > 1e-12:
                out[m, j] = (resid[m, j] - mu) / sd
    out = np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -clip_z, clip_z)
    return out.astype(np.float32), missing


def compute_event_features(
    events: pd.DataFrame,
    event_dt_col: str,
    event_date_col: str | None,
    target_dates: np.ndarray,
    symbols: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Per event_type dense [D, S, 4] features (cnt20, val20, decay60, days_since) in symbol-major-free order.

    Returns array [D, S, F_ev] float32 aligned with ``target_dates`` (axis 0) and ``symbols`` (axis 1, mmap order).
    """
    d_len, s_len = len(target_dates), len(symbols)
    if events is None or len(events) == 0:
        return np.zeros((d_len, s_len, 0), dtype=np.float32), []

    ev = events.copy()
    ev["avail_key"] = availability_keys(ev, event_date_col, event_dt_col)
    ev = ev[ev["event_type"].notna()]
    cutoffs = target_dates.astype(np.int64) * 1_000_000 + PREOPEN_HHMMSS
    ev["vis_idx"] = np.searchsorted(cutoffs, ev["avail_key"].to_numpy(), side="right")
    sym_lookup = {s: i for i, s in enumerate(symbols)}
    ev["sym_idx"] = ev["symbol"].map(sym_lookup)
    ev = ev[ev["sym_idx"].notna()]
    ev["sym_idx"] = ev["sym_idx"].astype(np.int64)
    ev["value"] = ev["value"].fillna(0.0).astype(np.float64) if "value" in ev.columns else 0.0

    blocks, names = [], []
    day_idx = np.arange(d_len)
    ages = np.arange(60)
    decay_w = (0.5 ** (ages / 20.0)).astype(np.float32)  # 60-trading-day window, half-life 20 trading days

    for etype in sorted(ev["event_type"].astype(str).unique()):
        slug = re.sub(r"[^0-9a-zA-Z_]+", "_", etype).strip("_") or "evt"
        sub = ev[ev["event_type"].astype(str) == etype]
        vis = sub["vis_idx"].to_numpy()
        keep = (vis >= 0) & (vis < d_len)
        vis, sym_i, val = vis[keep], sub["sym_idx"].to_numpy()[keep], sub["value"].to_numpy(dtype=np.float32)[keep]

        grid_cnt = np.zeros((d_len, s_len), dtype=np.float32)
        grid_val = np.zeros((d_len, s_len), dtype=np.float32)
        np.add.at(grid_cnt, (vis, sym_i), 1.0)
        np.add.at(grid_val, (vis, sym_i), val)

        cs_cnt = np.vstack([np.zeros((1, s_len), dtype=np.float64), np.cumsum(grid_cnt, axis=0, dtype=np.float64)])
        cs_val = np.vstack([np.zeros((1, s_len), dtype=np.float64), np.cumsum(grid_val, axis=0, dtype=np.float64)])
        lo20 = np.maximum(day_idx - 19, 0)
        cnt20 = (cs_cnt[day_idx + 1] - cs_cnt[lo20]).astype(np.float32)
        val20 = (cs_val[day_idx + 1] - cs_val[lo20]).astype(np.float32)

        dec60 = np.zeros((d_len, s_len), dtype=np.float32)
        for age in range(60):
            dec60[age:] += grid_val[: d_len - age] * decay_w[age]

        has_ev = np.zeros((d_len, s_len), dtype=bool)
        has_ev[vis, sym_i] = True
        last_seen = np.maximum.accumulate(np.where(has_ev, day_idx[:, None], -1), axis=0)
        days_since = np.where(last_seen >= 0, day_idx[:, None] - last_seen, 60).astype(np.float32)
        days_since = np.clip(days_since, 0.0, 60.0)

        blocks.append(np.stack([cnt20, val20, dec60, days_since], axis=-1))
        names.extend([f"ev_{slug}_cnt20", f"ev_{slug}_val20", f"ev_{slug}_decay60", f"ev_{slug}_days_since"])

    return np.concatenate(blocks, axis=-1).astype(np.float32), names


@click.command()
@click.option("--prefix", required=True, help="v3 or v4 mmap prefix (gives the exchange trading calendar and symbol universe)")
@click.option("--snapshots", type=click.Path(exists=True), default=None, help="PIT fundamental snapshot parquet")
@click.option("--events", type=click.Path(exists=True), default=None, help="PIT corporate/disclosure event parquet")
@click.option("--feature-cols", default=None, help="comma-separated snapshot feature columns (default: all numeric non-key cols)")
@click.option("--announce-date-col", default="announce_date", help="date-only announcement column (int YYYYMMDD)")
@click.option("--announce-dt-col", default="announce_datetime", help="exact announcement datetime column (YYYYMMDDHHMMSS)")
@click.option("--industry-col", default=None, help="optional PIT industry column in --snapshots for industry neutralization")
@click.option("--event-type-col", default="event_type", help="event category column in --events")
@click.option("--event-date-col", default="event_date", help="date-only event column in --events (int YYYYMMDD)")
@click.option("--event-dt-col", default="event_datetime", help="exact event datetime column in --events")
@click.option("--symbols", default=None, help="optional comma-separated symbols or text file (one symbol per line)")
@click.option("--start", default=20150101, type=int, help="first decision date YYYYMMDD (inclusive)")
@click.option("--end", default=20251231, type=int, help="last decision date YYYYMMDD (inclusive)")
@click.option("--winsor-q", default=0.01, type=float, help="per-date quantile winsorization tail probability (0 disables)")
@click.option("--industry-neutral/--no-industry-neutral", default=True, help="demean features within PIT industry per date")
@click.option("--min-industry-size", default=10, type=int, help="minimum group size for industry demeaning")
@click.option("--clip-z", default=5.0, type=float, help="absolute z-score clip bound")
@click.option("--add-missing-indicators/--no-add-missing-indicators", default=False,
              help="append <col>_missing (1=raw value missing, 0=observed) for snapshot features")
@click.option("--chunk-days", default=250, type=int, help="trading dates processed per chunk (bounds RAM)")
@click.option("--probe-embeddings", default=None, help="optional embeddings.npz: also emit probe --extra npz covering its rows")
@click.option("--extra-npz", default=None, help="output path for probe --extra npz (default <out>/fund_extra.npz when emitted)")
@click.option("--decision-time", default=None, type=int,
              help="optional decision_time metadata for probe npz (omit for 15:00 tasks, use 113000 for 11:30 tasks)")
@click.option("--out", required=True, help="output directory for fund_table.parquet and fund_meta.json")
def main(prefix, snapshots, events, feature_cols, announce_date_col, announce_dt_col, industry_col, event_type_col,
         event_date_col, event_dt_col, symbols, start, end, winsor_q, industry_neutral, min_industry_size, clip_z,
         add_missing_indicators, chunk_days, probe_embeddings, extra_npz, decision_time, out):
    """Build PIT fundamental/valuation/event feature tables; see module docstring for schemas and leakage rules."""
    if snapshots is None and events is None:
        raise click.UsageError("provide at least one of --snapshots or --events")

    mmap_data = _load_mmap_any(os.path.expanduser(prefix))
    calendar = np.unique(mmap_data.timeline // 1_000_000).astype(np.int32)
    selected = load_symbols_arg(symbols)
    mmap_symbols = np.asarray(mmap_data.symbols)
    sel_symbols = mmap_symbols if selected is None else np.asarray([s for s in mmap_symbols if s in set(selected)])
    if len(sel_symbols) == 0:
        raise click.UsageError("selected symbol universe is empty")

    emb_keys = None
    if probe_embeddings is not None:
        with np.load(probe_embeddings, allow_pickle=False) as z:
            emb_sym = z["symbol"].astype(str)
            emb_date = z["date"].astype(np.int32)
        emb_keys = pd.MultiIndex.from_arrays([emb_sym, emb_date]).drop_duplicates()
        start = min(start, int(emb_date.min()))
        end = max(end, int(emb_date.max()))

    target_dates = calendar[(calendar >= start) & (calendar <= end)]
    if len(target_dates) == 0:
        raise click.UsageError("no mmap trading dates in [start, end]")
    d_all, s_all = len(target_dates), len(sel_symbols)

    # Snapshot frame -> sorted availability records for merge_asof.
    right, snap_cols = None, []
    if snapshots is not None:
        snap = pd.read_parquet(snapshots)
        if feature_cols:
            snap_cols = [c.strip() for c in feature_cols.split(",") if c.strip()]
        else:
            reserved = {"symbol", announce_date_col, announce_dt_col, "date", industry_col}
            reserved.discard(None)
            snap_cols = [c for c in snap.columns if c not in reserved and pd.api.types.is_numeric_dtype(snap[c])]
        missing_cols = [c for c in snap_cols if c not in snap.columns]
        if not snap_cols or missing_cols:
            raise click.UsageError(f"snapshot feature columns empty or missing: {missing_cols}")
        snap["avail_key"] = availability_keys(snap, announce_date_col, announce_dt_col)
        keep_cols = ["symbol", "avail_key", *snap_cols]
        if industry_col and industry_col in snap.columns:
            keep_cols.append(industry_col)
        right = snap[keep_cols].drop_duplicates(subset=["symbol", "avail_key"], keep="last")
        right = right.sort_values("avail_key", kind="mergesort").reset_index(drop=True)

    # Event features precomputed on the dense (target_dates x sel_symbols) grid (~a few hundred MB).
    ev_events = pd.read_parquet(events) if events is not None else None
    if ev_events is not None:
        ev_events = ev_events.rename(columns={event_type_col: "event_type"}) if event_type_col != "event_type" else ev_events
        ev_events = ev_events[ev_events["symbol"].isin(set(sel_symbols))]
    ev_dense, ev_cols = compute_event_features(ev_events, event_dt_col, event_date_col, target_dates, sel_symbols)

    base_feature_cols = list(snap_cols) + list(ev_cols)
    if not base_feature_cols:
        raise click.UsageError("no features produced (neither snapshot columns nor events found)")

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / "fund_table.parquet"
    writer = None  # ParquetWriter initialized with the first chunk's schema

    extra_parts = []
    for c0 in range(0, d_all, chunk_days):
        c1 = min(c0 + chunk_days, d_all)
        chunk_dates = target_dates[c0:c1]
        n_c = len(chunk_dates)
        # Left frame sorted by cutoff_key for merge_asof, then re-sorted to (date, symbol) contiguous slices.
        grid = pd.DataFrame({
            "symbol": np.tile(sel_symbols, n_c),
            "date": np.repeat(chunk_dates, s_all),
        })
        grid["cutoff_key"] = grid["date"].astype(np.int64) * 1_000_000 + PREOPEN_HHMMSS
        grid = grid.sort_values("cutoff_key", kind="mergesort")
        if right is not None:
            max_cut = grid["cutoff_key"].max()
            r_sub = right[right["avail_key"] < max_cut]  # strict cutoff: nothing >= max_cut can match
            merged = pd.merge_asof(
                grid, r_sub, left_on="cutoff_key", right_on="avail_key",
                by="symbol", direction="backward", allow_exact_matches=False,
            )
        else:
            merged = grid
        merged = merged.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)

        # Event block for chunk rows: rows are exactly (chunk_dates, sel_symbols) in date-major, symbol order.
        ev_chunk = ev_dense[c0:c1].reshape(n_c * s_all, ev_dense.shape[-1]) if ev_dense.shape[-1] else np.zeros((len(merged), 0), dtype=np.float32)
        assert len(ev_chunk) == len(merged), "grid row alignment mismatch"

        # Standardize snapshot features date by date (contiguous slices after (date, symbol) sort).
        n_rows = len(merged)
        snap_z = np.zeros((n_rows, len(snap_cols)), dtype=np.float32)
        miss_mat = np.zeros((n_rows, len(snap_cols)), dtype=np.float32) if add_missing_indicators else None
        if snap_cols:
            raw = merged[snap_cols].to_numpy(dtype=np.float64)
            ind_codes = None
            if industry_col and industry_col in merged.columns and industry_neutral:
                ind_codes = pd.factorize(merged[industry_col].fillna("__unknown__"))[0].astype(np.int64)
                ind_codes = np.where(merged[industry_col].isna().to_numpy(), -1, ind_codes)
            d_arr = merged["date"].to_numpy()
            bounds = np.flatnonzero(np.r_[True, d_arr[1:] != d_arr[:-1], True])
            for bi in range(len(bounds) - 1):
                s0, s1 = int(bounds[bi]), int(bounds[bi + 1])
                ic = None if ind_codes is None else ind_codes[s0:s1]
                z_blk, m_blk = cross_sectional_standardize(
                    raw[s0:s1], ic, winsor_q, industry_neutral and ind_codes is not None, min_industry_size, clip_z
                )
                snap_z[s0:s1] = z_blk
                if miss_mat is not None:
                    miss_mat[s0:s1] = m_blk

        parts = [snap_z, ev_chunk]
        names = list(snap_cols) + list(ev_cols)
        if miss_mat is not None and miss_mat.shape[1]:
            parts.append(miss_mat)
            names += [f"{c}_missing" for c in snap_cols]
        feat_mat = np.concatenate(parts, axis=-1).astype(np.float32) if parts else np.zeros((n_rows, 0), dtype=np.float32)
        feature_columns = names  # identical on every chunk

        table = pa.table({
            "symbol": merged["symbol"].to_numpy(),
            "date": merged["date"].to_numpy(dtype=np.int32),
            **{name: feat_mat[:, i] for i, name in enumerate(feature_columns)},
        })
        if writer is None:
            writer = pq.ParquetWriter(str(table_path), table.schema)
        writer.write_table(table)

        if emb_keys is not None:
            # Keep only (symbol, date) pairs needed by the probe embeddings to keep fund.npz compact.
            ch_keys = pd.MultiIndex.from_arrays([merged["symbol"].to_numpy(), merged["date"].to_numpy(dtype=np.int32)])
            mask = ch_keys.isin(emb_keys)
            if mask.any():
                idx = np.flatnonzero(mask)
                extra_parts.append((
                    merged["symbol"].to_numpy()[idx],
                    merged["date"].to_numpy(dtype=np.int32)[idx],
                    feat_mat[idx],
                ))

    if writer is not None:
        writer.close()

    meta = {
        "feature_columns": feature_columns,
        "fund_features": len(feature_columns),
        "fund_tokens_suggestion": min(4, max(1, len(feature_columns) // 12)),
        "snapshot_columns": list(snap_cols),
        "event_columns": list(ev_cols),
        "add_missing_indicators": bool(add_missing_indicators),
        "preopen_cutoff_hhmmss": PREOPEN_HHMMSS,
        "visibility_rule": "record available iff avail_key < decision_date * 1000000 + 91500 (strict); same vector for all anchors of the date",
        "winsor_q": float(winsor_q),
        "industry_neutral": bool(industry_neutral),
        "clip_z": float(clip_z),
        "rows": int(d_all * s_all),
        "symbols": int(s_all),
        "dates": int(d_all),
    }
    (out_dir / "fund_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    click.echo(f"-> {table_path} ({meta['rows']} rows, {meta['fund_features']} features)")
    click.echo(f"-> {out_dir / 'fund_meta.json'}")

    if emb_keys is not None:
        cat_sym = np.concatenate([p[0] for p in extra_parts])
        cat_date = np.concatenate([p[1] for p in extra_parts])
        cat_f = np.concatenate([p[2] for p in extra_parts], axis=0)
        df_f = pd.DataFrame(cat_f, columns=feature_columns)
        df_f["symbol"] = cat_sym
        df_f["date"] = cat_date
        df_f = df_f.drop_duplicates(subset=["symbol", "date"], keep="last")
        df_idx = df_f.set_index(["symbol", "date"])
        missing_keys = emb_keys.difference(df_idx.index)
        if len(missing_keys) > 0:
            raise click.ClickException(
                f"{len(missing_keys)} (symbol, date) keys from --probe-embeddings are missing in fund table "
                f"(examples: {list(missing_keys[:5])}); widen --symbols or check calendar coverage"
            )
        aligned = df_idx.reindex(emb_keys)
        npz_path = Path(extra_npz) if extra_npz else (out_dir / "fund_extra.npz")
        arrays = {
            # Fixed-width unicode dtype (never object): official `probe` loads --extra with allow_pickle=False.
            "symbol": np.asarray(aligned.index.get_level_values(0), dtype=np.str_),
            "date": np.asarray(aligned.index.get_level_values(1), dtype=np.int32),
            "fund": aligned[feature_columns].to_numpy(dtype=np.float32),
        }
        if decision_time is not None:
            arrays["decision_time"] = np.asarray(decision_time, dtype=np.int64)
        np.savez_compressed(npz_path, **arrays)
        click.echo(f"-> {npz_path} ({len(arrays['date'])} rows for probe --extra, key 'fund')")
    elif extra_npz is not None:
        click.echo("note: --extra-npz given without --probe-embeddings; probe npz only written with --probe-embeddings")


if __name__ == "__main__":
    main()
