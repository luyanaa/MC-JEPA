#!/usr/bin/env python3
"""Validate raw 1-minute OHLCV parquet chunks before building official v3/v4 mmap datasets.

Expected input contract of MC-JEPA's tools/mmap/process_mmap_v{3,4}_dataset.py:
  - file names: chunk_<integer>.parquet (sorted by integer stem)
  - columns: stock_symbol, date_int, time_int, open, high, low, close, volume
  - each symbol occupies one contiguous run inside ONE chunk (no symbol across chunks)
  - (date_int, time_int) strictly increasing per symbol, no duplicate timestamps
  - volume convertible to int32 without loss (v4 storage dtype is int32!)

Also checks paper-specific calendar conventions (PDF pp. 4, 6, 14):
  - A-share continuous auction has 240 bars/day labelled by END time: 09:31..11:30, 13:01..15:00.
  - Auction-only 09:25 bars, post-close 15:05..15:30 bars, or bar-START labels (09:30..) break the
    "960 bars = 4 trading days" assumption and shift the 24 decision anchors.

Exit code 0 if no ERROR-level issues; 1 otherwise. Warnings never block by themselves.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import polars as pl

REQUIRED = ["stock_symbol", "date_int", "time_int", "open", "high", "low", "close", "volume"]
FEATURES = ["open", "high", "low", "close", "volume"]


def end_of_minute_times() -> list[int]:
    out = []
    for start_h, start_m, end_h, end_m in ((9, 31, 11, 30), (13, 1, 15, 0)):
        t = start_h * 60 + start_m
        end = end_h * 60 + end_m
        while t <= end:
            out.append((t // 60) * 10000 + (t % 60) * 100)
            t += 1
    return out


EXPECTED_TOD = set(end_of_minute_times())  # 240 values, HHMMSS


def validate(src_dir: Path, full_scan: bool = True) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    files = sorted(src_dir.glob("chunk_*.parquet"), key=lambda p: p.stem)
    if not files:
        raise SystemExit(f"ERROR: no chunk_*.parquet under {src_dir}")

    # numeric sort + non-integer names check
    int_keys = []
    for f in src_dir.glob("chunk_*.parquet"):
        stem = f.stem.removeprefix("chunk_")
        if not stem.lstrip("-").isdigit():
            errors.append(f"{f.name}: stem after 'chunk_' is not an integer")
        else:
            int_keys.append((int(stem), f))
    if errors:
        raise SystemExit("\n".join(errors))
    files = [f for _, f in sorted(int_keys, key=lambda x: x[0])]

    seen_symbols: set[str] = set()
    symbol_counts: Counter[str] = Counter()
    tod_counts: Counter[int] = Counter()
    bars_per_day_min, bars_per_day_max = 10**9, 0
    total_rows = 0
    non_integer_volume = 0
    min_year, max_year = 9999, 0
    date_min, date_max = 10**9, 0
    bad_ohlc = 0
    nonpos_close = 0
    neg_volume = 0

    for f in files:
        schema = pl.scan_parquet(f).collect_schema().names()
        missing = [c for c in REQUIRED if c not in schema]
        if missing:
            errors.append(f"{f.name}: missing columns {missing}")
            continue
        df = pl.read_parquet(f, columns=REQUIRED)
        n = len(df)
        if n == 0:
            warnings.append(f"{f.name}: empty file")
            continue
        total_rows += n
        syms = df["stock_symbol"].to_numpy()
        # contiguous run check (official _scan_bars does rle length == n_unique)
        change = np.r_[True, syms[1:] != syms[:-1]]
        n_runs = int(change.sum())
        uniq = set(syms.tolist())
        if n_runs != len(uniq):
            errors.append(f"{f.name}: rows of a symbol are NOT contiguous (runs={n_runs}, unique={len(uniq)})")
        overlap = seen_symbols & uniq
        if overlap:
            errors.append(f"{f.name}: {len(overlap)} symbols already appeared in earlier chunks, e.g. {sorted(overlap)[:5]}")
        seen_symbols |= uniq
        for s, c in zip(*np.unique(syms, return_counts=True)):
            symbol_counts[str(s)] += int(c)

        ts = df["date_int"].to_numpy().astype(np.int64) * 1_000_000 + df["time_int"].to_numpy().astype(np.int64)
        same_sym_adj = syms[1:] == syms[:-1]
        if np.any(ts[1:][same_sym_adj] <= ts[:-1][same_sym_adj]):
            bad_ts = int(np.sum(ts[1:][same_sym_adj] <= ts[:-1][same_sym_adj]))
            errors.append(f"{f.name}: {bad_ts} non-increasing (date_int, time_int) steps within a symbol")

        dmin, dmax = int(df["date_int"].min()), int(df["date_int"].max())
        date_min, date_max = min(date_min, dmin), max(date_max, dmax)
        min_year = min(min_year, dmin // 10000)
        max_year = max(max_year, dmax // 10000)

        if full_scan:
            o = df["open"].to_numpy().astype(np.float64)
            h = df["high"].to_numpy().astype(np.float64)
            lo = df["low"].to_numpy().astype(np.float64)
            c = df["close"].to_numpy().astype(np.float64)
            v = df["volume"].to_numpy()
            bad_ohlc += int(np.sum((h < np.maximum(o, c)) | (lo > np.minimum(o, c)) | (h < lo)))
            nonpos_close += int(np.sum(c <= 0) + np.sum(~np.isfinite(c)))
            neg_volume += int(np.sum(v < 0))
            non_integer_volume += int(np.sum(v != np.floor(v)))
            # int32 overflow check
            v64 = v.astype(np.float64)
            if np.any((v64 > np.iinfo(np.int32).max) | (v64 < np.iinfo(np.int32).min)):
                errors.append(f"{f.name}: volume outside int32 range (v4 stores volume as int32)")
            tod_arr = df["time_int"].to_numpy()
            vals, cnts = np.unique(tod_arr, return_counts=True)
            for val, cnt in zip(vals, cnts):
                tod_counts[int(val)] += int(cnt)

    # calendar conventions
    extra_tods = sorted(set(tod_counts) - EXPECTED_TOD)
    missing_tods = sorted(EXPECTED_TOD - set(tod_counts))
    tod_total = sum(tod_counts.values()) or 1
    extra_share = sum(tod_counts[t] for t in extra_tods) / tod_total
    if 93000 in tod_counts and 93100 not in tod_counts:
        errors.append(
            "time_int looks like BAR START times (has 09:30=93000, lacks 09:31=93100). "
            "Official code treats 09:31..15:00 as bar END labels and anchors at 09:40..15:00; "
            "convert timestamps or override data.times_of_day consistently."
        )
    if extra_tods and extra_share > 0.005:
        sample = [str(t) for t in extra_tods[:12]]
        warnings.append(
            f"{extra_share:.1%} of bars have non-continuous-auction time_int (e.g. {sample}); "
            "09:25 auction bars / 15:05+ after-hours bars make 960 bars != 4 trading days. "
            "Filter to 09:31..11:30 and 13:01..15:00 (240 bars/day) before building mmap."
        )
    if missing_tods and len(missing_tods) < 240:
        warnings.append(f"{len(missing_tods)}/240 standard bar times absent in sample (first few: {missing_tods[:8]})")

    if non_integer_volume:
        errors.append(f"{non_integer_volume} rows have fractional volume -> v4 cast_checked(int32) will FAIL")
    if bad_ohlc:
        warnings.append(f"{bad_ohlc} rows violate high>=max(open,close,low) or low<=min(open,close,high)")
    if nonpos_close:
        warnings.append(f"{nonpos_close} rows have non-positive or non-finite close")
    if neg_volume:
        warnings.append(f"{neg_volume} rows have negative volume")
    if symbol_counts:
        cnts = np.array(list(symbol_counts.values()))
        med_bars_per_sym = float(np.median(cnts))
        # 240 bars/day * 250 days/year
        est_years = med_bars_per_sym / (240 * 250)
        if est_years < 1.0:
            warnings.append(f"median bars/symbol = {med_bars_per_sym:.0f} (~{est_years:.2f} full years) — short history")

    # rough storage estimates (dense v4 includes block_size=64 padding)
    s_count = len(seen_symbols)
    est_days = max(1, int(round((date_max - date_min) / 10000 * 365.25 * 5 / 7)))
    approx_t = int((date_max - date_min) * 0.65)  # crude span-based bar count proxy
    v4_gib = approx_t * s_count * (4 * 4 + 4 + 1) / 2**30 if s_count else 0.0
    v3_gib = total_rows * (4 * 4 + 4 + 8) / 2**30

    report = {
        "src_dir": str(src_dir.resolve()),
        "num_chunks": len(files),
        "num_symbols": s_count,
        "total_rows": total_rows,
        "date_int_min": date_min,
        "date_int_max": date_max,
        "years_spanned": [min_year, max_year],
        "distinct_times_of_day": len(tod_counts),
        "extra_times_of_day_count": len(extra_tods),
        "extra_time_share": round(extra_share, 6),
        "errors": errors,
        "warnings": warnings,
        "rough_size_estimates": {
            "note": "rough proxies only; dense v4 size depends on exact unique timestamp count T and padding",
            "v3_gib_from_rows": round(v3_gib, 2),
        },
    }
    print(f"chunks={len(files)} symbols={s_count} rows={total_rows:,} date_int=[{date_min}, {date_max}]")
    print(f"distinct time_int={len(tod_counts)}, non-standard time_int={len(extra_tods)} (share {extra_share:.2%})")
    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR: {e}")
    print("RESULT:", "FAIL" if errors else "PASS")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src-dir", type=Path, required=True, help="directory of chunk_<int>.parquet")
    p.add_argument("--quick", action="store_true", help="skip per-value OHLC/volume range checks")
    p.add_argument("--json-out", type=Path, help="optional path to save JSON report")
    args = p.parse_args()
    rep = validate(args.src_dir, full_scan=not args.quick)
    if args.json_out:
        import json
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    sys.exit(1 if rep["errors"] else 0)


if __name__ == "__main__":
    main()
