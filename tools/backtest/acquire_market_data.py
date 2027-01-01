#!/usr/bin/env python3
"""Phase 1: Acquire daily market data from external sources.

Data sources:
  - BaoStock (primary, stable): index daily data, market statistics
  - AkShare (secondary, broad): supplementary data, cross-validation

Output:
  - market_daily_returns.parquet: date, return (equal-weight market proxy)
  - market_daily_volume.parquet: date, volume
  - index_daily.parquet: date, index_code, close, return, volume
  - data_quality_report.json: cross-source validation results

Usage:
    python tools/backtest/acquire_market_data.py --start 2015-01-01 --end 2025-12-31
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

OUTPUT_DIR = REPO_ROOT / "tools" / "backtest" / "market_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Major A-share indices to fetch
INDICES = {
    "baostock": {
        "sh.000001": "SSE Composite (上证综指)",
        "sz.399001": "SZSE Component (深证成指)",
        "sh.000300": "CSI 300 (沪深300)",
        "sh.000905": "CSI 500 (中证500)",
        "sh.000852": "CSI 1000 (中证1000)",
        "sz.399006": "ChiNext (创业板指)",
    },
    "akshare": {
        "000001": "SSE Composite",
        "399001": "SZSE Component",
        "000300": "CSI 300",
        "000905": "CSI 500",
        "000852": "CSI 1000",
        "399006": "ChiNext",
    },
}


def fetch_baostock_index(code: str, start: str, end: str) -> pd.DataFrame | None:
    """Fetch index daily data from BaoStock."""
    try:
        import baostock as bs

        lg = bs.login()
        if lg.error_code != "0":
            print(f"  BaoStock login failed: {lg.error_msg}")
            return None

        rs = bs.query_history_k_data_plus(
            code,
            "date,code,open,high,low,close,preclose,volume,amount,pctChg",
            start_date=start,
            end_date=end,
            frequency="d",
            adjustflag="3",  # no adjustment for indices
        )

        if rs.error_code != "0":
            print(f"  BaoStock query failed for {code}: {rs.error_msg}")
            bs.logout()
            return None

        rows = []
        while rs.next():
            rows.append(rs.get_row_data())

        bs.logout()

        if not rows:
            return None

        df = pd.DataFrame(rows, columns=rs.fields)
        df["date"] = pd.to_datetime(df["date"])
        for col in ["open", "high", "low", "close", "preclose", "volume", "amount", "pctChg"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    except ImportError:
        print("  BaoStock not installed")
        return None
    except Exception as e:
        print(f"  BaoStock error for {code}: {e}")
        return None


def fetch_akshare_index(code: str, start: str, end: str) -> pd.DataFrame | None:
    """Fetch index daily data from AkShare."""
    try:
        import akshare as ak

        # AkShare uses different code format
        # For SSE indices: sh000001, for SZSE: sz399001
        if code.startswith("000") or code.startswith("399"):
            if code.startswith("000"):
                ak_code = f"sh{code}"
            else:
                ak_code = f"sz{code}"
        else:
            ak_code = code

        df = ak.index_zh_a_hist(
            symbol=ak_code,
            period="daily",
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
        )

        if df is None or len(df) == 0:
            return None

        df["date"] = pd.to_datetime(df["日期"])
        df = df.rename(columns={
            "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
            "成交量": "volume", "成交额": "amount", "振幅": "amplitude",
            "涨跌幅": "pct_chg", "涨跌额": "change",
        })

        return df[["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"]]

    except ImportError:
        print("  AkShare not installed")
        return None
    except Exception as e:
        print(f"  AkShare error for {code}: {e}")
        return None


def fetch_all_indices(start: str, end: str) -> dict[str, pd.DataFrame]:
    """Fetch all indices from both sources."""
    results = {"baostock": {}, "akshare": {}}

    print("\n=== Fetching from BaoStock ===")
    for code, name in INDICES["baostock"].items():
        print(f"  {name} ({code})...", end=" ")
        df = fetch_baostock_index(code, start, end)
        if df is not None and len(df) > 0:
            results["baostock"][code] = df
            print(f"OK ({len(df)} days)")
        else:
            print("FAILED")
        time.sleep(0.5)  # rate limiting

    print("\n=== Fetching from AkShare ===")
    for code, name in INDICES["akshare"].items():
        print(f"  {name} ({code})...", end=" ")
        df = fetch_akshare_index(code, start, end)
        if df is not None and len(df) > 0:
            results["akshare"][code] = df
            print(f"OK ({len(df)} days)")
        else:
            print("FAILED")
        time.sleep(1.0)  # rate limiting (AkShare is more aggressive)

    return results


def cross_validate_sources(results: dict) -> dict:
    """Cross-validate data from BaoStock vs AkShare."""
    report = {
        "timestamp": datetime.now().isoformat(),
        "sources": {},
        "overlapping_indices": [],
        "correlation_matrix": {},
        "discrepancies": [],
    }

    bs_data = results.get("baostock", {})
    ak_data = results.get("akshare", {})

    report["sources"]["baostock"] = {
        "n_indices": len(bs_data),
        "indices": list(bs_data.keys()),
    }
    report["sources"]["akshare"] = {
        "n_indices": len(ak_data),
        "indices": list(ak_data.keys()),
    }

    # Map codes between sources for comparison
    code_map = {
        "sh.000001": "000001",
        "sz.399001": "399001",
        "sh.000300": "000300",
        "sh.000905": "000905",
        "sh.000852": "000852",
        "sz.399006": "399006",
    }

    for bs_code, ak_code in code_map.items():
        if bs_code in bs_data and ak_code in ak_data:
            bs_df = bs_data[bs_code].copy()
            ak_df = ak_data[ak_code].copy()

            # Align by date
            bs_df["date"] = pd.to_datetime(bs_df["date"])
            ak_df["date"] = pd.to_datetime(ak_df["date"])

            merged = bs_df[["date", "close"]].merge(
                ak_df[["date", "close"]], on="date", suffixes=("_bs", "_ak")
            )

            if len(merged) > 10:
                # Compute return correlation
                bs_ret = merged["close_bs"].pct_change().dropna()
                ak_ret = merged["close_ak"].pct_change().dropna()

                # Align returns
                common_idx = bs_ret.index.intersection(ak_ret.index)
                if len(common_idx) > 10:
                    corr = np.corrcoef(
                        bs_ret.loc[common_idx], ak_ret.loc[common_idx]
                    )[0, 1]

                    # Price discrepancy
                    price_diff = (merged["close_bs"] - merged["close_ak"]).abs() / merged["close_bs"]
                    max_diff = price_diff.max()
                    mean_diff = price_diff.mean()

                    report["overlapping_indices"].append({
                        "bs_code": bs_code,
                        "ak_code": ak_code,
                        "n_overlapping_days": len(merged),
                        "return_correlation": float(corr),
                        "max_price_diff_pct": float(max_diff * 100),
                        "mean_price_diff_pct": float(mean_diff * 100),
                    })

                    report["correlation_matrix"][bs_code] = float(corr)

                    if max_diff > 0.01:  # >1% price difference
                        report["discrepancies"].append({
                            "index": bs_code,
                            "max_diff_pct": float(max_diff * 100),
                            "mean_diff_pct": float(mean_diff * 100),
                            "severity": "high" if max_diff > 0.05 else "moderate",
                        })

    return report


def build_market_proxy(results: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build equal-weight market return and volume proxy from index data."""
    bs_data = results.get("baostock", {})

    if not bs_data:
        return pd.DataFrame(), pd.DataFrame()

    # Use CSI 300 + CSI 500 + CSI 1000 as market proxy
    # (large + mid + small cap representation)
    proxy_indices = ["sh.000300", "sh.000905", "sh.000852"]
    available = [c for c in proxy_indices if c in bs_data]

    if not available:
        available = list(bs_data.keys())[:3]

    all_returns = []
    all_volumes = []

    for code in available:
        df = bs_data[code].copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        df["return"] = df["close"].pct_change()
        all_returns.append(df[["date", "return"]].rename(columns={"return": f"ret_{code}"}))
        all_volumes.append(df[["date", "volume"]].rename(columns={"volume": f"vol_{code}"}))

    # Merge all returns
    returns_df = all_returns[0]
    for df in all_returns[1:]:
        returns_df = returns_df.merge(df, on="date", how="outer")
    returns_df = returns_df.sort_values("date")

    # Equal-weight market return
    ret_cols = [c for c in returns_df.columns if c.startswith("ret_")]
    returns_df["market_return"] = returns_df[ret_cols].mean(axis=1)
    returns_df["market_return_std"] = returns_df[ret_cols].std(axis=1)

    # Merge all volumes
    volume_df = all_volumes[0]
    for df in all_volumes[1:]:
        volume_df = volume_df.merge(df, on="date", how="outer")
    volume_df = volume_df.sort_values("date")

    vol_cols = [c for c in volume_df.columns if c.startswith("vol_")]
    volume_df["market_volume"] = volume_df[vol_cols].sum(axis=1)

    return returns_df[["date", "market_return", "market_return_std"]], volume_df[["date", "market_volume"]]


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=str, default="2015-01-01")
    parser.add_argument("--end", type=str, default="2025-12-31")
    args = parser.parse_args()

    print("=" * 70)
    print("  Phase 1: Market Data Acquisition")
    print(f"  Period: {args.start} to {args.end}")
    print("=" * 70)

    # Fetch from both sources
    results = fetch_all_indices(args.start, args.end)

    # Cross-validate
    print("\n=== Cross-Validation ===")
    report = cross_validate_sources(results)

    print(f"\n  BaoStock: {report['sources']['baostock']['n_indices']} indices")
    print(f"  AkShare:  {report['sources']['akshare']['n_indices']} indices")
    print(f"  Overlapping: {len(report['overlapping_indices'])} indices")

    for ov in report["overlapping_indices"]:
        corr = ov["return_correlation"]
        max_diff = ov["max_price_diff_pct"]
        status = "✅" if corr > 0.99 and max_diff < 1.0 else "⚠️"
        print(f"  {status} {ov['bs_code']}: corr={corr:.4f}, max_diff={max_diff:.2f}%")

    if report["discrepancies"]:
        print(f"\n  ⚠️ Discrepancies found:")
        for d in report["discrepancies"]:
            print(f"    {d['index']}: max_diff={d['max_diff_pct']:.2f}% ({d['severity']})")

    # Build market proxy
    print("\n=== Building Market Proxy ===")
    returns_df, volume_df = build_market_proxy(results)

    if len(returns_df) > 0:
        print(f"  Market returns: {len(returns_df)} days")
        print(f"  Date range: {returns_df['date'].min()} to {returns_df['date'].max()}")
        print(f"  Mean daily return: {returns_df['market_return'].mean():.6f}")
        print(f"  Daily vol: {returns_df['market_return'].std():.6f}")

        # Save
        returns_df.to_parquet(OUTPUT_DIR / "market_daily_returns.parquet", index=False)
        print(f"  Saved: {OUTPUT_DIR / 'market_daily_returns.parquet'}")

    if len(volume_df) > 0:
        print(f"  Market volume: {len(volume_df)} days")
        volume_df.to_parquet(OUTPUT_DIR / "market_daily_volume.parquet", index=False)
        print(f"  Saved: {OUTPUT_DIR / 'market_daily_volume.parquet'}")

    # Save all index data
    for source, indices in results.items():
        for code, df in indices.items():
            safe_code = code.replace(".", "_")
            df.to_parquet(OUTPUT_DIR / f"index_{source}_{safe_code}.parquet", index=False)

    # Save report
    with open(OUTPUT_DIR / "data_quality_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Quality report: {OUTPUT_DIR / 'data_quality_report.json'}")

    print("\n" + "=" * 70)
    print("  Phase 1 Complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
