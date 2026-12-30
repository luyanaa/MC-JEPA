#!/usr/bin/env python3
"""Paired Newey-West significance test on daily test RankIC (paper Appendix E, PDF pp. 18 & 22).

Paper protocol:
  1. For each seed, compute daily test RankIC (Spearman with average ties, days with >=20 finite stocks).
  2. Average the daily RankIC across the (3) seeds of each method, then take the daily difference d_t.
  3. Two-sided Newey-West t-statistic of mean(d_t), Bartlett kernel, lag L = max(h, 6) trading days:
     L = 20 for Ret 20d / Beta 20d (h=20), L = 6 otherwise (automatic floor(4*(T/100)^(2/9)) at T~720 is 6).

IMPORTANT: run official `tools.eval_jepa_probe probe ... --all-preds` so that prediction parquet files
are saved for ALL targets (by default beta_20d / volume / volatility / minute predictions are NOT saved).

Usage (repeat --a-seed / --b-seed per seed; one prediction parquet per run & target):
  python paired_nw_test.py \
    --task beta_20d --horizon-days 20 \
    --a-seed runs/mc_jepa_s666/probe/pred-beta_20d-online-test.parquet \
    --a-seed runs/mc_jepa_s667/probe/pred-beta_20d-online-test.parquet \
    --a-seed runs/mc_jepa_s668/probe/pred-beta_20d-online-test.parquet \
    --b-seed runs/panel_jepa_l0_s666/probe/pred-beta_20d-online-test.parquet ...
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def daily_rank_ic(pred: np.ndarray, label: np.ndarray, date: np.ndarray, min_stocks: int = 20) -> pd.Series:
    df = pd.DataFrame({"date": date, "pred": pred, "label": label}).dropna()
    out = {}
    for d, g in df.groupby("date", sort=True):
        if len(g) < min_stocks:
            continue
        r = g["pred"].rank(method="average").to_numpy()
        y = g["label"].rank(method="average").to_numpy()
        if np.std(r) == 0 or np.std(y) == 0:
            continue
        out[int(d)] = float(np.corrcoef(r, y)[0, 1])
    return pd.Series(out, dtype=np.float64)


def series_from_parquet(path: Path, min_stocks: int = 20) -> pd.Series:
    df = pd.read_parquet(path, columns=["symbol", "date", "pred", "label"])
    return daily_rank_ic(df["pred"].to_numpy(), df["label"].to_numpy(), df["date"].to_numpy(), min_stocks)


def newey_west_mean_test(diff: np.ndarray, lags: int) -> dict:
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < max(10, 2 * lags + 2):
        raise ValueError(f"too few overlapping days T={T} for lags={lags}")
    mu = float(d.mean())
    e = d - mu
    # gamma_l with 1/T normalization (standard Bartlett HAC)
    gamma0 = float(e @ e / T)
    lrv = gamma0
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        gamma_l = float(e[l:] @ e[:-l] / T)
        lrv += 2.0 * w * gamma_l
    lrv = max(lrv, 0.0)
    se = math.sqrt(lrv / T)
    t_stat = mu / se if se > 0 else (math.inf if mu > 0 else -math.inf if mu < 0 else 0.0)
    naive_se = math.sqrt(gamma0 / T)
    return {
        "T_days": T,
        "mean_daily_diff": mu,
        "lrv": lrv,
        "lrv_over_naive_var": (lrv / gamma0) if gamma0 > 0 else float("nan"),
        "nw_se": se,
        "naive_t": mu / naive_se if naive_se > 0 else float("nan"),
        "nw_t": t_stat,
        "p_two_sided_normal": float(2 * stats.norm.sf(abs(t_stat))),
        "p_two_sided_t_T_minus_1": float(2 * stats.t.sf(abs(t_stat), df=T - 1)),
    }


def auto_lags(T: int) -> int:
    return int(math.floor(4 * (T / 100.0) ** (2 / 9)))


def compare_seeds(a_paths: list[Path], b_paths: list[Path], lags: int | None, min_stocks: int = 20) -> dict:
    a_ser = [series_from_parquet(p, min_stocks) for p in a_paths]
    b_ser = [series_from_parquet(p, min_stocks) for p in b_paths]
    df_a = pd.concat(a_ser, axis=1, join="inner").mean(axis=1)
    df_b = pd.concat(b_ser, axis=1, join="inner").mean(axis=1)
    both = pd.concat([df_a, df_b], axis=1, join="inner").dropna()
    diff = (both.iloc[:, 0] - both.iloc[:, 1]).to_numpy()
    L = lags if lags is not None else auto_lags(len(diff))
    res = newey_west_mean_test(diff, L)
    # per-seed-pair consistency (paper counts seeds where MC-JEPA beats other at same seed)
    pair_wins = None
    if len(a_ser) == len(b_ser):
        wins = 0
        for sa, sb in zip(a_ser, b_ser):
            ab = pd.concat([sa, sb], axis=1, join="inner").dropna()
            wins += int((ab.iloc[:, 0] > ab.iloc[:, 1]).mean() > 0.5)
        pair_wins = wins
    res.update({
        "n_seeds_a": len(a_ser), "n_seeds_b": len(b_ser), "lags": L, "pair_wins_a_better": pair_wins,
        "method_a_rank_ic": float(both.iloc[:, 0].mean()), "method_b_rank_ic": float(both.iloc[:, 1].mean()),
    })
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a-seed", action="append", type=Path, required=True, help="prediction parquet of method A (repeat)")
    p.add_argument("--b-seed", action="append", type=Path, required=True, help="prediction parquet of method B (repeat)")
    p.add_argument("--task", default="custom")
    p.add_argument("--horizon-days", type=int, default=None, help="label span h in trading days (20 for Ret20d/Beta20d)")
    p.add_argument("--lags", type=int, default=None, help="explicit NW lags; overrides --horizon-days/auto")
    p.add_argument("--min-stocks", type=int, default=20)
    p.add_argument("--json-out", type=Path)
    args = p.parse_args()
    lags = args.lags if args.lags is not None else (max(args.horizon_days, 6) if args.horizon_days is not None else None)
    res = compare_seeds(args.a_seed, args.b_seed, lags, args.min_stocks)
    res["task"] = args.task
    text = json.dumps(res, indent=2)
    print(text)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text)


if __name__ == "__main__":
    main()
