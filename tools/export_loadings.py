#!/usr/bin/env python3
"""Export factor loadings b_psi(z_i, h) and label-free beta estimates (paper Appendix F, Tables 13-14, PDF p. 23).

Fills a repo gap: official `tools.eval_jepa_probe embed` only exports encoder states, not `b_psi(z_i, h)`.

Outputs in --out-dir:
  - loadings-h<H>.npz: keys `symbol`, `date`, `loading` [N, D] (float16), `decision_time`.
      Usable directly with official probe, e.g. (reproduces Table 13 rows 2-3):
      python -m tools.eval_jepa_probe probe --embeddings <run>/probe/embeddings.npz \
        --extra <out>/loadings-h240.npz --labels <labels.parquet> \
        --tasks beta_20d --features loading,online+loading
  - label-free-beta-h<H>.parquet: (symbol, date, raw_beta, cv, scaled_beta) for every embedded (stock, date).
  - label-free-beta-h<H>.json (only with --labels): test-period (2023-01-01..2026-01-01) daily RankIC of
      raw_beta, cv, scaled_beta against beta_20d, plus pooled all-date RankIC (matching `Days.corr` >=20 rule).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mc_jepa.models  # noqa: E402,F401
from mc_jepa.datasets.v3.series_dataset import StockSeriesDataset  # noqa: E402
from mc_jepa.datasets.v4.series_dataset import StockSeriesDatasetV4  # noqa: E402
from mc_jepa.trainer.panel_jepa_trainer import _is_v4_prefix, series_collate_fn  # noqa: E402


def spearman_by_date(df: pd.DataFrame, score_col: str, label_col: str = "beta_20d", min_stocks: int = 20) -> tuple[float, int]:
    ics = []
    for _, g in df[[score_col, label_col]].dropna().groupby(level=0):
        if len(g) < min_stocks:
            continue
        r1 = g[score_col].rank(method="average").to_numpy()
        r2 = g[label_col].rank(method="average").to_numpy()
        if np.std(r1) > 0 and np.std(r2) > 0:
            ics.append(float(np.corrcoef(r1, r2)[0, 1]))
    return (float(np.mean(ics)) if ics else float("nan"), len(ics))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True, help="<run_dir>/global_step_N directory")
    ap.add_argument("--prefix", required=True, help="v3 or v4 mmap prefix (full 2015-2025 range)")
    ap.add_argument("--horizon", type=int, default=240, help="bar horizon of loading vector (paper uses 240)")
    ap.add_argument("--decision-time", type=int, default=150000, help="HHMMSS decision time (default 150000, matching embed)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--labels", type=Path, help="labels.parquet produced by official `eval_jepa_probe labels`")
    ap.add_argument("--start", type=int, default=20190101)
    ap.add_argument("--end", type=int, default=20260101)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    run_config = OmegaConf.load(args.checkpoint.parent / "config.yaml")
    model = AutoModel.from_pretrained(args.checkpoint)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    if model.loadings_out is None:
        raise SystemExit("checkpoint is not a factor-predictor model (model.loadings_out is None)")
    if model.config.use_peer_context:
        raise SystemExit("use_peer_context=True requires peer stock_inputs; this exporter expects peer-free factor models")
    if args.horizon not in list(model.config.horizons):
        raise SystemExit(f"--horizon {args.horizon} not in model.config.horizons {list(model.config.horizons)}")
    h_idx = list(model.config.horizons).index(args.horizon)
    D = model.config.hidden_size
    K = model.config.condition_dim

    # Per-stock windows identical to `eval_jepa_probe` (lookahead=0); supports v3 and v4 mmap prefixes.
    dataset_cls = StockSeriesDatasetV4 if _is_v4_prefix(args.prefix) else StockSeriesDataset
    dataset = dataset_cls(
        data_prefix=args.prefix,
        features=list(run_config.data.features),
        lookback=run_config.data.lookback,
        times_of_day=[args.decision_time],
        start_timestamp=args.start * 1_000_000,
        end_timestamp=args.end * 1_000_000,
        daily_dir=run_config.data.get("daily_dir"),
        daily_lookback=run_config.model.get("daily_lookback", 0),
        daily_feature_set=run_config.model.get("daily_feature_set", "features-1"),
        fund_path=run_config.data.get("fund_path"),
        fund_columns=None if run_config.data.get("fund_columns") is None else list(run_config.data.fund_columns),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                        collate_fn=series_collate_fn)
    device = next(model.parameters()).device
    close_idx = list(dataset.features).index("close")

    loadings, cv_list, dates, syms = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            ctx = batch["context"].to(device)  # [B, 1, L, F] (already context z-scored by dataset)
            mask = batch["symbol_mask"].to(device)
            daily = batch["daily"].to(device) if "daily" in batch else None
            fund = (
                batch["fund"].to(device)
                if "fund" in batch and getattr(model.config, "fund_features", 0) > 0
                else None
            )
            mean_b = batch["mean"].to(device)
            std_b = batch["std"].to(device)
            # same online encoder states as compute_embeddings: model.encode(...)[0][:, 0]
            z = model.encode(ctx, mask, mean=mean_b, std=std_b, daily=daily, fund=fund)[0][:, 0]  # [B, D]
            B = z.shape[0]
            z_exp = z[:, None].expand(B, len(model.config.horizons), D)
            hz = model.horizon_embeddings.weight[None].expand(B, -1, -1)
            if model.factor_loadings is not None:  # factor_loadings="mlp"
                pred_out = model.factor_loadings(z_exp, hz)
                raw = model.loadings_out(pred_out)  # [B, H, D*K]
            else:  # factor_loadings="linear": loadings_out is ModuleList of per-horizon Linear(D, D*K)
                raw = torch.stack([layer(z) for layer in model.loadings_out], dim=1)  # [B, H, D*K]
            b = raw[:, h_idx].reshape(B, D, K)  # [B, D, K]
            # for K=1 this is exactly [B, D]; for K>1 keep flattened projection per factor separately
            loadings.append(b.reshape(B, D * K).float().cpu().numpy().astype(np.float16))
            # CV computed on de-normalized raw close window, identical to eval_jepa_probe.handcrafted
            mean_c = batch["mean"][:, 0, close_idx].to(device)
            std_c = batch["std"][:, 0, close_idx].to(device)
            raw_close = ctx[:, 0, :, close_idx] * std_c[:, None] + mean_c[:, None]
            cv = (raw_close.std(dim=1, unbiased=False) / raw_close.mean(dim=1).clamp_min(1e-6)).cpu().numpy()
            cv_list.append(cv)
            dates.append((batch["timestamp"] // 1_000_000).numpy())
            syms.append(batch["symbol_ids"][:, 0].numpy())

    all_dates = np.concatenate(dates).astype(np.int32)
    all_syms = np.asarray(dataset.data.symbols)[np.concatenate(syms)]
    all_b = np.concatenate(loadings)
    all_cv = np.concatenate(cv_list)

    # raw projection onto date-mean loading: <b_i, b_bar> / ||b_bar||^2 (Table 14; paper text uses vector b_i)
    raw_beta = np.zeros(len(all_dates), dtype=np.float64)
    for d in np.unique(all_dates):
        idx = np.flatnonzero(all_dates == d)
        b_day = all_b[idx].astype(np.float64)
        # if K>1, project on concatenated mean (K=1 reproduces paper exactly)
        b_bar = b_day.mean(axis=0)
        denom = float(b_bar @ b_bar)
        raw_beta[idx] = (b_day @ b_bar) / max(denom, 1e-12)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.out_dir / f"loadings-h{args.horizon}.npz"
    np.savez_compressed(
        npz_path,
        symbol=all_syms, date=all_dates, loading=all_b, decision_time=np.asarray(args.decision_time),
    )
    df = pd.DataFrame({
        "symbol": all_syms, "date": all_dates, "raw_beta": raw_beta,
        "cv": all_cv, "scaled_beta": raw_beta * all_cv,
    })
    df.to_parquet(args.out_dir / f"label-free-beta-h{args.horizon}.parquet", index=False)
    print(f"-> {npz_path} and label-free parquet ({len(df)} rows)")

    if args.labels:
        lab = pd.read_parquet(args.labels, columns=["symbol", "date", "beta_20d"])
        m = df.merge(lab, on=["symbol", "date"], how="left")
        test = m[(m["date"] >= 20230101) & (m["date"] < 20260101)]
        out = {}
        for name, sub in (("test_2023_2025", test), ("all_embedded_dates", m)):
            out[name] = {}
            for col in ("raw_beta", "cv", "scaled_beta"):
                set_idx = sub.set_index("date")
                ric, ndays = spearman_by_date(set_idx, col)
                out[name][col] = {"rank_ic": ric, "n_days_ge20": ndays}
        (args.out_dir / f"label-free-beta-h{args.horizon}.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
