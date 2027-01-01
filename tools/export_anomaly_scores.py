#!/usr/bin/env python3
"""Export per-sample anomaly scores from a trained MC-JEPA checkpoint.

ZERO-MODIFICATION: This script does NOT modify any MC-JEPA model code.
It loads a frozen checkpoint and reconstructs the internal predictions by
calling the model's public submodules directly (encoder, target_encoder,
stock_predictor, factor_loadings, loadings_out, condition_proj).

For each (stock, decision_time, horizon):

    A^U    = mean_d( (û^U_{i,h,d} - û_std_{i,h,d})^2 )  (unconditional JEPA error)
    A^C    = mean_d( (û^C_{i,h,d} - û_std_{i,h,d})^2 )  (conditional JEPA error)

Condition decomposition (v2):
    e_U = u - û^U          unconditional error vector
    d   = û^C - û^U        condition correction vector

    condition_gain      = A^U - A^C = (2 e_U^T d - ||d||^2) / D
    condition_magnitude = ||d||^2 / D
    condition_alignment = e_U^T d / (||e_U|| ||d|| + ε)
    explained           = (A^U - A^C) / max(A^U, ε)   (signed, can be negative)

SEMANTIC NOTES (v2 corrected):
    - condition_gain > 0: market condition REDUCED error (common shock explained)
    - condition_gain < 0: market condition INCREASED error (condition degradation)
    - A^C (conditional_error): residual UNEXPLAINED error — true idiosyncratic
      anomaly candidate. NOT "market_surprise".
    - A^U - A^C is NOT "idiosyncratic_surprise" — it is the condition's
      error reduction. The v1 naming was semantically inverted.

TEMPORAL VISIBILITY (v2):
    Each row exports both prediction_time and available_at timestamps.
    The anomaly score for horizon h with target_block_len L can only be
    computed after the target block [t+h, t+h+L) fully arrives.

    available_at = prediction_at + (h + L - 1) bars

    Downstream aggregation MUST use available_at, NOT prediction date/time,
    to avoid look-ahead bias. For h=240, L=30, the score is not available
    until 269 bars after the prediction time — potentially the next trading day.

Usage:
    python -m tools.export_anomaly_scores \
        --checkpoint experiments/<run>/global_step_20000 \
        --prefix /path/to/mmap-v4/1min/all-ohlcv \
        --out var/anomaly/scores.parquet \
        --start 20230101 --end 20260101 \
        --decision-times 100000,110000,140000,150000

Output parquet columns:
    symbol, date, time, horizon,
    prediction_at, target_end_bar_offset, available_bar_offset,
    a_u, a_c, condition_gain, condition_magnitude, condition_alignment,
    explained, u_norm_sq, pred_norm_sq
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mc_jepa.models  # noqa: F401,E402
from mc_jepa.datasets.v4.panel_dataset import CrossSectionPanelDataset  # noqa: E402
from transformers import AutoConfig, AutoModel  # noqa: E402


def _no_autocast(device: torch.device):
    from contextlib import nullcontext
    return torch.autocast(device_type=device.type, enabled=False) if device.type in ("cuda", "cpu") else nullcontext()


def _validate_export_config(model) -> None:
    """Fail fast on configurations this export script does NOT implement.

    P0 fix: the old code silently produced wrong scores for unsupported
    configurations — e.g. market_condition="peer_attn" left ``condition``
    as None, yielding a_c == a_u and explained == 0 with no error.
    Better to raise than to emit plausible-looking garbage.

    Supported (matching forward() semantics replicated here):
      - market_condition == "loo_mean"
      - condition_predictor in {"factor", ...} (factor path implemented)
      - target_mode == "single"
      - no daily_lookback / fund_features (encoder inputs not replicated)
    """
    config = model.config

    mc = getattr(config, "market_condition", "loo_mean")
    if mc != "loo_mean":
        raise NotImplementedError(
            f"export_anomaly_scores only implements market_condition='loo_mean'; "
            f"checkpoint has {mc!r}. For 'peer_attn' the condition requires "
            f"_peer_attention over target-encoded context keys/values, which is "
            f"not replicated here. Silent fallback would produce a_c == a_u."
        )

    tm = getattr(config, "target_mode", "single")
    if tm != "single":
        raise NotImplementedError(
            f"export_anomaly_scores only implements target_mode='single'; "
            f"checkpoint has {tm!r}. In factorized mode stock_pred predicts a "
            f"residual, not u_valid, so A^U/A^C would be computed against the "
            f"wrong target."
        )

    if getattr(config, "daily_lookback", 0) and config.daily_lookback > 0:
        raise NotImplementedError(
            "checkpoint uses daily_lookback>0 (daily-bar encoder input); "
            "this export script does not replicate the daily input path."
        )
    if getattr(config, "fund_features", 0) and config.fund_features > 0:
        raise NotImplementedError(
            "checkpoint uses fund_features>0 (fundamental encoder input); "
            "this export script does not replicate the fund input path."
        )

    # P0 fix: running target stats MUST be initialized. Otherwise eval-mode
    # _target_stats falls back to per-micro-batch live mean/var and scores
    # drift with batch composition.
    if not bool(getattr(model, "target_stats_initialized", False)):
        raise RuntimeError(
            "model.target_stats_initialized is False. In eval mode _target_stats "
            "would fall back to per-batch live moments, making scores depend on "
            "batch composition. Refusing to export."
        )


@torch.no_grad()
def compute_anomaly_scores_for_batch(
    model,
    context: torch.Tensor,
    future: torch.Tensor,
    symbol_mask: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    score_all: bool = True,
    use_bf16: bool = False,
) -> dict[str, torch.Tensor]:
    """Reconstruct internal predictions and compute per-sample anomaly scores.

    This replicates the forward pass of QTSMFJepaModel with
    market_condition="loo_mean" and condition_predictor="factor"
    WITHOUT calling model.forward(). Instead it calls the submodules
    directly, which are all publicly accessible.

    Args:
        model: QTSMFJepaModel (frozen, eval mode).
        context: [B, N, lookback, F]
        future: [B, N, lookahead, F]
        symbol_mask: [B, N] bool
        mean, std: [B, N, F] context normalization stats
        device: torch device
        score_all: if True (default for post-hoc analysis), score EVERY real stock
            in ``symbol_mask`` (``enc_mask = mask``). If False, restrict online
            encoding/scoring to ``model._context_subset(mask)`` (the first
            ``context_symbols`` stocks per panel in eval mode), matching forward()
            in eval mode on the scored subset. The LOO market condition always
            pools over all real stocks in ``symbol_mask``, identical to forward().
        use_bf16: run encoder/predictors under CUDA bfloat16 autocast to match
            training forward numerics (losses are always computed in fp32).

    Returns:
        Dict with per-sample tensors:
            a_u: [S, H] unconditional squared error
            a_c: [S, H] conditional squared error
            u_norm_sq: [S, H] standardized target mean-square
            pred_norm_sq: [S, H] unconditional prediction mean-square
            batch_idx: [S] batch row index for each scored stock
            enc_pos: [S] panel slot index for each scored stock
    """
    config = model.config
    _validate_export_config(model)
    B, N = context.shape[:2]
    mask = symbol_mask.bool()
    H = len(config.horizons)
    D = config.hidden_size

    model.eval()

    enc_mask = mask if score_all else (model._context_subset(mask) if hasattr(model, "_context_subset") else mask)

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16 and device.type == "cuda"
        else _no_autocast(device)
    )

    with amp_ctx:
        # --- Step 1: Encode context with online encoder → z_i ---
        scale = None
        if config.scale_token:
            from mc_jepa.models.qtsmfjepa.modeling_qtsmfjepa import scale_features
            scale = scale_features(mean, std)

        z = model._encode_panel(model.encoder, context, enc_mask, scale)  # [B, N, D]
        mixed = model.mix(z, enc_mask)  # [B, N, D]

        # --- Step 2: Encode future blocks with target encoder → u_{i,h} ---
        # Target encoder always runs over `mask` (full panel pool), as in forward().
        model.target_encoder.eval()
        blocks = model._future_blocks(future, context)  # [B, N, H, Delta, F]

        block_scale = None
        if config.scale_token and config.target_scale == "context":
            from mc_jepa.models.qtsmfjepa.modeling_qtsmfjepa import scale_features
            block_scale = scale_features(mean, std)[:, :, None].expand(-1, -1, blocks.shape[2], -1)
        elif config.scale_token:
            block_scale = model._block_scale(blocks, mean, std)

        target_input = blocks
        if config.target_norm == "self":
            target_input = model._self_normalize(blocks, std)

        u = model._encode_panel(model.target_encoder, target_input, mask, block_scale).float()  # [B, N, H, D]

        counts = mask.sum(dim=1).clamp_min(1)[:, None, None]  # [B, 1, 1]
        common = u.sum(dim=1) / counts  # [B, H, D]

        batch_idx = enc_mask.nonzero(as_tuple=True)[0]  # [S]
        enc_pos = enc_mask.nonzero(as_tuple=True)[1]   # [S]
        u_valid = u[enc_mask]  # [S, H, D]
        S = u_valid.shape[0]

        # --- Step 3: LOO market condition (delegates to model's own implementation) ---
        condition = None
        if config.market_condition == "loo_mean":
            condition = model._market_condition(u, u_valid, common, counts, batch_idx)

        # --- Step 4 & 5: Predictions (unconditional and conditional) ---
        horizon_emb = model.horizon_embeddings.weight  # [H, D]
        horizon_expanded = horizon_emb[None].expand(S, -1, -1)  # [S, H, D]
        stock_inputs = [mixed[enc_mask][:, None].expand(S, H, -1)]  # [S, H, D]
        if config.use_peer_context and model.peer_pooler is not None:
            # P0 fix: forward() calls encode(context, enc_mask) which pools
            # with enc_mask — NOT the full mask. Using the full mask here
            # polluted the softmax denominator with zero-encoded slots when
            # score_all=False (z is only encoded on enc_mask).
            _, peers = model._pool(z, enc_mask)
            stock_inputs.append(peers[enc_mask][:, None].expand(S, H, -1))

        stock_pred_cond = None
        is_factor = condition is not None and config.condition_predictor == "factor"
        if is_factor:
            factors = model.condition_proj(condition.to(stock_inputs[0].dtype))  # [S, H, K]
            K = factors.shape[-1]
            if model.factor_loadings is None:
                loadings = torch.stack(
                    [out(stock_inputs[0][:, 0]) for out in model.loadings_out], dim=1
                )
            else:
                loadings = model.loadings_out(
                    model.factor_loadings(*stock_inputs, horizon_expanded)
                )
            exposure = (loadings.view(S, H, -1, K) @ factors[..., None]).squeeze(-1)
            stock_pred = model.stock_predictor(*stock_inputs, horizon_expanded)
            stock_pred_cond = (stock_pred.detach() if config.factor_stop_base else stock_pred) + exposure
        else:
            if condition is not None and model.cond_stock_predictor is not None:
                projected = model.condition_proj(condition.to(stock_inputs[0].dtype))
                stock_pred_cond = model.cond_stock_predictor(
                    *stock_inputs, projected, horizon_expanded
                )
            elif condition is not None:
                projected = model.condition_proj(condition.to(stock_inputs[0].dtype))
                stock_pred_cond = model.stock_predictor(
                    *stock_inputs, projected, horizon_expanded
                )
                stock_inputs.append(torch.zeros_like(projected))
            stock_pred = model.stock_predictor(*stock_inputs, horizon_expanded)

    # --- Step 6: Per-sample squared errors in standardized space (fp32, no autocast) ---
    with _no_autocast(device):
        stock_mean, stock_var = model._target_stats("stock", u_valid)  # running moments in eval
        stock_scale = (stock_var.sum(dim=-1).clamp_min(1e-6) / D).sqrt()[:, None]  # [H, 1]
        u_std = (u_valid.float() - stock_mean) / stock_scale  # [S, H, D]

        stock_pred_f = stock_pred.float()
        a_u = (stock_pred_f - u_std).square().mean(dim=-1)  # [S, H]
        if stock_pred_cond is not None:
            stock_pred_cond_f = stock_pred_cond.float()
            a_c = (stock_pred_cond_f - u_std).square().mean(dim=-1)  # [S, H]
        else:
            stock_pred_cond_f = stock_pred_f
            a_c = a_u.clone()

        u_norm_sq = u_std.square().mean(dim=-1)  # [S, H]
        pred_norm_sq = stock_pred_f.square().mean(dim=-1)  # [S, H]

        # --- Condition decomposition (v2) ---
        # e_U = u - û_U  (unconditional error vector)
        # d   = û_C - û_U  (condition correction vector)
        #
        # A^U       = ||e_U||^2 / D
        # A^C       = ||e_U - d||^2 / D
        # A^U - A^C = (2 e_U^T d - ||d||^2) / D
        # M         = ||d||^2 / D                    (condition magnitude)
        # Alignment = e_U^T d / (||e_U|| ||d|| + ε)  (direction consistency)
        e_U = u_std - stock_pred_f                          # [S, H, D]
        d = stock_pred_cond_f - stock_pred_f                # [S, H, D]

        condition_magnitude = d.square().mean(dim=-1)       # [S, H] = ||d||^2 / D

        e_U_norm = e_U.norm(dim=-1)                          # [S, H]
        d_norm = d.norm(dim=-1)                              # [S, H]
        dot_product = (e_U * d).sum(dim=-1)                 # [S, H]
        condition_alignment = dot_product / (e_U_norm * d_norm + 1e-10)  # [S, H]

    return {
        "a_u": a_u,
        "a_c": a_c,
        "u_norm_sq": u_norm_sq,
        "pred_norm_sq": pred_norm_sq,
        "condition_magnitude": condition_magnitude,
        "condition_alignment": condition_alignment,
        "batch_idx": batch_idx,
        "enc_pos": enc_pos,
        "u_valid": u_valid,
        "stock_pred": stock_pred,
        "stock_pred_cond": stock_pred_cond,
    }


def export_anomaly_scores(
    checkpoint: Path,
    prefix: str,
    out_path: Path,
    start: int = 20230101,
    end: int = 20260101,
    decision_times: list[int] | None = None,
    batch_size: int = 8,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    max_symbols: int | None = None,
    min_symbols: int | None = None,
    seed: int | None = None,
    span_ratio: float | None = None,
    symbol_major_dir: str | None = None,
    score_all: bool = True,
    use_bf16: bool = True,
    num_workers: int = 2,
    feature_set: list[str] | None = None,
    max_panels: int | None = None,
) -> pd.DataFrame:
    """Export anomaly scores for (stock, decision_time, horizon) tuples.

    Args:
        checkpoint: path to global_step_N directory.
        prefix: v4 mmap dataset prefix.
        out_path: output parquet path.
        start, end: date range as YYYYMMDD ints.
        decision_times: list of HHMMSS decision times (None = use config default).
        batch_size: panels per batch.
        device: torch device.
        max_symbols: max stocks per panel (subsampled deterministically; <=0 or None
            falls back to cfg data.train.max_symbols, pass -1 with explicit 0 semantics
            via max_symbols_all=True if all eligible stocks are wanted). Defaults to
            cfg ``data.train.max_symbols`` (32) when None.
        min_symbols: minimum eligible stocks per panel (default cfg ``data.min_symbols``).
        seed: deterministic subsample seed (default cfg ``data.seed``).
        span_ratio: span ratio (default cfg ``data.span_ratio`` or 1.0).
        symbol_major_dir: optional symbol-major mirror dir for fast contiguous reads.
        score_all: score all stocks in each panel (True) or only ``context_symbols`` subset (False).
        use_bf16: use bf16 autocast on CUDA (matches training forward).
        num_workers: DataLoader workers.
        max_panels: optional cap on number of decision timestamps (for quick smoke runs).

    Returns:
        DataFrame with anomaly scores.
    """
    device = torch.device(device)
    checkpoint = Path(checkpoint)

    # Prefer config.yaml next to run root, fallback to the one inside checkpoint dir
    cfg = None
    for config_path in (checkpoint / "config.yaml", checkpoint.parent / "config.yaml"):
        if config_path.exists():
            cfg = OmegaConf.load(config_path)
            break

    model = AutoModel.from_pretrained(checkpoint).to(device)
    model.eval()
    config = model.config

    if feature_set is None:
        if cfg is not None and "data" in cfg and "features" in cfg.data:
            feature_set = list(cfg.data.features)
        else:
            feature_set = ["open", "high", "low", "close", "volume"]

    lookback = int(cfg.data.lookback) if cfg is not None else 960
    lookahead = config.lookahead
    if min_symbols is None:
        min_symbols = int(cfg.data.min_symbols) if cfg is not None and "min_symbols" in cfg.data else 50
    if seed is None:
        seed = int(cfg.data.seed) if cfg is not None and "seed" in cfg.data else 666
    if span_ratio is None:
        span_ratio = float(cfg.data.get("span_ratio", 1.0)) if cfg is not None else 1.0
    if max_symbols is None:
        max_symbols = int(cfg.data.train.max_symbols) if cfg is not None and "train" in cfg.data and cfg.data.train.get("max_symbols") else 32
    max_symbols_arg = None if max_symbols == 0 else int(max_symbols)
    if symbol_major_dir is None and cfg is not None and cfg.data.get("symbol_major_dir"):
        symbol_major_dir = str(cfg.data.symbol_major_dir)

    if decision_times is None:
        if cfg is not None and "data" in cfg and "times_of_day" in cfg.data:
            decision_times = list(cfg.data.times_of_day)
        else:
            decision_times = [150000]

    print(f"Model: hidden={config.hidden_size}, horizons={config.horizons}, "
          f"block_len={config.target_block_len}, condition={config.market_condition}, "
          f"predictor={config.condition_predictor}, target_stats_init={bool(model.target_stats_initialized)}")
    print(f"Data: lookback={lookback}, lookahead={lookahead}, features={feature_set}, span_ratio={span_ratio}")
    print(f"Sampling: max_symbols={max_symbols_arg}, min_symbols={min_symbols}, seed={seed}, score_all={score_all}, bf16={use_bf16 and device.type=='cuda'}")
    print(f"Decision times: {decision_times}")
    print(f"Date range: {start}..{end}, symbol_major_dir={symbol_major_dir}")

    target_block_len = int(config.target_block_len)
    # P0 fix: target_window determines the available-bar offset formula.
    #   "block" (default): target block = bars [t+h, t+h+L)  → last bar t+h+L-1
    #   "end":             target block = bars [t+h-L+1, t+h] → last bar t+h
    # The old code always used the "block" formula, over-counting by L-1
    # bars for "end" checkpoints.
    target_window = getattr(config, "target_window", "block")

    def _available_bar_offset(h: int) -> int:
        if target_window == "end":
            return int(h)
        return int(h) + target_block_len - 1

    dataset = CrossSectionPanelDataset(
        data_prefix=prefix,
        features=feature_set,
        lookback=lookback,
        lookahead=lookahead,
        times_of_day=decision_times,
        start_timestamp=start * 1_000_000,
        end_timestamp=end * 1_000_000,
        min_symbols=min_symbols,
        span_ratio=span_ratio,
        max_symbols=max_symbols_arg,
        normalize=True,
        deterministic=True,
        seed=seed,
        symbol_major_dir=symbol_major_dir,
    )

    print(f"Dataset: {len(dataset)} decision timestamps", flush=True)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=dataset.collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    symbol_names = dataset.data.symbols if hasattr(dataset.data, "symbols") else None

    all_rows = []
    panels_seen = 0

    pbar = tqdm(dataloader, desc="Exporting anomaly scores")
    for batch in pbar:
        if max_panels is not None and panels_seen >= max_panels:
            break
        context = batch["context"].to(device)          # [B, N, L, F]
        future = batch["future"].to(device)            # [B, N, lookahead, F]
        symbol_mask = batch["symbol_mask"].to(device)  # [B, N]
        mean = batch["mean"].to(device)                # [B, N, F]
        std = batch["std"].to(device)                  # [B, N, F]
        timestamps = batch["timestamp"]                # [B]
        symbol_ids = batch["symbol_ids"]               # [B, N]

        results = compute_anomaly_scores_for_batch(
            model, context, future, symbol_mask, mean, std, device,
            score_all=score_all, use_bf16=use_bf16,
        )

        a_u = results["a_u"].cpu().numpy()       # [S, H]
        a_c = results["a_c"].cpu().numpy()       # [S, H]
        u_norm_sq = results["u_norm_sq"].cpu().numpy()
        pred_norm_sq = results["pred_norm_sq"].cpu().numpy()
        cond_mag = results["condition_magnitude"].cpu().numpy()   # [S, H]
        cond_align = results["condition_alignment"].cpu().numpy()  # [S, H]
        batch_idx = results["batch_idx"].cpu().numpy()  # [S]
        enc_pos = results["enc_pos"].cpu().numpy()      # [S]

        S, H = a_u.shape
        if max_panels is not None and panels_seen + int(batch["timestamp"].shape[0]) > max_panels:
            # trim batch rows beyond cap
            keep_p = max_panels - panels_seen
            sel = batch_idx < keep_p
            a_u, a_c, u_norm_sq, pred_norm_sq = a_u[sel], a_c[sel], u_norm_sq[sel], pred_norm_sq[sel]
            cond_mag, cond_align = cond_mag[sel], cond_align[sel]
            batch_idx, enc_pos = batch_idx[sel], enc_pos[sel]
            S = a_u.shape[0]
            panels_seen = max_panels
        else:
            panels_seen += int(batch["timestamp"].shape[0])

        for s in range(S):
            b = int(batch_idx[s])
            n_idx = int(enc_pos[s])
            ts = int(timestamps[b])
            date_int = ts // 1_000_000
            time_int = ts % 1_000_000
            sid = int(symbol_ids[b, n_idx])
            symbol = symbol_names[sid] if symbol_names is not None else str(sid)

            for h_idx, h in enumerate(config.horizons):
                au = float(a_u[s, h_idx])
                ac = float(a_c[s, h_idx])

                # Condition decomposition (v2 corrected semantics)
                condition_gain = au - ac  # signed: >0 condition helped, <0 condition hurt
                explained = (condition_gain / au) if au > 1e-10 else 0.0

                # Temporal visibility (P0-2), target_window-aware (P0 fix):
                #   "block": target = [t+h, t+h+L)   → available after bar t+h+L-1
                #   "end":   target = [t+h-L+1, t+h] → available after bar t+h
                target_end_bar_offset = _available_bar_offset(int(h))

                all_rows.append({
                    "symbol": symbol,
                    "date": date_int,
                    "time": time_int,
                    "horizon": h,
                    # Temporal visibility columns (P0-2)
                    "prediction_at": ts,
                    "target_block_len": target_block_len,
                    "target_end_bar_offset": target_end_bar_offset,
                    "available_bar_offset": target_end_bar_offset,
                    # Core error measures
                    "a_u": au,
                    "a_c": ac,
                    # Condition decomposition (v2)
                    "condition_gain": condition_gain,
                    "condition_magnitude": float(cond_mag[s, h_idx]),
                    "condition_alignment": float(cond_align[s, h_idx]),
                    "explained": explained,
                    # Reference norms
                    "u_norm_sq": float(u_norm_sq[s, h_idx]),
                    "pred_norm_sq": float(pred_norm_sq[s, h_idx]),
                })

    df = pd.DataFrame(all_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")

    # P0 fix: lineage metadata for OOS verifiability. Records the checkpoint
    # identity, model configuration, and sampling configuration so that the
    # out-of-sample property of any export can be audited automatically.
    # NOTE: the checkpoint's TRAINING data cutoff is not stored in the
    # checkpoint itself — it must be cross-checked against the training
    # run's config/logs before claiming OOS validity.
    metadata = {
        "export_version": "2.1",
        "checkpoint": str(checkpoint),
        "data_prefix": str(prefix),
        "date_range": {"start": int(start), "end": int(end)},
        "decision_times": [int(t) for t in decision_times],
        "model_config": {
            "hidden_size": int(config.hidden_size),
            "horizons": [int(h) for h in config.horizons],
            "target_block_len": target_block_len,
            "target_window": target_window,
            "market_condition": str(getattr(config, "market_condition", "loo_mean")),
            "condition_predictor": str(getattr(config, "condition_predictor", "factor")),
            "target_mode": str(getattr(config, "target_mode", "single")),
            "use_peer_context": bool(getattr(config, "use_peer_context", False)),
            "target_stats_initialized": bool(model.target_stats_initialized),
        },
        "sampling_config": {
            "max_symbols": max_symbols_arg,
            "min_symbols": int(min_symbols),
            "seed": int(seed),
            "span_ratio": float(span_ratio),
            "score_all": bool(score_all),
            "lookback": int(lookback),
            "lookahead": int(lookahead),
        },
        "semantics": {
            "a_u": "unconditional squared error ||u - u_hat_U||^2 / D",
            "a_c": "conditional squared error ||u - u_hat_C||^2 / D (residual)",
            "condition_gain": "a_u - a_c (signed; >0 condition helped)",
            "condition_magnitude": "||u_hat_C - u_hat_U||^2 / D",
            "condition_alignment": "cos(e_U, d) in [-1, 1]",
            "explained": "(a_u - a_c) / max(a_u, eps), signed",
            "available_bar_offset": (
                "h + target_block_len - 1 (target_window='block') or "
                "h (target_window='end'); bars after prediction before score is visible"
            ),
        },
        "oos_caveat": (
            "Checkpoint training cutoff is NOT recorded here. Verify against "
            "the training run config before claiming out-of-sample validity."
        ),
    }
    meta_path = out_path.with_suffix(".metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"Wrote lineage metadata to {meta_path}")

    print("\n=== Summary ===")
    print(f"Total rows: {len(df)}")
    print(f"Unique symbols: {df['symbol'].nunique() if len(df) else 0}")
    print(f"Unique dates: {df['date'].nunique() if len(df) else 0}")
    for h in config.horizons:
        h_df = df[df["horizon"] == h]
        if len(h_df):
            print(f"\nHorizon {h} (target_window={target_window}, available at +{_available_bar_offset(int(h))} bars):")
            print(f"  A^U:  mean={h_df['a_u'].mean():.4f}  median={h_df['a_u'].median():.4f}  p99={h_df['a_u'].quantile(0.99):.4f}")
            print(f"  A^C:  mean={h_df['a_c'].mean():.4f}  median={h_df['a_c'].median():.4f}  p99={h_df['a_c'].quantile(0.99):.4f}")
            print(f"  Condition Gain: mean={h_df['condition_gain'].mean():.4f}  p01={h_df['condition_gain'].quantile(0.01):.4f}  p99={h_df['condition_gain'].quantile(0.99):.4f}")
            print(f"  Condition Magnitude: mean={h_df['condition_magnitude'].mean():.4f}  p99={h_df['condition_magnitude'].quantile(0.99):.4f}")
            print(f"  Condition Alignment: mean={h_df['condition_alignment'].mean():.4f}  p01={h_df['condition_alignment'].quantile(0.01):.4f}  p99={h_df['condition_alignment'].quantile(0.99):.4f}")
            print(f"  Explained: mean(sample)={h_df['explained'].mean():.4f}  negative_share={(h_df['explained']<0).mean():.1%}  ratio_of_means={1 - h_df['a_c'].mean()/h_df['a_u'].mean():.4f}")

    return df


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--checkpoint", type=Path, required=True,
                    help="<run_dir>/global_step_N directory")
    ap.add_argument("--prefix", required=True,
                    help="v4 mmap dataset prefix")
    ap.add_argument("--out", type=Path, required=True,
                    help="output parquet path")
    ap.add_argument("--start", type=int, default=20230101)
    ap.add_argument("--end", type=int, default=20260101)
    ap.add_argument("--decision-times", type=str, default=None,
                    help="comma-separated HHMMSS times (default: from config)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-symbols", type=int, default=None,
                    help="stocks per panel pool (default: cfg data.train.max_symbols=32; 0 = all eligible stocks)")
    ap.add_argument("--min-symbols", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--symbol-major-dir", type=str, default=None)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--train-subset-only", action="store_true",
                    help="only score context_symbols subset per panel (for training-loss parity checks)")
    ap.add_argument("--no-bf16", action="store_true", help="run forward in fp32 instead of bf16 autocast")
    ap.add_argument("--max-panels", type=int, default=None, help="cap number of decision timestamps (smoke runs)")
    args = ap.parse_args()

    decision_times = None
    if args.decision_times:
        decision_times = [int(t) for t in args.decision_times.split(",")]

    export_anomaly_scores(
        checkpoint=args.checkpoint,
        prefix=args.prefix,
        out_path=args.out,
        start=args.start,
        end=args.end,
        decision_times=decision_times,
        batch_size=args.batch_size,
        device=args.device,
        max_symbols=args.max_symbols,
        min_symbols=args.min_symbols,
        seed=args.seed,
        symbol_major_dir=args.symbol_major_dir,
        score_all=not args.train_subset_only,
        use_bf16=not args.no_bf16,
        num_workers=args.num_workers,
        max_panels=args.max_panels,
    )


if __name__ == "__main__":
    main()
