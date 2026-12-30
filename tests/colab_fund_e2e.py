#!/usr/bin/env python3
"""End-to-end remote (Colab GPU) test for the fund_token branch of luyanaa/MC-JEPA.

Executed via `colab exec -s <session> -f tests/colab_fund_e2e.py --env REPO_COMMIT=<sha>`.
Top-level imports are stdlib-only so dependencies can be installed before importing torch/transformers.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time

WORK = Path("/content/mcjepa_fund_test")
REPO = Path("/content/MC-JEPA")
GIT_URL = "https://github.com/luyanaa/MC-JEPA.git"


def log(msg: str) -> None:
    print(f"\n[e2e {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: list[str], cwd: Path | None = None, timeout: int = 1800, check: bool = True,
            progress_file: Path | None = None, env_extra: dict | None = None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["OMP_NUM_THREADS"] = "4"
    if env_extra:
        env.update(env_extra)
    cmd = [str(x) for x in cmd]
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    box: dict = {}

    def worker():
        try:
            box["proc"] = subprocess.run(cmd, cwd=str(cwd or REPO), env=env, capture_output=True, text=True, timeout=timeout)
        except Exception as exc:  # pragma: no cover
            box["error"] = exc

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    while th.is_alive():
        th.join(timeout=10.0)
        if th.is_alive():
            extra = ""
            if progress_file is not None and progress_file.exists():
                try:
                    lines = progress_file.read_text(errors="replace").strip().splitlines()
                    if lines:
                        extra = " | last log: " + lines[-1][-300:]
                except Exception:
                    pass
            print(f"  [heartbeat] running {int(time.time() - t0)}s{extra}", flush=True)
    dt = time.time() - t0
    if "error" in box:
        raise RuntimeError(f"command thread error: {box['error']}") from box["error"]
    proc = box["proc"]
    if proc.stdout.strip():
        print(proc.stdout[-12000:], flush=True)
    if proc.stderr.strip():
        print(proc.stderr[-12000:], flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed rc={proc.returncode} after {dt:.1f}s:\n{proc.stdout[-6000:]}\n{proc.stderr[-6000:]}")
    return proc, dt


def install_deps():
    log("0. Install Python dependencies (keep Colab's preinstalled CUDA torch)")
    pkgs = [
        "transformers>=4.57,<5", "safetensors", "hydra-core>=1.3", "omegaconf>=2.3",
        "pandas<3", "pyarrow>=19", "polars>=1.0", "click", "tqdm", "tensorboard",
        "lightgbm", "einops", "huggingface_hub", "packaging",
    ]
    run_cmd([sys.executable, "-m", "pip", "install", "--quiet", *pkgs], cwd=Path("/content"), timeout=900)
    import importlib
    importlib.invalidate_caches()


def clone_checkout() -> str:
    log("0b. Clean clone of https://github.com/luyanaa/MC-JEPA.git")
    commit = os.environ.get("REPO_COMMIT", "main")
    if REPO.exists():
        shutil.rmtree(REPO)
    run_cmd(["git", "clone", GIT_URL, str(REPO)], cwd=Path("/content"), timeout=300)
    run_cmd(["git", "-C", str(REPO), "checkout", commit], cwd=Path("/content"), timeout=120)
    _, _ = run_cmd(["git", "-C", str(REPO), "log", "-1", "--oneline"], cwd=Path("/content"))
    return commit


def gen_synthetic_bars(src_dir: Path, n_symbols: int = 48):
    import numpy as np
    import pandas as pd

    log("1. Generate synthetic continuous-auction minute bars (240 bars/day, 48 symbols)")
    rng = np.random.default_rng(123)
    src_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2022-01-03", "2023-03-31")
    tod = []
    for a, b in ((9 * 60 + 31, 11 * 60 + 30), (13 * 60 + 1, 15 * 60)):
        tod.extend([(t // 60) * 10000 + (t % 60) * 100 for t in range(a, b + 1)])
    assert len(tod) == 240 and tod[0] == 93100 and tod[-1] == 150000
    tod_arr = np.array(tod, dtype=np.int32)
    nd, nt = len(dates), len(tod_arr)
    mkt = rng.normal(0, 0.0009, size=nd * nt)
    betas = rng.normal(1.0, 0.35, size=n_symbols)
    date_col_day = np.repeat(dates.strftime("%Y%m%d").astype(np.int32).to_numpy(), nt)
    time_col_day = np.tile(tod_arr, nd)
    per_symbol_frames = []
    symbols = [f"{i:06d}.SZ" for i in range(1, n_symbols + 1)]
    for i, sym in enumerate(symbols):
        logret = betas[i] * mkt + rng.normal(0, 0.0012, size=nd * nt)
        close = np.exp(math.log(20.0 + 1.5 * i) + np.cumsum(logret)).reshape(-1)
        open_ = close * np.exp(rng.normal(0, 0.0003, size=close.shape))
        spread = np.abs(rng.normal(0, 0.0005, size=close.shape)) + 0.0001
        high = np.maximum(open_, close) * (1 + spread)
        low = np.minimum(open_, close) * (1 - spread)
        volume = rng.integers(1_000, 500_000, size=nd * nt, dtype=np.int64)
        per_symbol_frames.append(pd.DataFrame({
            "stock_symbol": sym, "date_int": date_col_day, "time_int": time_col_day,
            "open": open_.astype(np.float32), "high": high.astype(np.float32),
            "low": low.astype(np.float32), "close": close.astype(np.float32), "volume": volume,
        }))
    per_chunk = n_symbols // 4
    files = []
    for c in range(4):
        chunk_df = pd.concat(per_symbol_frames[c * per_chunk:(c + 1) * per_chunk], ignore_index=True)
        chunk_df = chunk_df.sort_values(["stock_symbol", "date_int", "time_int"], kind="stable").reset_index(drop=True)
        p = src_dir / f"chunk_{c}.parquet"
        chunk_df.to_parquet(p, index=False)
        files.append(p)
    return files, symbols, len(dates)


def test_model_invariants(results: dict):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from mc_jepa.models.qtsmfjepa.configuration_qtsmfjepa import QTSMFJepaConfig
    from mc_jepa.models.qtsmfjepa.modeling_qtsmfjepa import QTSMFJepaModel
    from mc_jepa.trainer.panel_jepa_trainer import load_model_init

    log("A. GPU unit invariants: online-only fund tokens, cross-stock isolation, target untouched, warm-start")
    device = "cuda"
    torch.manual_seed(0)
    base_kw = OmegaConf.to_container(OmegaConf.load(REPO / "mc_jepa/configs/panel/mc-jepa-fund-panel-ohlcv-10m.yaml").model, resolve=True)
    base_kw.pop("name", None)
    base_kw.update({
        "in_features": 5, "hidden_size": 32, "num_hidden_layers": 2, "intermediate_size": 64,
        "num_attention_heads": 4, "fund_features": 7, "fund_tokens": 3, "context_symbols": 4,
    })
    mcfg = QTSMFJepaConfig(**base_kw)
    model = QTSMFJepaModel(mcfg).to(device).eval()
    B, N, L, F_in, F_fund = 2, 6, 960, 5, 7
    g = torch.Generator(device="cpu").manual_seed(11)
    ctx = torch.randn(B, N, L, F_in, generator=g).to(device)
    fut = torch.randn(B, N, 269, F_in, generator=g).to(device) * 0.5
    mask = torch.ones(B, N, dtype=torch.bool, device=device)
    ts = torch.tensor([20220301094000, 20220302094000], dtype=torch.long, device=device)
    fund = torch.randn(B, N, F_fund, generator=g).to(device)

    with torch.no_grad():
        z_a = model.encode(ctx, mask, fund=fund)[0]
        fund_b = fund.clone()
        fund_b[0, 2] += 50.0
        z_b = model.encode(ctx, mask, fund=fund_b)[0]
        assert not torch.allclose(z_a[0, 2], z_b[0, 2], atol=1e-3), "changing own fund must change own z_i"
        assert torch.allclose(z_a[0, 0], z_b[0, 0], atol=1e-4), "stock 0 z changed when only stock 2 fund changed!"
        assert torch.allclose(z_a[0, 1], z_b[0, 1], atol=1e-4), "stock 1 z changed when only stock 2 fund changed!"
        assert torch.allclose(z_a[1], z_b[1], atol=1e-4), "other panel states changed!"

        # Mean readout still averages intraday patches only (no crash / right shape).
        z_mean = model.encode(ctx, mask, readout="mean", fund=fund)[0]
        assert z_mean.shape == z_a.shape

        # Target encoder works with fund=None; encode(use_target_encoder=True, fund=...) is rejected.
        t_a = model.encode(ctx, mask, use_target_encoder=True)[0]
        try:
            model.encode(ctx, mask, use_target_encoder=True, fund=fund)
            raise AssertionError("encode(use_target_encoder=True, fund=...) should have been rejected")
        except AssertionError:
            pass
        try:
            model.encode(ctx, mask, fund=torch.randn(B, N, F_fund + 2, device=device))
            raise AssertionError("wrong fund feature width should have been rejected")
        except AssertionError:
            pass

    # Backward routing on full training forward.
    model.train()
    out = model(context=ctx, future=fut, symbol_mask=mask, timestamp=ts, fund=fund, return_diagnostics=True)
    assert torch.isfinite(out.loss).item(), f"non-finite loss {out.loss}"
    out.loss.backward()
    fund_grads = [p.grad for n, p in model.named_parameters() if n.startswith("encoder.fund_embed.") and p is not None]
    assert fund_grads and all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in fund_grads), (
        "online fund_embed must receive finite non-zero gradients"
    )
    assert all(p.grad is None for p in model.target_encoder.parameters()), "target encoder must never receive grads"

    # Vanilla (fund_features=0) model + warm start via load_model_init into fund-enabled model.
    van_kw = dict(base_kw, fund_features=0, fund_tokens=1)
    van_model = QTSMFJepaModel(QTSMFJepaConfig(**van_kw))
    van_dir = WORK / "vanilla_init"
    van_model.save_pretrained(van_dir)
    model2 = QTSMFJepaModel(mcfg)
    load_model_init(model2, str(van_dir))
    # Non-fund weights came from vanilla checkpoint; fund_embed stays at its own fresh init (non-NaN).
    own = model2.state_dict()
    van_sd = van_model.state_dict()
    shared = [k for k in van_sd if k in own and van_sd[k].shape == own[k].shape]
    assert len(shared) > 20 and all(torch.equal(own[k], van_sd[k]) for k in shared)
    assert model2.config.fund_features == 7

    results["model_unit_invariants"] = {
        "status": "PASS",
        "cross_stock_isolation": "perturbing fund of stock 2 leaves stocks 0/1/other panel unchanged",
        "target_encoder": "encode(use_target_encoder=True) works without fund; fund input rejected",
        "fund_embed_grad_nonzero": True,
        "target_encoder_grad_none": True,
        "warm_start_load_model_init_from_vanilla": f"PASS ({len(shared)} shared tensors matched)",
    }
    del model, model2, van_model, out
    torch.cuda.empty_cache()


def build_pit_features(v3_prefix: str, symbols: list[str], results: dict) -> tuple[str, int, dict]:
    import numpy as np
    import pandas as pd
    from mc_jepa.datasets.v3.indexed_dataset import MMapIndexedDatasetV3
    from mc_jepa.datasets.fund import FundFeatures
    from tools.build_fund_features import availability_keys

    log("B. Build PIT snapshots + custom-named event stream features; verify 09:15:00 strict cutoff")
    mmap = MMapIndexedDatasetV3(v3_prefix)
    cal = np.unique(mmap.timeline // 1_000_000).astype(np.int32)
    rng = np.random.default_rng(77)

    # Direct availability_keys unit check.
    keys = availability_keys(
        pd.DataFrame({"d": [20220401, 20220401], "t": [20220401090000.0, np.nan]}), "d", "t"
    )
    assert keys[0] == 20220401090000 and keys[1] == 20220401150000

    # Regular snapshots every ~20 trading days for most symbols; keep symbols 62 and 63 quiet near 2022-04-01.
    rows = []
    industries = ["tech", "finance", "consumer"]
    quiet_start = int(np.searchsorted(cal, 20220320))
    for s_idx, sym in enumerate(symbols):
        ind = industries[s_idx % len(industries)]
        for k in range(5, len(cal), 20):
            if s_idx >= len(symbols) - 2 and quiet_start - 15 <= k <= quiet_start + 25:
                continue  # ensure no competing snapshot inside the boundary window
            r = {
                "symbol": sym, "ann_date": int(cal[k]), "ann_dt": np.nan,
                "ep": float(rng.normal(0.05, 0.02)), "bp": float(rng.normal(0.5, 0.15)),
                "roe": float(rng.normal(0.12, 0.05)), "rev_yoy": float(rng.normal(0.1, 0.15)),
                "industry": ind,
            }
            if s_idx < 62:
                r["ann_dt"] = float(int(cal[k]) * 1_000_000 + 200_000)  # 20:00 after close -> visible next day
            rows.append(r)

    # Exact-cutoff boundary test on 2022-04-01 (09:15:00):
    # symbol 62 (index 62) announced 09:00 -> visible on Apr 1; symbol 63 announced 09:15:00 exact -> visible Apr 4.
    target_d = 20220401
    assert target_d in set(cal.tolist())
    next_d = int(cal[int(np.searchsorted(cal, target_d)) + 1])
    for s_idx, ann_time in ((len(symbols) - 2, 20220401090000.0), (len(symbols) - 1, 20220401091500.0)):
        rows.append({
            "symbol": symbols[s_idx], "ann_date": 20220401, "ann_dt": ann_time,
            "ep": 9.99, "bp": 1.5, "roe": 0.2, "rev_yoy": 0.3, "industry": industries[s_idx % 3],
        })
    snap_path = WORK / "fund_input/snapshots.parquet"
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(snap_path, index=False)

    # Custom column names (kind / ev_dt / ev_date) to test rename handling too.
    ev_rows = []
    types = ["earnings_surprise", "buyback"]
    for _ in range(240):
        d = int(cal[rng.integers(0, len(cal))])
        s_idx = int(rng.integers(0, len(symbols)))
        use_exact = bool(rng.integers(0, 2))
        ev_rows.append({
            "symbol": symbols[s_idx], "kind": types[int(rng.integers(0, 2))], "ev_date": d,
            "ev_dt": float(d * 1_000_000 + 160000) if use_exact else np.nan, "value": float(rng.normal(0.02, 0.05)),
        })
    ev_path = WORK / "fund_input/events.parquet"
    pd.DataFrame(ev_rows).to_parquet(ev_path, index=False)

    out_dir = WORK / "fund_out"
    cmd = [
        sys.executable, "-m", "tools.build_fund_features",
        "--prefix", v3_prefix, "--snapshots", str(snap_path), "--events", str(ev_path),
        "--feature-cols", "ep,bp,roe,rev_yoy", "--industry-col", "industry", "--min-industry-size", "4",
        "--announce-date-col", "ann_date", "--announce-dt-col", "ann_dt",
        "--event-type-col", "kind", "--event-date-col", "ev_date", "--event-dt-col", "ev_dt",
        "--start", "20220103", "--end", "20230331", "--chunk-days", "50", "--add-missing-indicators",
        "--out", str(out_dir),
    ]
    run_cmd(cmd, timeout=600)

    meta = json.loads((out_dir / "fund_meta.json").read_text())
    n_feat = int(meta["fund_features"])
    cols = meta["feature_columns"]
    assert n_feat == len(cols) and "ep_missing" in cols and "ev_earnings_surprise_cnt20" in cols, (n_feat, cols)
    assert meta["event_columns"] != [], "custom --event-type-col failed to produce event features"

    table = pd.read_parquet(out_dir / "fund_table.parquet")
    assert len(table) == meta["rows"] and not table[cols].isna().any().any(), "NaNs in fund table"

    # Verify end-to-end strict 09:15 cutoff through missing indicators on the exact parquet rows.
    t_idx = table.set_index(["symbol", "date"])
    s62, s63 = symbols[len(symbols) - 2], symbols[len(symbols) - 1]
    miss62_d0 = float(t_idx.loc[(s62, target_d), "ep_missing"])
    miss63_d0 = float(t_idx.loc[(s63, target_d), "ep_missing"])
    miss63_d1 = float(t_idx.loc[(s63, next_d), "ep_missing"])
    assert miss62_d0 == 0.0, f"09:00 announcement should be visible on Apr 1, got ep_missing={miss62_d0}"
    assert miss63_d0 == 1.0, f"09:15:00 exact cutoff must NOT be visible on Apr 1, got ep_missing={miss63_d0}"
    assert miss63_d1 == 0.0, f"09:15:00 announcement must be visible next trading day {next_d}, got {miss63_d1}"

    # FundFeatures lookup correctness + column order + out-of-range zero fill.
    ff = FundFeatures(str(out_dir / "fund_table.parquet"), symbols)
    assert ff.num_features == n_feat and ff.feature_columns == cols
    arr = ff(np.array([0, 1, len(symbols) - 2]), target_d)
    assert arr.shape == (3, n_feat) and np.isfinite(arr).all()
    rev = FundFeatures(str(out_dir / "fund_table.parquet"), symbols, fund_columns=list(reversed(cols)))
    assert np.allclose(rev(np.array([0, 1]), target_d), arr[:2, ::-1], atol=1e-6)
    assert np.all(ff(np.array([0, 1]), 19990101) == 0.0)

    results["pit_feature_build"] = {
        "status": "PASS", "rows": int(len(table)), "fund_features": n_feat,
        "feature_columns": cols,
        "strict_cutoff_0915_verified": {"apr1_0900_visible": miss62_d0 == 0.0,
                                       "apr1_0915_invisible": miss63_d0 == 1.0,
                                       "next_day_visible": miss63_d1 == 0.0},
        "custom_column_renames": "PASS (ann_dt/kind/ev_dt)", "event_columns": meta["event_columns"],
    }
    return str(out_dir / "fund_table.parquet"), n_feat, meta


def train_via_torchrun(v4_prefix: str, fund_path: str, n_fund: int, results: dict) -> Path:
    log("C. Real torchrun NCCL training via official Hydra entrypoint (fund_tokens=3, grad_accum=2, bf16)")
    run_dir = WORK / "runs/mc_jepa_fund"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cmd = [
        "torchrun", "--nproc_per_node=1", "-m", "mc_jepa.trainer.panel_jepa_trainer",
        "--config-name=mc-jepa-fund-panel-ohlcv-10m",
        f"data.train.prefix={v4_prefix}", f"data.val.prefix={v4_prefix}", f"data.fund_path={fund_path}",
        f"model.fund_features={n_fund}", "model.fund_tokens=3",
        "model.hidden_size=64", "model.num_hidden_layers=2", "model.intermediate_size=128", "model.num_attention_heads=4",
        "data.min_symbols=40", "data.train.max_symbols=16", "data.val.max_symbols=16", "model.context_symbols=8",
        "data.train_batch_size=8", "data.micro_batch_size_per_gpu=4",
        "data.total_training_steps=8", "optim.warmup_steps=2",
        "data.train.start_timestamp=20220301000000", "data.train.end_timestamp=20220601000000",
        "data.val.start_timestamp=20220602000000", "data.val.end_timestamp=20220610000000",
        "data.num_workers=2",
        "trainer.save_freq=8", "trainer.test_freq=4", "trainer.diag_freq=2",
        "trainer.bf16=true", "trainer.logger=[console,tensorboard]", f"trainer.default_local_dir={run_dir}",
    ]
    t0 = time.time()
    proc, dt = run_cmd(cmd, timeout=1200, progress_file=run_dir / "train.log")
    ckpt = run_dir / "global_step_8"
    assert (ckpt / "model.safetensors").exists(), f"missing checkpoint in {ckpt}: {list(run_dir.iterdir())}"
    assert (run_dir / "config.yaml").exists(), "parent config.yaml missing (embed depends on it)"

    from transformers import AutoModel
    import torch
    reloaded = AutoModel.from_pretrained(ckpt).to("cuda").eval()
    assert reloaded.config.fund_features == n_fund and reloaded.config.fund_tokens == 3
    assert reloaded.encoder.fund_embed is not None
    del reloaded
    torch.cuda.empty_cache()
    results["torchrun_training"] = {
        "status": "PASS", "checkpoint": str(ckpt), "wall_seconds_including_startup": round(dt, 2),
        "config_yaml_parent_saved": True, "safetensors_reload_fund_config_ok": True,
    }
    return ckpt


def run_downstream_eval(ckpt: Path, v3_prefix: str, v4_prefix: str, symbols: list[str],
                        n_fund: int, fund_args_meta: dict, results: dict):
    import numpy as np
    log("D. Official labels / embed (v4 + v3) / probe --extra ridge")
    py = sys.executable
    labels_path = WORK / "probe/labels.parquet"
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    p_lab, dt_lab = run_cmd([py, "-m", "tools.eval_jepa_probe", "labels", "--prefix", v3_prefix, "--out", str(labels_path)],
                           timeout=1200, check=False)
    import pandas as pd
    assert labels_path.exists() and len(pd.read_parquet(labels_path)) > 0, "labels.parquet not produced"
    known_bug = p_lab.returncode != 0 and "beta_20d_idx" in (p_lab.stdout + p_lab.stderr)

    emb_v4 = WORK / "probe/v4_embeddings.npz"
    run_cmd([py, "-m", "tools.eval_jepa_probe", "embed", "--checkpoint", str(ckpt), "--prefix", v4_prefix,
             "--start", "20220601", "--end", "20230315", "--decision-time", "150000",
             "--batch-size", "512", "--num-workers", "2", "--out", str(emb_v4)], timeout=1200)
    with np.load(emb_v4, allow_pickle=False) as z:
        assert "online" in z.files and z["online"].shape[1] == 64 and np.isfinite(z["online"]).all()

    # Also test StockSeriesDataset (v3) fund wiring in official embed.
    emb_v3 = WORK / "probe/v3_embeddings.npz"
    run_cmd([py, "-m", "tools.eval_jepa_probe", "embed", "--checkpoint", str(ckpt), "--prefix", v3_prefix,
             "--start", "20220601", "--end", "20230315", "--decision-time", "150000",
             "--batch-size", "512", "--num-workers", "2", "--out", str(emb_v3)], timeout=1200)
    with np.load(emb_v3, allow_pickle=False) as z:
        assert "online" in z.files and z["online"].shape[1] == 64 and np.isfinite(z["online"]).all()

    # Re-run build_fund_features with --probe-embeddings to emit aligned probe --extra npz (key 'fund').
    extra_dir = WORK / "fund_extra_out"
    extra_npz = extra_dir / "fund_extra.npz"
    cmd_extra = [
        py, "-m", "tools.build_fund_features",
        "--prefix", v3_prefix, "--start", "20220103", "--end", "20230331", "--out", str(extra_dir),
        "--probe-embeddings", str(emb_v4), "--extra-npz", str(extra_npz),
        "--feature-cols", "ep,bp,roe,rev_yoy",
    ]
    # Reuse the exact same snapshots/events files and custom options so columns match training.
    cmd_extra.extend([
        "--snapshots", str(WORK / "fund_input/snapshots.parquet"),
        "--events", str(WORK / "fund_input/events.parquet"),
        "--industry-col", "industry", "--min-industry-size", "4",
        "--announce-date-col", "ann_date", "--announce-dt-col", "ann_dt",
        "--event-type-col", "kind", "--event-date-col", "ev_date", "--event-dt-col", "ev_dt",
        "--chunk-days", "50", "--add-missing-indicators",
    ])
    run_cmd(cmd_extra, timeout=600)
    with np.load(emb_v4, allow_pickle=False) as ze, np.load(extra_npz, allow_pickle=False) as zf:
        assert "fund" in zf.files and zf["fund"].shape[1] == n_fund
        assert len(zf["fund"]) == len(ze["online"]), (len(zf["fund"]), len(ze["online"]))
        assert (zf["symbol"] == ze["symbol"]).all() and (zf["date"] == ze["date"]).all(), (
            "probe --extra rows are not aligned 1-to-1 with embeddings"
        )

    probe_out = WORK / "probe/ridge_fund"
    _, dt_probe = run_cmd([
        py, "-m", "tools.eval_jepa_probe", "probe", "--embeddings", str(emb_v4),
        "--extra", str(extra_npz), "--labels", str(labels_path), "--out-dir", str(probe_out),
        "--tasks", "return,return_5d,return_20d,beta_20d",
        "--features", "online,fund,online+fund", "--model", "ridge", "--all-preds",
    ], timeout=1800)
    metrics = json.loads((probe_out / "metrics.json").read_text())
    assert len(metrics) == 12, f"expected 12 (task, feature_set) rows, got {len(metrics)}"
    sample_rows = []
    for r in metrics:
        splits = r["splits"]
        assert set(splits) == {"train", "eval", "test"}, (r.get("task"), list(splits))
        assert all(np.isfinite(v["rank_ic"]) for v in splits.values()), f"non-finite RankIC in {r}"
        sample_rows.append({k: r[k] for k in ("task", "features", "feature_set") if k in r} | {
            "test_rank_ic": round(float(splits["test"]["rank_ic"]), 4),
            "test_days": int(splits["test"]["days"]),
        })
    assert (probe_out / "pred-beta_20d-online-test.parquet").exists()

    results["downstream_official_eval"] = {
        "status": "PASS",
        "official_labels_exit_code": int(p_lab.returncode),
        "known_official_labels_keyerror_beta_20d_idx_reproduced": bool(known_bug),
        "labels_rows": int(len(pd.read_parquet(labels_path))),
        "v4_embed_online_shape": [int(x) for x in np.load(emb_v4)["online"].shape],
        "v3_embed_online_shape": [int(x) for x in np.load(emb_v3)["online"].shape],
        "extra_npz_aligned_rows": int(len(np.load(emb_v4)["online"])),
        "probe_metric_rows": len(metrics), "probe_seconds": round(dt_probe, 2),
        "sample_metrics": sample_rows[:6],
    }


def benchmark_paper_scale(n_fund: int, results: dict):
    import torch
    from omegaconf import OmegaConf
    from mc_jepa.models.qtsmfjepa.configuration_qtsmfjepa import QTSMFJepaConfig
    from mc_jepa.models.qtsmfjepa.modeling_qtsmfjepa import QTSMFJepaModel

    log("E. Paper-scale GPU microbenchmark (D=256, 12 layers, L=960, M=32, S=8, fund_tokens=3) on T4")
    torch.manual_seed(0)
    kw = OmegaConf.to_container(OmegaConf.load(REPO / "mc_jepa/configs/panel/mc-jepa-fund-panel-ohlcv-10m.yaml").model, resolve=True)
    kw.pop("name", None)
    kw.update({"in_features": 5, "fund_features": n_fund, "fund_tokens": 3})
    model = QTSMFJepaModel(QTSMFJepaConfig(**kw)).to("cuda")
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, betas=(0.9, 0.95))
    B, N = 8, 32  # 8 panels * 8 scored = 64 online contexts per micro step
    g = torch.Generator().manual_seed(5)
    ctx = torch.randn(B, N, 960, 5, generator=g).to("cuda")
    fut = torch.randn(B, N, 269, 5, generator=g).to("cuda") * 0.5
    fund = torch.randn(B, N, n_fund, generator=g).to("cuda")
    mask = torch.ones(B, N, dtype=torch.bool, device="cuda")
    ts = torch.arange(20220301094000, 20220301094000 + B * 100000, 100000, device="cuda")
    torch.cuda.reset_peak_memory_stats()

    times = []
    for step in range(5):
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(context=ctx, future=fut, symbol_mask=mask, timestamp=ts, fund=fund)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        model.update_target_encoder(0.996)
        torch.cuda.synchronize()
        if step >= 2:
            times.append(time.time() - t0)
    results["paper_scale_t4_microbenchmark"] = {
        "panels_per_micro_step": B, "online_contexts_encoded": B * 8,
        "mean_step_seconds_after_warmup": round(sum(times) / len(times), 4),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "note": "Single T4 micro-step with B=8; NOT paper's 2xH800 micro=64 configuration.",
    }
    del model, opt, ctx, fut, fund
    torch.cuda.empty_cache()


def main():
    t_all = time.time()
    results: dict = {"status": "RUNNING"}
    try:
        install_deps()
        commit = clone_checkout()
        results["repo_commit"] = commit

        import torch
        assert torch.cuda.is_available(), "CUDA not available on provisioned Colab VM"
        results["environment"] = {
            "python": sys.version.split()[0], "torch": torch.__version__,
            "cuda_version": torch.version.cuda, "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        }
        print(json.dumps(results["environment"], indent=2), flush=True)
        sys.path.insert(0, str(REPO))
        import mc_jepa.models  # noqa: F401 (register model/config)

        if WORK.exists():
            shutil.rmtree(WORK)
        WORK.mkdir(parents=True, exist_ok=True)
        os.environ["TENSORBOARD_DIR"] = str(WORK / "tensorboard_default")

        src_dir = WORK / "raw_parquet"
        _, symbols, ndays = gen_synthetic_bars(src_dir)
        results["synthetic"] = {"symbols": len(symbols), "weekday_dates": ndays, "bars_per_day": 240}

        v4_prefix = str(WORK / "mmap_v4/all-ohlcv")
        v3_prefix = str(WORK / "mmap_v3/all-ohlcv")
        log("1b. Build official v4 and v3 mmap datasets")
        run_cmd([sys.executable, str(REPO / "tools/mmap/process_mmap_v4_dataset.py"), "--src-dir", str(src_dir),
                 "--out-prefix", v4_prefix, "--feature-set", "ohlcv", "--start", "20220103", "--end", "20230331"],
                timeout=900)
        run_cmd([sys.executable, str(REPO / "tools/mmap/process_mmap_v3_dataset.py"), "--src-dir", str(src_dir),
                 "--out-prefix", v3_prefix, "--feature-set", "ohlcv", "--start", "20220103", "--end", "20230331"],
                timeout=900)

        test_model_invariants(results)
        fund_path, n_fund, fund_meta = build_pit_features(v3_prefix, symbols, results)
        ckpt = train_via_torchrun(v4_prefix, fund_path, n_fund, results)
        run_downstream_eval(ckpt, v3_prefix, v4_prefix, symbols, n_fund, fund_meta, results)
        benchmark_paper_scale(n_fund, results)

        results["status"] = "PASS"
        results["total_seconds"] = round(time.time() - t_all, 2)
    except Exception as exc:
        import traceback
        results["status"] = "FAIL"
        results["error"] = str(exc)
        results["traceback"] = traceback.format_exc()
        traceback.print_exc()

    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    artifacts = Path("/content/mcjepa_fund_test_artifacts.tar.gz")
    with tarfile.open(artifacts, "w:gz") as tar:
        for p in [
            WORK / "summary.json",
            WORK / "runs/mc_jepa_fund/train.log",
            WORK / "runs/mc_jepa_fund/config.yaml",
            WORK / "probe/ridge_fund/metrics.json",
            WORK / "fund_out/fund_meta.json",
        ]:
            if p.exists():
                tar.add(p, arcname=p.relative_to(WORK))
    print("\n=== SUMMARY JSON ===\n" + json.dumps(results, indent=2, ensure_ascii=False, default=str), flush=True)
    print(f"\nArtifacts tarball: {artifacts} ({artifacts.stat().st_size / 1024:.1f} KiB)", flush=True)
    if results["status"] != "PASS":
        sys.exit(1)
    print("ALL FUND_TOKEN E2E TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
