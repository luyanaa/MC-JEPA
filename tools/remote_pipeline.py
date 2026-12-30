"""End-to-end remote pipeline for Colab / Kaggle: data (neigezhu -> v4), labels, Alpha158, 20k training, probes, packaging.

Designed for non-interactive runs on rented VMs (no Google Drive mount needed):
- Model weights, optimizer/scheduler state, RNG state and step cursor are saved atomically under local ``runs/``
  and mirrored to ``sync_dir`` (a second local directory). When ``sync_dir`` is on persistent storage (Kaggle
  ``/kaggle/working/sync``, Colab Drive if mounted, or pulled periodically to the host Mac via ``tools.colab_pull.py``),
  ``trainer.resume_from_checkpoint=auto`` restores training across VM restarts.
- Probes NEVER skip based on stale metrics.json: they write into a fresh directory per checkpoint + decision time
  under ``runs/<arm>/probes/`` (outside checkpoint pruning) and finish with ``probe_done.json``. ``package`` bundles
  model weights (``model.safetensors`` is NEVER excluded) plus logs, metrics and predictions.

Usage on a Colab/Kaggle VM inside a clone of this repo:
    PYTHONPATH=. python -m tools.remote_pipeline --stages data,labels,alpha158,train,probe,package \
        --arms mc-jepa --steps 20000
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import click
import torch
import numpy as np

from mc_jepa.trainer.panel_jepa_trainer import find_checkpoints

# arm -> (train_batch_size, micro_batch_size_per_gpu) sensible defaults for single T4 / 2xT4
ARM_BATCH_DEFAULTS = {
    "series-jepa": (1024, 128),
    "panel-factorized": (128, 8),
    "mc-jepa": (128, 16),
    "mc-jepa-fund": (128, 16),
    "mc-jepa-l0": (128, 16),
    "mc-jepa-placebo": (128, 16),
}


def is_colab() -> bool:
    return os.path.isdir("/content") or "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ


def default_dirs() -> tuple[Path, Path, Path | None]:
    if os.path.isdir("/kaggle/working"):
        return Path("/kaggle/working/mcjepa_data"), Path("/kaggle/working/mcjepa_runs"), Path("/kaggle/working/sync")
    if is_colab():
        return Path("/content/mcjepa_data"), Path("/content/mcjepa_runs"), Path("/content/mcjepa_sync")
    return Path("./mcjepa_data"), Path("./mcjepa_runs"), Path("./mcjepa_sync")


def run_cmd(cmd: list[str], cwd: Path, env_extra: dict | None = None, log_path: Path | None = None) -> None:
    env = dict(os.environ, PYTHONPATH=str(cwd) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTHONUNBUFFERED="1", **(env_extra or {}))
    if "torch.distributed.run" in cmd:
        env.setdefault("MASTER_ADDR", "127.0.0.1")
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", buffering=1) as lf:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                lf.write(line)
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"command failed with exit code {rc}: {' '.join(cmd)}")
    else:
        subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _alpha_decision_time(path: Path) -> int:
    with np.load(path) as z:
        return int(z["decision_time"]) if "decision_time" in z.files else 150000


def _populate_arm_meta(arms: list[str], runs_dir: Path, sync_dir: Path) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    for arm in arms:
        local_dir = runs_dir / arm
        sync_arm = sync_dir / arm
        ckpts = find_checkpoints(str(local_dir), require_state=False)
        synced = find_checkpoints(str(sync_arm), require_state=False)
        best = max(ckpts + synced, key=lambda x: x[0]) if (ckpts or synced) else None
        if best is not None:
            meta[arm] = {"checkpoint": best[1], "step": best[0]}
    return meta


@click.command()
@click.option("--stages", default="data,labels,alpha158,train,probe,package", show_default=True)
@click.option("--repo-dir", default=Path.cwd(), type=click.Path(file_okay=False, path_type=Path))
@click.option("--data-dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--runs-dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--sync-dir", type=click.Path(file_okay=False, path_type=Path), help="local or persistent mirror dir")
@click.option("--arms", default="mc-jepa", show_default=True, help="comma-separated experiment_matrix arm names")
@click.option("--steps", default=20000, type=int, show_default=True)
@click.option("--nproc", type=int, default=0, help="GPUs per training run (0 = torch.cuda.device_count() or 1)")
@click.option("--micro-batch", type=int, default=None, help="override micro batch for all arms")
@click.option("--train-batch", type=int, default=None, help="override train batch for all arms")
@click.option("--max-restarts", default=3, show_default=True)
@click.option("--start", default=20150101, type=int, show_default=True, help="mmap start date")
@click.option("--end", default=20251231, type=int, show_default=True, help="mmap end date (keep 2023-2025 test data)")
@click.option("--max-symbols", type=int, default=None, help="smoke-test cap on mmap universe size")
@click.option("--index-closes", default=None, type=click.Path(exists=True, dir_okay=False), help="optional index close CSV for beta_20d_idx")
@click.option("--probe-decision-times", default="150000", show_default=True, help="comma-separated HHMMSS, e.g. 150000,113000")
@click.option("--probe-start", default=20190101, type=int, show_default=True, help="probe/embed start date (YYYYMMDD)")
@click.option("--probe-end", default=20260101, type=int, show_default=True, help="probe/embed end date exclusive (YYYYMMDD)")
@click.option("--probe-tasks", default=None, help="comma-separated override of probe tasks for the default decision time")
@click.option("--probe-workers", default=2, type=int, show_default=True, help="DataLoader num_workers for embed (0 avoids spawn re-imports on macOS)")
@click.option("--extra-override", multiple=True, help="extra Hydra override(s) for training, repeatable (e.g. model.hidden_size=64)")
@click.option("--allow-cpu", is_flag=True, help="allow CPU training via gloo (smoke tests / debugging only)")
@click.option("--package-dir", type=click.Path(file_okay=False, path_type=Path), help="extra dir (e.g. Drive) to copy artifacts")
@click.option("--alpha158-workers", default=2, type=int, show_default=True, help="parallel workers for symbol-major Alpha158")
def main(
    stages: str,
    repo_dir: Path,
    data_dir: Path | None,
    runs_dir: Path | None,
    sync_dir: Path | None,
    arms: str,
    steps: int,
    nproc: int,
    micro_batch: int | None,
    train_batch: int | None,
    max_restarts: int,
    start: int,
    end: int,
    max_symbols: int | None,
    index_closes: str | None,
    probe_decision_times: str,
    probe_start: int,
    probe_end: int,
    probe_tasks: str | None,
    probe_workers: int,
    extra_override: tuple[str, ...],
    allow_cpu: bool,
    package_dir: Path | None,
    alpha158_workers: int,
):
    repo_dir = repo_dir.resolve()
    d_def, r_def, s_def = default_dirs()
    data_dir = Path(data_dir or d_def)
    runs_dir = Path(runs_dir or r_def)
    sync_dir = Path(sync_dir) if sync_dir else Path(s_def)
    for d in (data_dir, runs_dir, sync_dir):
        Path(d).mkdir(parents=True, exist_ok=True)
    stage_set = set(s.strip() for s in stages.split(",") if s.strip())
    mmap_prefix = str(data_dir / "mmap-v4" / "all-ohlcv")
    probe_dir = data_dir / "probe"
    labels_path = probe_dir / "labels.parquet"
    alpha_path = probe_dir / "alpha158.npz"
    mirror_dir = data_dir / "symmajor"
    has_mirror = (mirror_dir / "mirror_meta.json").exists()
    has_cuda = torch.cuda.is_available()
    nproc_eff = nproc or ((torch.cuda.device_count() or 1) if has_cuda else 1)

    print(f"Environment: colab={is_colab()} cuda={has_cuda} gpus={torch.cuda.device_count()} nproc={nproc_eff}", flush=True)
    print(f"data_dir={data_dir} runs_dir={runs_dir} sync_dir={sync_dir}", flush=True)

    if "setup" in stage_set:
        run_cmd(
            [
                sys.executable, "-m", "pip", "install", "-q",
                "hydra-core>=1.3", "omegaconf>=2.3", "transformers>=4.57,<5", "safetensors", "polars>=1.0",
                "pyarrow>=19", "pandas<3", "click", "tqdm", "tensorboard", "einops", "huggingface_hub", "packaging",
            ],
            cwd=repo_dir,
        )

    if "data" in stage_set:
        free_gb = shutil.disk_usage(data_dir).free / 2**30
        print(f"Free disk on {data_dir}: {free_gb:.1f} GiB (full SH+SZ v4 mmap needs ~69 GiB)", flush=True)
        cmd = [
            sys.executable, "-m", "tools.build_hf_v4_dataset",
            "--out-prefix", mmap_prefix,
            "--daily-dir", str(data_dir / "daily_bars"),
            "--universe-csv", str(data_dir / "universe.csv"),
            "--start", str(start), "--end", str(end),
        ]
        if max_symbols is not None:
            cmd += ["--max-symbols", str(max_symbols)]
        run_cmd(cmd, cwd=repo_dir, log_path=data_dir / "build_v4.log")

    if "mirror" in stage_set:
        run_cmd(
            [
                sys.executable, "-m", "tools.build_symbol_major_mirror",
                "--prefix", mmap_prefix, "--out-dir", str(mirror_dir),
            ],
            cwd=repo_dir,
            log_path=data_dir / "build_mirror.log",
        )
        has_mirror = (mirror_dir / "mirror_meta.json").exists()

    if "labels" in stage_set:
        if labels_path.exists() and labels_path.stat().st_size > 0:
            print(f"[labels] {labels_path} already exists ({labels_path.stat().st_size} bytes); skipping", flush=True)
        else:
            cmd = [
                sys.executable, "-m", "tools.eval_jepa_probe", "labels",
                "--prefix", mmap_prefix, "--out", str(labels_path),
            ]
            if index_closes:
                cmd += ["--index-closes", index_closes]
            run_cmd(cmd, cwd=repo_dir, log_path=probe_dir / "labels.log")

    if "alpha158" in stage_set:
        if alpha_path.exists() and alpha_path.stat().st_size > 0:
            print(f"[alpha158] {alpha_path} already exists; skipping", flush=True)
        else:
            cmd = [
                sys.executable, "-m", "tools.eval_jepa_probe", "alpha158",
                "--prefix", mmap_prefix, "--out", str(alpha_path),
                "--start", str(probe_start), "--end", str(probe_end),
            ]
            if has_mirror:
                cmd += ["--symbol-major-dir", str(mirror_dir), "--num-workers", str(alpha158_workers)]
            run_cmd(cmd, cwd=repo_dir, log_path=probe_dir / "alpha158.log")

    arm_list = [a.strip() for a in arms.split(",") if a.strip()]
    extra_overrides = list(extra_override)
    if has_mirror and not any(o.startswith("data.symbol_major_dir=") for o in extra_overrides):
        extra_overrides.append(f"data.symbol_major_dir={mirror_dir}")
    if allow_cpu or not has_cuda:
        if not allow_cpu and not has_cuda and "train" in stage_set:
            raise click.ClickException("No CUDA GPU found and --allow-cpu not set")
        if allow_cpu:
            extra_overrides.append("trainer.allow_cpu=true")

    daily_dir = str(data_dir / "daily_bars") if (data_dir / "daily_bars" / "ohlcv.npy").exists() else None

    if "train" in stage_set:
        from tools.experiment_matrix import build_command

        for arm in arm_list:
            tb_def, mb_def = ARM_BATCH_DEFAULTS.get(arm, (128, 16))
            tb = train_batch or tb_def
            mb = micro_batch or mb_def
            if nproc_eff > 1 and tb % (nproc_eff * mb) != 0:
                # shrink micro so it divides train_batch and is >=2 (placebo needs micro>=2)
                candidates = [m for m in range(min(mb, tb // nproc_eff), 1, -1) if tb % (nproc_eff * m) == 0]
                if not candidates:
                    raise click.ClickException(f"arm {arm}: cannot make train_batch {tb} divisible by nproc*micro>=2")
                mb = candidates[0]
            local_dir = runs_dir / arm
            sync_arm = Path(sync_dir) / arm
            fund_kwargs = {}
            if arm == "mc-jepa-fund":
                meta_p = data_dir / "fund" / "fund_meta.json"
                fund_p = data_dir / "fund" / "fund_table.parquet"
                if not meta_p.exists() or not fund_p.exists():
                    raise click.ClickException("mc-jepa-fund arm requested but fund table/meta missing under data_dir/fund")
                fund_n = json.loads(meta_p.read_text())["fund_features"]
                fund_kwargs = {"fund_path": str(fund_p), "fund_features": fund_n}

            # Loop until total_training_steps reached, resuming automatically (handles VM preemption / crash).
            restart = 0
            while True:
                cmd, man = build_command(
                    arm, mmap_prefix, str(runs_dir), str(sync_dir), nproc=nproc_eff,
                    micro_batch=mb, train_batch=tb, steps=steps,
                    daily_dir=daily_dir, extra_overrides=extra_overrides, **fund_kwargs,
                )
                latest = find_checkpoints(str(local_dir), require_state=True)
                step_now = latest[-1][0] if latest else 0
                synced = find_checkpoints(str(sync_arm), require_state=True)
                step_sync = synced[-1][0] if synced else 0
                if step_now >= steps or step_sync >= steps:
                    print(f"[{arm}] already at step >= {steps} (local {step_now}, sync {step_sync}); skipping training", flush=True)
                    break
                if restart >= max_restarts:
                    raise RuntimeError(f"[{arm}] training failed {restart} times; giving up")
                t0 = time.time()
                try:
                    run_cmd(cmd, cwd=repo_dir, env_extra=man.get("env"), log_path=local_dir / "launcher.log")
                    break
                except Exception as e:
                    restart += 1
                    print(f"[{arm}] training exited with error after {time.time()-t0:.0f}s ({restart}/{max_restarts}): {e}", flush=True)
                    time.sleep(5 if allow_cpu else 20)

    arm_meta = _populate_arm_meta(arm_list, runs_dir, Path(sync_dir))
    if stage_set & {"probe", "package"} and not arm_meta:
        print("[warn] no checkpoints found for requested arms; nothing to probe/package", flush=True)

    if "probe" in stage_set:
        from tools.eval_jepa_probe import DECISION_TIME, time_suffix

        alpha_dt = _alpha_decision_time(alpha_path) if alpha_path.exists() else None
        for dt in (int(x) for x in probe_decision_times.split(",") if x.strip()):
            suffix = time_suffix(dt)
            for arm, meta in arm_meta.items():
                ckpt = Path(meta["checkpoint"])
                # Place probes outside global_step_* dirs so save_total_limit pruning never deletes results.
                out_dir = runs_dir / arm / "probes" / f"{ckpt.name}_t{dt}"
                out_dir.mkdir(parents=True, exist_ok=True)
                done_marker = out_dir / "probe_done.json"
                if done_marker.exists():
                    print(f"[probe] {arm} {ckpt.name} t={dt} already complete; skipping", flush=True)
                    continue
                for tag, extra_args in (("trained", []), ("random", ["--random-init", "--seed", "666"])):
                    emb_name = f"embeddings{suffix}.npz" if tag == "trained" else f"embeddings-random-init{suffix}.npz"
                    emb_path = out_dir / emb_name
                    run_cmd(
                        [
                            sys.executable, "-m", "tools.eval_jepa_probe", "embed",
                            "--checkpoint", str(ckpt), "--prefix", mmap_prefix, "--out", str(emb_path),
                            "--decision-time", str(dt), "--start", str(probe_start), "--end", str(probe_end),
                            "--batch-size", "2048", "--num-workers", str(probe_workers), *extra_args,
                        ],
                        cwd=repo_dir,
                        log_path=out_dir / f"embed_{tag}.log",
                    )
                for tag, emb_path in (
                    ("trained", out_dir / f"embeddings{suffix}.npz"),
                    ("random", out_dir / f"embeddings-random-init{suffix}.npz"),
                ):
                    probe_out = out_dir / f"probe-{tag}"
                    use_alpha = alpha_path.exists() and alpha_dt == dt
                    extra = ["--extra", str(alpha_path)] if use_alpha else []
                    run_cmd(
                        [
                            sys.executable, "-m", "tools.eval_jepa_probe", "probe",
                            "--embeddings", str(emb_path), "--labels", str(labels_path),
                            "--out-dir", str(probe_out), "--all-preds",
                            *extra,
                            "--features", (
                                "online,hand,online+hand,stats,hand_norm,online+stats"
                                + (",alpha158,online+alpha158" if use_alpha else "")
                            ),
                            "--tasks", (probe_tasks or "return,return_5d,return_20d,jump_1d,volatility") if dt == DECISION_TIME else "return_30min,volatility_30min",
                            "--train-start", str(probe_start),
                        ],
                        cwd=repo_dir,
                        log_path=out_dir / f"probe_{tag}.log",
                    )
                done_marker.write_text(
                    json.dumps({"checkpoint": str(ckpt), "step": meta["step"], "decision_time": dt, "finished_at": time.time()}, indent=2)
                )

    if "package" in stage_set:
        pkg_root = runs_dir / "_artifacts"
        pkg_root.mkdir(parents=True, exist_ok=True)
        bundles = []
        for arm, meta in arm_meta.items():
            ckpt = Path(meta["checkpoint"])
            run_root = runs_dir / arm  # config.yaml, train.log, launcher.log and probes/ live here
            bundle = pkg_root / f"{arm}_step{meta['step']}.tar.gz"
            # include model.safetensors (unlike the earlier pilot, weights are NEVER excluded)
            with tarfile.open(bundle, "w:gz") as tar:
                for f in ckpt.iterdir():
                    if f.is_file() and f.name in ("model.safetensors", "config.json", "config.yaml", "trainer_state.pt", "state.json"):
                        tar.add(f, arcname=f"{arm}/{ckpt.name}/{f.name}")
                for name in ("config.yaml", "train.log", "launcher.log"):
                    f = run_root / name
                    if f.exists():
                        tar.add(f, arcname=f"{arm}/{name}")
                probes_root = run_root / "probes"
                if probes_root.exists():
                    for f in probes_root.rglob("*"):
                        if not f.is_file():
                            continue
                        rel = f"{arm}/probes/{f.relative_to(probes_root)}"
                        if f.suffix in (".json", ".txt") or (f.name.startswith("pred-") and f.suffix == ".parquet" and f.stat().st_size < 50 * 1024**2):
                            tar.add(f, arcname=rel)
            shutil.copy2(bundle, Path(sync_dir) / bundle.name)
            bundles.append(str(bundle))
            if package_dir is not None:
                Path(package_dir).mkdir(parents=True, exist_ok=True)
                shutil.copy2(bundle, Path(package_dir) / bundle.name)
        print(f"Packaged artifacts (including model weights): {bundles}", flush=True)


if __name__ == "__main__":
    main()
