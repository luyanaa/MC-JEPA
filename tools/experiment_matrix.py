"""Build torchrun commands for the 4 consolidated configs and the core MC-JEPA ablation arms.

Replaces the standalone mcjepa_repro matrix. All arms default to 20,000 steps, full trainer resume
(``trainer.resume_from_checkpoint=auto``) and persistent mirroring (``trainer.sync_dir=...``) for Colab/Kaggle.

Usage (print commands + write manifest JSON; pass --execute to run sequentially):
  PYTHONPATH=. python tools/experiment_matrix.py \
      --prefix /content/data/mmap-v4/all-ohlcv \
      --runs-dir /content/runs --sync-root /content/drive/MyDrive/mcjepa/runs \
      --nproc 1 --arms mc-jepa,mc-jepa-l0,mc-jepa-placebo,series-jepa --out runs_matrix.json
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "mc_jepa" / "configs" / "panel"

# arm name -> (base config name, Hydra overrides relative to that config)
ARMS: dict[str, tuple[str, list[str]]] = {
    # Four canonical baselines / configs
    "series-jepa": ("jepa-series-10m", []),
    "panel-factorized": ("jepa-panel-factorized-10m", []),
    "mc-jepa": ("mc-jepa-panel-10m", []),
    "mc-jepa-fund": ("mc-jepa-fund-panel-10m", []),
    # Core paper ablations on top of the paper MC-JEPA config
    "mc-jepa-l0": ("mc-jepa-panel-10m", ["model.condition_weight=0.0"]),
    "mc-jepa-l0.25": ("mc-jepa-panel-10m", ["model.condition_weight=0.25"]),
    "mc-jepa-l0.5": ("mc-jepa-panel-10m", ["model.condition_weight=0.5"]),
    "mc-jepa-l1": ("mc-jepa-panel-10m", ["model.condition_weight=1.0"]),
    "mc-jepa-placebo": ("mc-jepa-panel-10m", ["model.condition_placebo=true"]),
    "mc-jepa-k4": ("mc-jepa-panel-10m", ["model.condition_dim=4"]),
    "mc-jepa-scale-token": ("mc-jepa-panel-10m", ["model.scale_token=true"]),
    "mc-jepa-scale-aux": ("mc-jepa-panel-10m", ["model.scale_token=true", "model.scale_aux_weight=0.1"]),
    "mc-jepa-daily20": ("mc-jepa-panel-10m", ["model.daily_lookback=20"]),
    # Official README factorized panel at H800 pool settings
    "panel-factorized-h800": (
        "jepa-panel-factorized-10m",
        ["data.train.max_symbols=1024", "data.val.max_symbols=1024", "model.context_symbols=0"],
    ),
}

CORE_DEFAULT_ARMS = ("series-jepa", "panel-factorized", "mc-jepa-l0", "mc-jepa", "mc-jepa-placebo")


def build_command(
    arm: str,
    prefix: str,
    runs_dir: str,
    sync_root: str | None,
    nproc: int = 1,
    micro_batch: int | None = None,
    train_batch: int | None = None,
    steps: int = 20000,
    daily_dir: str | None = None,
    fund_path: str | None = None,
    fund_features: int | None = None,
    seed: int | None = None,
    extra_overrides: list[str] | None = None,
) -> tuple[list[str], dict]:
    base_cfg, overrides = ARMS[arm]
    out_dir = f"{runs_dir.rstrip('/')}/{arm}" + (f"-s{seed}" if seed is not None else "")
    sync_dir = f"{sync_root.rstrip('/')}/{arm}" if sync_root else None
    extra = list(overrides)
    if daily_dir and "daily" in arm:
        extra.append(f"data.daily_dir={daily_dir}")
    if arm == "mc-jepa-fund":
        if not fund_path or not fund_features:
            raise ValueError("mc-jepa-fund arm requires --fund-path and --fund-features (from fund_meta.json)")
        extra += [f"data.fund_path={fund_path}", f"model.fund_features={fund_features}"]
    if micro_batch is not None:
        extra.append(f"data.micro_batch_size_per_gpu={micro_batch}")
    if train_batch is not None:
        extra.append(f"data.train_batch_size={train_batch}")
    if seed is not None:
        extra.append(f"data.seed={seed}")
    if extra_overrides:
        extra.extend(extra_overrides)

    cfg_path = CONFIG_DIR / f"{base_cfg}.yaml"
    cfg = OmegaConf.load(cfg_path)
    micro = micro_batch or int(cfg.data.micro_batch_size_per_gpu)
    tb = train_batch or int(cfg.data.train_batch_size)
    if arm == "mc-jepa-placebo" and micro < 2:
        raise ValueError(f"placebo arm needs micro_batch >= 2, got {micro}")
    if tb % (nproc * micro) != 0:
        raise ValueError(f"arm {arm}: train_batch {tb} not divisible by nproc*micro = {nproc * micro}")

    overrides_all = [
        f"data.train.prefix={prefix}",
        f"data.val.prefix={prefix}",
        f"data.total_training_steps={steps}",
        f"trainer.default_local_dir={out_dir}",
        "trainer.resume_from_checkpoint=auto",
        *extra,
    ]
    if sync_dir:
        overrides_all.append(f"trainer.sync_dir={sync_dir}")

    import os
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    child_env = {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}
    if nproc == 1:
        # Direct module launch avoids torch elastic's internal TCPStore binding to socket.gethostname(), which
        # hangs when the machine hostname is not in /etc/hosts (seen on macOS). Uses env:// with 127.0.0.1.
        child_env.update({"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"})
        cmd = [sys.executable, "-m", "mc_jepa.trainer.panel_jepa_trainer", f"--config-name={base_cfg}", *overrides_all]
    else:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
               "-m", "mc_jepa.trainer.panel_jepa_trainer", f"--config-name={base_cfg}", *overrides_all]
    manifest = {
        "arm": arm,
        "base_config": base_cfg,
        "local_dir": out_dir,
        "sync_dir": sync_dir,
        "micro_batch_size_per_gpu": micro,
        "train_batch_size": tb,
        "steps": steps,
        "overrides": overrides_all,
        "env": child_env,
        "command": "cd " + shlex.quote(str(REPO_ROOT)) + " && PYTHONPATH=. " + " ".join(k + "=" + v for k, v in child_env.items()) + " " + shlex.join(cmd),
    }
    return cmd, manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True, help="v4 mmap prefix (series config also accepts v3)")
    ap.add_argument("--runs-dir", default="/content/runs", help="fast local disk run directories (Colab/Kaggle VM)")
    ap.add_argument("--sync-root", default=None, help="persistent checkpoint mirror root (e.g. Google Drive)")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--train-batch", type=int, default=None)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seeds", default="666", help="comma-separated seeds (paper uses 3 seeds)")
    ap.add_argument("--arms", default=",".join(CORE_DEFAULT_ARMS), help=f"comma-separated of {sorted(ARMS)}")
    ap.add_argument("--daily-dir", default=None)
    ap.add_argument("--fund-path", default=None)
    ap.add_argument("--fund-features", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None, help="write JSON manifest here")
    ap.add_argument("--execute", action="store_true", help="run arms sequentially via subprocess")
    args = ap.parse_args()

    manifests = []
    for arm in args.arms.split(","):
        arm = arm.strip()
        for s in (int(x) for x in args.seeds.split(",") if x.strip()):
            seed = s if args.seeds != "666" else None  # keep canonical dir name for the default single seed
            cmd, man = build_command(
                arm, args.prefix, args.runs_dir, args.sync_root, nproc=args.nproc,
                micro_batch=args.micro_batch, train_batch=args.train_batch, steps=args.steps,
                daily_dir=args.daily_dir, fund_path=args.fund_path, fund_features=args.fund_features, seed=seed,
            )
            manifests.append(man)
            print(f"# {arm} (seed {s})\n{man['command']}\n")
            if args.execute:
                import os

                subprocess.run(cmd, cwd=REPO_ROOT, env=dict(os.environ, **man.get("env", {})), check=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(manifests, indent=2))


if __name__ == "__main__":
    main()
