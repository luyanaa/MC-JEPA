"""Persist trainer checkpoints to a private Kaggle Dataset (bypasses local laptop disk and Colab VM expiry).

Works on the remote VM directly (uploads a few hundred MB per checkpoint over datacenter egress in seconds).
Each published dataset version contains flat ``.tar.gz`` archives of the newest ``--keep`` checkpoints per arm
plus an optional summary JSON. Kaggle versions are immutable snapshots, so every historical version remains
downloadable even if later versions rotate to newer steps.

Usage (on Colab/Kaggle VM with Kaggle credentials configured):
    PYTHONPATH=. python -m tools.kaggle_ckpt_sync once \
        --sync-dir /content/mcjepa_sync --dataset mcjepa-20k-checkpoints

    PYTHONPATH=. python -m tools.kaggle_ckpt_sync loop \
        --sync-dir /content/mcjepa_sync --dataset mcjepa-20k-checkpoints --interval-sec 120

    PYTHONPATH=. python -m tools.kaggle_ckpt_sync restore \
        --sync-dir /content/mcjepa_sync --dataset mcjepa-20k-checkpoints
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import click

STEP_RE = re.compile(r"^global_step_(\d+)$")


def _find_kaggle() -> str:
    return os.environ.get("KAGGLE_BIN") or shutil.which("kaggle") or str(Path.home() / ".local/bin" / "kaggle")


def find_complete_checkpoints(sync_dir: Path, arm: str | None = None, keep: int = 2) -> list[tuple[str, int, Path]]:
    """Return [(arm, step, path)] for complete checkpoints (trainer_state.pt exists), newest per arm kept."""
    out: list[tuple[str, int, Path]] = []
    arm_dirs = [sync_dir / arm] if arm else [p for p in sorted(sync_dir.iterdir()) if p.is_dir()]
    for ad in arm_dirs:
        if not ad.is_dir():
            continue
        found: list[tuple[int, Path]] = []
        for p in ad.iterdir():
            m = STEP_RE.match(p.name)
            if m and p.is_dir() and (p / "trainer_state.pt").is_file():
                found.append((int(m.group(1)), p))
        found.sort(key=lambda x: x[0], reverse=True)
        for step, p in found[:keep]:
            out.append((ad.name, step, p))
    return sorted(out, key=lambda x: (x[0], x[1]))


def stage_bundle(ckpt_dir: Path, staging: Path, arm: str, step: int) -> Path:
    """Tar ``ckpt_dir`` (model.safetensors, trainer_state.pt, config files) atomically into staging dir."""
    archive_name = f"{arm}_global_step_{step}.tar.gz"
    dst = staging / archive_name
    marker = staging / f".{archive_name}.done.json"
    st = ckpt_dir.stat()
    sig = {"mtime_ns": st.st_mtime_ns, "size_src": str(ckpt_dir)}
    if dst.exists() and marker.exists() and json.loads(marker.read_text()).get("mtime_ns") == st.st_mtime_ns:
        return dst
    tmp = staging / (archive_name + ".tmp")
    include_names = {
        "model.safetensors", "config.json", "trainer_state.pt", "state.json", "config.yaml",
        "generation_config.json", "chat_template.jinja",
    }
    with tarfile.open(tmp, "w:gz") as tf:
        for f in sorted(ckpt_dir.iterdir()):
            if f.is_file() and (f.name in include_names or f.suffix == ".json"):
                tf.add(f, arcname=f"{ckpt_dir.name}/{f.name}")
    os.replace(tmp, dst)
    marker.write_text(json.dumps(sig))
    # prune old archives and markers for the same arm beyond newest keep
    archives = sorted(
        staging.glob(f"{arm}_global_step_*.tar.gz"),
        key=lambda p: int(re.search(r"_global_step_(\d+)\.tar\.gz$", p.name).group(1)),
        reverse=True,
    )
    for old in archives[2:]:
        old.unlink(missing_ok=True)
        (staging / f".{old.name}.done.json").unlink(missing_ok=True)
    return dst


def stage_selected(ckpts: list[tuple[str, int, Path]], staging: Path, keep: int = 2, dataset_slug: str = "mcjepa-20k") -> list[str]:
    staging.mkdir(parents=True, exist_ok=True)
    # Clean staging of any non-current step archives beyond keep per arm
    wanted: set[str] = set()
    per_arm: dict[str, list[int]] = {}
    for arm, step, _ in ckpts:
        per_arm.setdefault(arm, []).append(step)
    keep_by_arm: dict[str, set[int]] = {}
    for arm, steps in per_arm.items():
        uniq = sorted(set(steps), reverse=True)[:keep]
        keep_by_arm[arm] = set(uniq)
    selected = [(a, s, p) for a, s, p in ckpts if s in keep_by_arm[a]]
    names = []
    for arm, step, p in selected:
        arc = stage_bundle(p, staging, arm, step)
        wanted.add(arc.name)
        names.append(arc.name)
    for f in staging.glob("*_global_step_*.tar.gz"):
        if f.name not in wanted:
            f.unlink(missing_ok=True)
            (staging / f".{f.name}.done.json").unlink(missing_ok=True)
    # remove any stale tar.gz from other runs not in wanted? Only ours with _global_step_ pattern (safe).
    manifest = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_slug": dataset_slug,
        "archives": sorted(names),
    }
    (staging / "latest_state.json").write_text(json.dumps(manifest, indent=2))
    return sorted(names)


def write_metadata(staging: Path, dataset_id: str, title: str) -> None:
    meta = {"title": title, "id": dataset_id, "licenses": [{"name": "CC0-1.0"}]}
    (staging / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))


def _run_kaggle(args: list[str], kaggle_bin: str) -> subprocess.CompletedProcess:
    return subprocess.run([kaggle_bin, *args], capture_output=True, text=True, timeout=1800)


def dataset_exists(kaggle_bin: str, dataset_id: str) -> bool:
    p = _run_kaggle(["datasets", "files", dataset_id], kaggle_bin)
    return p.returncode == 0


def upload_version(kaggle_bin: str, dataset_id: str, staging: Path, title: str, message: str) -> None:
    write_metadata(staging, dataset_id, title)
    if dataset_exists(kaggle_bin, dataset_id):
        p = _run_kaggle(["datasets", "version", "-p", str(staging), "-m", message, "-t", "-q"], kaggle_bin)
        if p.returncode != 0:
            raise RuntimeError(f"kaggle datasets version failed: {p.stdout[-1500:]} {p.stderr[-1500:]}")
    else:
        p = _run_kaggle(["datasets", "create", "-p", str(staging), "-t", "-q"], kaggle_bin)
        if p.returncode != 0:
            # race or slug mismatch: try version once before giving up
            p2 = _run_kaggle(["datasets", "version", "-p", str(staging), "-m", message, "-t", "-q"], kaggle_bin)
            if p2.returncode != 0:
                raise RuntimeError(
                    f"kaggle datasets create failed: {p.stdout[-1000:]} {p.stderr[-1000:]}; "
                    f"version also failed: {p2.stderr[-1000:]}"
                )


@click.group()
def cli() -> None:
    pass


@cli.command("once")
@click.option("--sync-dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--dataset", default="mcjepa-20k-checkpoints", show_default=True, help="dataset slug (or user/slug)")
@click.option("--username", default=None, help="Kaggle username (default: from credentials.json)")
@click.option("--arm", default=None, help="only sync this arm subdir")
@click.option("--keep", default=2, show_default=True)
@click.option("--staging-dir", default="/tmp/mcjepa_kaggle_staging", type=click.Path(file_okay=False, path_type=Path))
@click.option("--kaggle-bin", default=None)
def once_cmd(sync_dir, dataset, username, arm, keep, staging_dir, kaggle_bin) -> None:
    kb = kaggle_bin or _find_kaggle()
    if "/" in dataset:
        dataset_id = dataset
    else:
        uname = username
        if not uname:
            for cf in (Path.home() / ".kaggle" / "credentials.json",):
                if cf.exists():
                    uname = json.loads(cf.read_text())["username"]
        uname = uname or os.environ.get("KAGGLE_USERNAME")
        assert uname, "provide --username or Kaggle credentials"
        dataset_id = f"{uname}/{dataset}"
    slug = dataset_id.split("/", 1)[1]
    ckpts = find_complete_checkpoints(sync_dir, arm, keep)
    staging_dir = Path(staging_dir)
    names = stage_selected(ckpts, staging_dir, keep, slug)
    if not names:
        print("[kaggle-sync] no complete checkpoints yet")
        return
    max_step = max((int(n.rsplit("_", 1)[1].split(".")[0]) for n in names), default=0)
    upload_version(kb, dataset_id, staging_dir, f"{slug} checkpoints", f"sync {', '.join(names)} (max step {max_step})")
    print(f"[kaggle-sync] uploaded {len(names)} archives to {dataset_id}: {names}", flush=True)


@cli.command("loop")
@click.option("--sync-dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--dataset", default="mcjepa-20k-checkpoints", show_default=True)
@click.option("--username", default=None)
@click.option("--arm", default=None)
@click.option("--keep", default=2, show_default=True)
@click.option("--interval-sec", default=120, show_default=True)
@click.option("--staging-dir", default="/tmp/mcjepa_kaggle_staging", type=click.Path(file_okay=False, path_type=Path))
@click.option("--kaggle-bin", default=None)
@click.option("--once", "once_only", is_flag=True, help="run one pass then exit (after first successful upload)")
def loop_cmd(sync_dir, dataset, username, arm, keep, interval_sec, staging_dir, kaggle_bin, once_only) -> None:
    last_sig = None
    while True:
        try:
            ckpts = find_complete_checkpoints(Path(sync_dir), arm, keep)
            sig = [(a, s) for a, s, _ in ckpts]
            if ckpts and (sig != last_sig):
                from click.testing import CliRunner

                args = ["--sync-dir", str(sync_dir), "--dataset", dataset, "--keep", str(keep),
                        "--staging-dir", str(staging_dir)]
                if username:
                    args += ["--username", username]
                if arm:
                    args += ["--arm", arm]
                if kaggle_bin:
                    args += ["--kaggle-bin", kaggle_bin]
                r = CliRunner().invoke(once_cmd, args)
                print(r.output.rstrip(), flush=True)
                if r.exit_code == 0:
                    last_sig = sig
                    if once_only:
                        return
                else:
                    print(f"[kaggle-sync] upload error: {r.exception or r.output[-500:]}", flush=True)
        except Exception as e:  # keep watcher alive across transient network errors
            print(f"[kaggle-sync] watcher error: {e}", flush=True)
        time.sleep(interval_sec)


@cli.command("restore")
@click.option("--sync-dir", required=True, type=click.Path(file_okay=False, path_type=Path), help="destination sync_dir")
@click.option("--dataset", required=True, help="user/slug")
@click.option("--work-dir", default="/tmp/mcjepa_kaggle_restore", type=click.Path(file_okay=False, path_type=Path))
@click.option("--kaggle-bin", default=None)
def restore_cmd(sync_dir, dataset, work_dir, kaggle_bin) -> None:
    kb = kaggle_bin or _find_kaggle()
    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    p = _run_kaggle(["datasets", "download", "-d", dataset, "-p", str(work_dir)], kb)
    if p.returncode != 0:
        raise RuntimeError(f"kaggle datasets download failed: {p.stderr[-1500:]}")
    import zipfile

    zips = list(work_dir.glob("*.zip"))
    tars: list[Path] = []
    if zips:
        with zipfile.ZipFile(zips[0]) as zf:
            zf.extractall(work_dir / "unzipped")
        tars = list((work_dir / "unzipped").rglob("*.tar.gz"))
    else:
        tars = list(work_dir.glob("*.tar.gz"))
    sync_dir.mkdir(parents=True, exist_ok=True)
    for t in sorted(tars):
        m = re.match(r"(.+)_global_step_(\d+)\.tar\.gz$", t.name)
        if not m:
            continue
        arm, step = m.group(1), int(m.group(2))
        dst_arm = sync_dir / arm
        dst_arm.mkdir(parents=True, exist_ok=True)
        with tarfile.open(t, "r:gz") as tf:
            tf.extractall(dst_arm)
        # write a fresh mtime so trainer prefers the restored checkpoint
        ck = dst_arm / f"global_step_{step}"
        if ck.exists():
            os.utime(ck, None)
        print(f"[kaggle-sync] restored {arm} step {step} -> {dst_arm / f'global_step_{step}'}", flush=True)
    shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    cli()
