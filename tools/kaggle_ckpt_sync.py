"""Persist trainer checkpoints to a private Kaggle Dataset (bypasses local laptop disk and Colab VM expiry).

Uploads raw checkpoint files directly with flat encoded filenames ``<arm>_global_step_<N>__<filename>``
(e.g. ``mc-jepa_global_step_1500__trainer_state.pt``). Raw ``.safetensors`` / ``.pt`` / ``.json`` files are stored
verbatim by Kaggle, unlike ``.tar.gz`` archives which Kaggle unpacks server-side into nested folders. Kaggle
dataset versions are immutable snapshots, so any historical version remains downloadable.

Usage (on Colab/Kaggle VM with Kaggle credentials configured and kaggle>=2.2):
    PYTHONPATH=. python -m tools.kaggle_ckpt_sync loop \
        --sync-dir /content/mcjepa_sync --dataset robinlu2001/mcjepa-20k-checkpoints --interval-sec 180

    PYTHONPATH=. python -m tools.kaggle_ckpt_sync restore \
        --sync-dir /content/mcjepa_sync --dataset robinlu2001/mcjepa-20k-checkpoints
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import click

STEP_DIR_RE = re.compile(r"^global_step_(\d+)$")
FLAT_FILE_RE = re.compile(r"^(.+)_global_step_(\d+)__(.+)$")
KEEP_FILES = ("model.safetensors", "trainer_state.pt", "config.json")


def _find_kaggle() -> str:
    return os.environ.get("KAGGLE_BIN") or shutil.which("kaggle") or str(Path.home() / ".local/bin" / "kaggle")


def find_complete_checkpoints(sync_dir: Path, arm: str | None = None, keep: int = 2) -> list[tuple[str, int, Path]]:
    """Return [(arm, step, path)] for complete checkpoints (trainer_state.pt exists), newest per arm kept."""
    out: list[tuple[str, int, Path]] = []
    if not sync_dir.exists():
        return out
    arm_dirs = [sync_dir / arm] if arm else [p for p in sorted(sync_dir.iterdir()) if p.is_dir()]
    for ad in arm_dirs:
        if not ad.is_dir():
            continue
        found: list[tuple[int, Path]] = []
        for p in ad.iterdir():
            m = STEP_DIR_RE.match(p.name)
            if m and p.is_dir() and (p / "trainer_state.pt").is_file() and (p / "model.safetensors").is_file():
                found.append((int(m.group(1)), p))
        found.sort(key=lambda x: x[0], reverse=True)
        for step, p in found[:keep]:
            out.append((ad.name, step, p))
    return sorted(out, key=lambda x: (x[0], x[1]))


def _atomic_copy(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + f".tmp-{os.getpid()}")
    if tmp.exists():
        tmp.unlink()
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def stage_selected(ckpts: list[tuple[str, int, Path]], staging: Path, keep: int = 2, dataset_slug: str = "mcjepa-20k") -> list[str]:
    """Copy newest ``keep`` per arm into ``staging`` as flat ``<arm>_global_step_<N>__<file>`` files; prune stale ones."""
    staging.mkdir(parents=True, exist_ok=True)
    per_arm: dict[str, list[int]] = {}
    for arm, step, _ in ckpts:
        per_arm.setdefault(arm, []).append(step)
    keep_by_arm = {arm: set(sorted(set(st), reverse=True)[:keep]) for arm, st in per_arm.items()}
    selected = [(a, s, p) for a, s, p in ckpts if s in keep_by_arm[a]]

    wanted: set[str] = set()
    staged_names: list[str] = []
    for arm, step, src_dir in selected:
        for fname in KEEP_FILES:
            src = src_dir / fname
            if not src.is_file():
                continue
            out_name = f"{arm}_global_step_{step}__{fname}"
            dst = staging / out_name
            # only copy if missing or byte size differs (immutable checkpoint dir content)
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                _atomic_copy(src, dst)
            wanted.add(out_name)
            if fname in ("model.safetensors", "trainer_state.pt"):
                staged_names.append(out_name)

    for f in list(staging.iterdir()):
        if f.name == "dataset-metadata.json" or f.name == "latest_state.json":
            continue
        if FLAT_FILE_RE.match(f.name) and f.name not in wanted:
            f.unlink(missing_ok=True)
        elif f.name.endswith(".tmp") or ".tmp-" in f.name:
            f.unlink(missing_ok=True)
        elif not FLAT_FILE_RE.match(f.name) and f.is_file() and f.name != "dataset-metadata.json" and f.name != "latest_state.json":
            # remove stale legacy tar.gz from earlier runs
            if f.suffix in (".gz", ".tgz"):
                f.unlink(missing_ok=True)

    manifest = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_slug": dataset_slug,
        "files": sorted(wanted),
    }
    (staging / "latest_state.json").write_text(json.dumps(manifest, indent=2))
    return sorted({f"{arm}_global_step_{step}__trainer_state.pt" for arm, step, _ in selected})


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
            p2 = _run_kaggle(["datasets", "version", "-p", str(staging), "-m", message, "-t", "-q"], kaggle_bin)
            if p2.returncode != 0:
                raise RuntimeError(
                    f"kaggle datasets create failed: {p.stdout[-1000:]} {p.stderr[-1000:]}; "
                    f"version also failed: {p2.stderr[-1000:]}"
                )


def _resolve_ids(dataset: str, username: str | None) -> str:
    if "/" in dataset:
        return dataset
    uname = username or os.environ.get("KAGGLE_USERNAME")
    cf = Path.home() / ".kaggle" / "credentials.json"
    if not uname and cf.exists():
        uname = json.loads(cf.read_text()).get("username")
    assert uname, "provide --username or Kaggle credentials"
    return f"{uname}/{dataset}"


@click.group()
def cli() -> None:
    pass


@cli.command("once")
@click.option("--sync-dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--dataset", default="mcjepa-20k-checkpoints", show_default=True, help="dataset slug (or user/slug)")
@click.option("--username", default=None)
@click.option("--arm", default=None)
@click.option("--keep", default=2, show_default=True)
@click.option("--staging-dir", default="/tmp/mcjepa_kaggle_staging", type=click.Path(file_okay=False, path_type=Path))
@click.option("--kaggle-bin", default=None)
def once_cmd(sync_dir, dataset, username, arm, keep, staging_dir, kaggle_bin) -> None:
    kb = kaggle_bin or _find_kaggle()
    dataset_id = _resolve_ids(dataset, username)
    slug = dataset_id.split("/", 1)[1]
    ckpts = find_complete_checkpoints(Path(sync_dir), arm, keep)
    names = stage_selected(ckpts, Path(staging_dir), keep, slug)
    if not names:
        print("[kaggle-sync] no complete checkpoints yet")
        return
    steps = [int(re.search(r"_global_step_(\d+)__", n).group(1)) for n in names]
    upload_version(kb, dataset_id, Path(staging_dir), f"{slug} checkpoints",
                   f"ckpt steps {sorted(set(steps))}, files={len(list(Path(staging_dir).glob('*__*')))}")
    print(f"[kaggle-sync] uploaded steps {sorted(set(steps))} to {dataset_id} ({len(names)} step markers)", flush=True)


@cli.command("loop")
@click.option("--sync-dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--dataset", default="mcjepa-20k-checkpoints", show_default=True)
@click.option("--username", default=None)
@click.option("--arm", default=None)
@click.option("--keep", default=2, show_default=True)
@click.option("--interval-sec", default=120, show_default=True)
@click.option("--staging-dir", default="/tmp/mcjepa_kaggle_staging", type=click.Path(file_okay=False, path_type=Path))
@click.option("--kaggle-bin", default=None)
def loop_cmd(sync_dir, dataset, username, arm, keep, interval_sec, staging_dir, kaggle_bin) -> None:
    last_sig = None
    while True:
        try:
            ckpts = find_complete_checkpoints(Path(sync_dir), arm, keep)
            sig = [(a, s) for a, s, _ in ckpts]
            if ckpts and sig != last_sig:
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
                else:
                    print(f"[kaggle-sync] upload error: {r.exception or r.output[-500:]}", flush=True)
        except Exception as e:  # keep watcher alive across transient network errors
            print(f"[kaggle-sync] watcher error: {e}", flush=True)
        time.sleep(interval_sec)


def extract_checkpoint_files_from_download(dl_dir: Path, sync_dir: Path) -> list[tuple[str, int]]:
    """Restore flat ``<arm>_global_step_<N>__<file>`` files into ``<sync_dir>/<arm>/global_step_<N>/<file>``."""
    # Expand any downloaded zip(s) into a subdir; collect flat files anywhere below dl_dir
    for zp in list(dl_dir.rglob("*.zip")):
        target = zp.parent / f"unzipped_{zp.stem}"
        target.mkdir(exist_ok=True)
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(target)

    grouped: dict[tuple[str, int], dict[str, Path]] = {}
    for f in dl_dir.rglob("*"):
        if not f.is_file() or f.suffix == ".zip" or f.name == "dataset-metadata.json":
            continue
        m = FLAT_FILE_RE.match(f.name)
        if m:
            arm, step, fname = m.group(1), int(m.group(2)), m.group(3)
            # guard path traversal in suffix
            if "/" in fname or ".." in fname:
                continue
            grouped.setdefault((arm, step), {})[fname] = f

    restored: list[tuple[str, int]] = []
    for (arm, step), fmap in sorted(grouped.items()):
        if "trainer_state.pt" not in fmap or "model.safetensors" not in fmap:
            continue  # incomplete set (partial Kaggle version) -> skip, never overwrite with partial
        ck_dir = sync_dir / arm / f"global_step_{step}"
        ck_dir.mkdir(parents=True, exist_ok=True)
        for fname, src in fmap.items():
            _atomic_copy(src, ck_dir / fname)
        os.utime(ck_dir, None)
        restored.append((arm, step))
    return restored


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
    restored = extract_checkpoint_files_from_download(work_dir, Path(sync_dir))
    for arm, step in restored:
        print(f"[kaggle-sync] restored {arm} step {step} -> {Path(sync_dir) / arm / f'global_step_{step}'}", flush=True)
    if not restored:
        raise RuntimeError("no complete checkpoint file sets found in downloaded Kaggle dataset")
    shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    cli()
