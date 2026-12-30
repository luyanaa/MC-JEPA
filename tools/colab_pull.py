"""Host-side (Mac / Linux) helper to back up Colab checkpoints to local disk and restore them into a fresh VM.

Why this exists: `colab drivemount` and interactive `drive.mount()` need a human browser prompt, so non-interactive
CLI Colab jobs keep checkpoints on the VM's local disk (which dies when Colab reclaims the VM after ~12h).
This script periodically tars the newest complete `global_step_<N>` checkpoint (model.safetensors + trainer_state.pt
+ per-rank RNG state) on the remote VM, downloads it to `--backup-root`, and can upload it into a new session's
`sync_dir/<arm>/global_step_<N>` so `trainer.resume_from_checkpoint=auto` resumes exactly where it stopped.

Usage (run on the host):
    python tools/colab_pull.py backup --session mcjepa --arm mc-jepa --backup-root ./colab_backups
    python tools/colab_pull.py loop --session mcjepa --arm mc-jepa --backup-root ./colab_backups --interval-sec 1800
    python tools/colab_pull.py restore --session mcjepa-new --arm mc-jepa --backup-root ./colab_backups \
        --sync-root /content/mcjepa_sync
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

COLAB_BIN = os.environ.get("COLAB_BIN") or shutil.which("colab") or str(Path.home() / ".local/bin" / "colab")


def _ssh_cmd(session: str) -> list[str]:
    # Pass -i explicitly when running under a sandbox that cannot read ~/.ssh/id_ed25519.
    cmd = [COLAB_BIN, "ssh", "-s", session]
    if os.environ.get("COLAB_SSH_KEY"):
        cmd += ["-i", os.environ["COLAB_SSH_KEY"]]
    return cmd


def _run(cmd: list[str], timeout: int = 600, stdin_text: str | None = None) -> str:
    cmd = list(cmd)
    if len(cmd) >= 2 and Path(cmd[0]).name == "colab" and cmd[1] == "ssh":
        session = cmd[cmd.index("-s") + 1]
        cmd = [*_ssh_cmd(session), *cmd[cmd.index("--") :]]
    p = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p.stdout


def find_latest_remote_ckpt(session: str, remote_dir: str) -> tuple[int, str]:
    # remote_dir may be the run dir or sync dir; check both local run and sync dirs inside the shell one-liner
    py = (
        "import glob, os, re\n"
        f"dirs = glob.glob({remote_dir!r} + '/global_step_*') + "
        f"glob.glob('/content/mcjepa_sync/' + {Path(remote_dir).name!r} + '/global_step_*')\n"
        "ok = []\n"
        "for d in dirs:\n"
        "    m = re.search(r'global_step_(\\d+)$', d)\n"
        "    if m and os.path.exists(d + '/model.safetensors') and os.path.exists(d + '/trainer_state.pt'):\n"
        "        ok.append((int(m.group(1)), d))\n"
        "ok.sort()\n"
        "if ok: print(ok[-1][0], ok[-1][1])\n"
    )
    out = _run([COLAB_BIN, "ssh", "-s", session, "--", "python3 -"], stdin_text=py).strip()
    lines = [ln.strip() for ln in out.splitlines() if ln.strip().split(" ")[0].isdigit()]
    if not lines:
        raise FileNotFoundError(f"no complete checkpoint found under {remote_dir} on session {session}")
    step_s, path = lines[-1].split(None, 1)
    return int(step_s), path.strip()


def _prune_local_backups(backup_root: Path, session: str, arm: str, keep: int) -> None:
    if keep <= 0:
        return
    base = Path(backup_root) / session / arm
    ckpts = sorted(
        [p for p in base.glob("global_step_*") if (p / "trainer_state.pt").exists()],
        key=lambda p: int(p.name.split("_")[-1]),
    )
    for old in ckpts[:-keep]:
        print(f"[backup] pruning old local backup {old}", flush=True)
        shutil.rmtree(old, ignore_errors=True)


def backup_once(session: str, arm: str, backup_root: Path, remote_run_root: str = "/content/mcjepa_runs", keep: int = 3) -> Path | None:
    remote_dir = f"{remote_run_root}/{arm}"
    step, ckpt = find_latest_remote_ckpt(session, remote_dir)
    dst_dir = Path(backup_root) / session / arm / f"global_step_{step}"
    if (dst_dir / "trainer_state.pt").exists() and (dst_dir / "model.safetensors").exists():
        print(f"[backup] step {step} already backed up at {dst_dir}")
        return dst_dir
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    remote_tar = f"/content/.ckpt_backup_{arm}_{step}.tar"
    ckpt_name = Path(ckpt).name
    parent = str(Path(ckpt).parent)
    _run([COLAB_BIN, "ssh", "-s", session, "--", f"tar -C {parent} -cf {remote_tar} {ckpt_name}"], timeout=900)
    with tempfile.TemporaryDirectory() as td:
        local_tar = Path(td) / "ckpt.tar"
        _run([COLAB_BIN, "download", "-s", session, remote_tar, str(local_tar)], timeout=1200)
        _run([COLAB_BIN, "ssh", "-s", session, "--", f"rm -f {remote_tar}"], timeout=60)
        tmp_extract = Path(td) / "extracted"
        tmp_extract.mkdir()
        with tarfile.open(local_tar) as tf:
            tf.extractall(tmp_extract, filter="data")
        src = tmp_extract / ckpt_name
        tmp_dst = dst_dir.with_name(dst_dir.name + ".tmp")
        if tmp_dst.exists():
            shutil.rmtree(tmp_dst)
        shutil.copytree(src, tmp_dst)
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        tmp_dst.rename(dst_dir)
    print(f"[backup] saved step {step} ({ckpt_name}) -> {dst_dir}")
    _prune_local_backups(backup_root, session, arm, keep)
    return dst_dir


def restore(session: str, arm: str, backup_root: Path, sync_root: str, backup_session: str | None = None) -> str:
    base = Path(backup_root) / (backup_session or session) / arm
    ckpts = sorted(base.glob("global_step_*"), key=lambda p: int(p.name.split("_")[-1]))
    ckpts = [p for p in ckpts if (p / "trainer_state.pt").exists()]
    if not ckpts:
        raise FileNotFoundError(f"no local backups under {base}")
    src = ckpts[-1]
    remote_parent = f"{sync_root}/{arm}"
    remote_ckpt = f"{remote_parent}/{src.name}"
    _run([COLAB_BIN, "ssh", "-s", session, "--", f"mkdir -p {remote_ckpt}.uploading {remote_parent}"])
    # upload files one by one into .uploading, then atomic mv to final path
    files = list(src.iterdir())
    for f in files:
        _run([COLAB_BIN, "upload", "-s", session, str(f), f"{remote_ckpt}.uploading/{f.name}"], timeout=1800)
    _run([COLAB_BIN, "ssh", "-s", session, "--", f"rm -rf {remote_ckpt} && mv {remote_ckpt}.uploading {remote_ckpt}"])
    print(f"[restore] uploaded {src.name} -> {remote_ckpt} (resume_from_checkpoint=auto will pull it)")
    return remote_ckpt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("backup", "loop", "restore"):
        p = sub.add_parser(name)
        p.add_argument("--session", required=True)
        p.add_argument("--arm", default="mc-jepa")
        p.add_argument("--backup-root", type=Path, default=Path("./colab_backups"))
        p.add_argument("--interval-sec", type=int, default=1800)
        p.add_argument("--sync-root", default="/content/mcjepa_sync")
        p.add_argument("--backup-session", default=None)
        p.add_argument("--keep", type=int, default=3, help="local max step backups kept per arm (0 = unlimited)")
    args = ap.parse_args()
    if args.cmd == "backup":
        backup_once(args.session, args.arm, args.backup_root, keep=args.keep)
    elif args.cmd == "loop":
        while True:
            try:
                backup_once(args.session, args.arm, args.backup_root, keep=args.keep)
            except Exception as e:
                print(f"[backup] WARN: {e}")
            time.sleep(args.interval_sec)
    else:
        restore(args.session, args.arm, args.backup_root, args.sync_root, args.backup_session)


if __name__ == "__main__":
    main()
