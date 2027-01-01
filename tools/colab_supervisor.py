"""Host-side supervisor for long 20k-step MC-JEPA runs on Colab T4 across 12h VM rollovers.

Architecture:
- Training runs on a Colab T4 VM via ``tools.remote_pipeline --stages train`` with exact-resume checkpoints
  mirrored to the VM's ``sync_dir`` (``trainer.sync_dir``), plus ``save_time_interval_sec`` timed saves.
- A detached on-VM ``tools.kaggle_ckpt_sync loop`` uploads the newest complete checkpoints from ``sync_dir``
  to a private Kaggle Dataset (no laptop disk needed, survives VM reclamation).
- This host supervisor polls the active VM over ``colab exec`` (HTTPS/Jupyter, no SSH slot needed):
  * ensures the symbol-major mirror finishes (restarts its resumable builder if dead),
  * ensures training and the Kaggle uploader stay running,
  * optionally runs symbol-major Alpha158 at low CPU priority (``nice``) once the mirror is done,
  * if the VM becomes unreachable (12h cap / preemption), allocates a fresh T4 session, installs deps, restores
    the latest checkpoints from the Kaggle Dataset into ``sync_dir``, and resumes training with
    ``trainer.resume_from_checkpoint=auto`` (exact cursor + RNG restoration).

Usage (host):
    PYTHONPATH=. python -m tools.colab_supervisor run \
        --session mcjepa-20k --repo-sha 98ca35b... --steps 20000 --arms mc-jepa \
        --dataset mcjepa-20k-checkpoints --state-file /tmp/mcjepa_supervisor_state.json
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import click


def remote_status_script(repo: str, data_dir: str, runs_dir: str, sync_dir: str, arm: str, steps: int, dataset_id: str) -> str:
    return f'''
import json, os, glob, subprocess
out = {{}}
def ckpts(root):
    d = os.path.join(root, {arm!r})
    res = []
    if os.path.isdir(d):
        for p in glob.glob(os.path.join(d, "global_step_*")):
            if os.path.isfile(os.path.join(p, "trainer_state.pt")):
                try:
                    res.append((int(os.path.basename(p).split("_")[-1]), os.path.getmtime(p)))
                except Exception:
                    pass
    return max(res) if res else None
mp = os.path.join({data_dir!r}, "symmajor", "mirror_progress.json")
mprog = json.load(open(mp)) if os.path.exists(mp) else {{}}
out["mirror_complete"] = bool(mprog.get("complete"))
out["mirror_next_t"] = mprog.get("next_t", 0)
mprefix = os.path.join({data_dir!r}, "mmap-v4", "all-ohlcv")
out["mmap_complete"] = os.path.exists(mprefix + ".idx") and os.path.exists(mprefix + ".bin")
import shutil as _sh
out["deps_ready"] = os.path.isdir(os.path.join({repo!r}, "mc_jepa")) and (_sh.which("kaggle") is not None)
pr = subprocess.run(["bash", "-lc", "ps -eo pid,pcpu,args"], capture_output=True, text=True).stdout
lines = [l for l in pr.splitlines() if "python" in l and "ps -eo" not in l]
out["bootstrap_alive"] = any("mcjepa_bootstrap.py" in l and "remote_status" not in l for l in lines)
out["mirror_alive"] = any("tools.build_symbol_major_mirror" in l for l in lines)
out["train_driver_alive"] = any("tools.remote_pipeline --stages train" in l or ("tools.remote_pipeline" in l and "train" in l and "-u" in l) for l in lines)
out["trainer_proc_alive"] = any("panel_jepa_trainer" in l for l in lines)
out["uploader_alive"] = any("kaggle_ckpt_sync" in l and "loop" in l for l in lines)
out["alpha158_alive"] = any("tools.eval_jepa_probe alpha158" in l for l in lines)
out["alpha158_exists"] = os.path.exists(os.path.join({data_dir!r}, "probe", "alpha158.npz"))
local_best = ckpts({runs_dir!r})
sync_best = ckpts({sync_dir!r})
out["local_step"] = local_best[0] if local_best else 0
out["sync_step"] = sync_best[0] if sync_best else 0
out["train_done"] = max(out["local_step"], out["sync_step"]) >= {steps}
tl = os.path.join({runs_dir!r}, {arm!r}, "train.log")
tail = ""
if os.path.exists(tl):
    lines_t = open(tl, errors="ignore").readlines()[-4:]
    tail = "".join(lines_t)[-600:]
out["train_log_tail"] = tail
print("REMOTE_JSON " + json.dumps(out))
'''


def decide_action(remote: dict | None, exec_fail_count: int, max_exec_failures: int = 3) -> str:
    """Pure decision function (unit-tested)."""
    if remote is None:
        return "rotate_session" if exec_fail_count >= max_exec_failures else "retry_poll"
    if remote.get("train_done"):
        return "done"
    if not remote.get("deps_ready", True):
        return "provision_vm"
    mmap_ok = remote.get("mmap_complete", True)
    if not mmap_ok or not remote.get("mirror_complete"):
        if remote.get("bootstrap_alive") or remote.get("mirror_alive"):
            return "wait_mirror"
        return "bootstrap_data"
    return "healthy" if (remote.get("train_driver_alive") or remote.get("trainer_proc_alive")) else "start_train"


def build_remote_action_script(
    action: str,
    repo: str,
    data_dir: str,
    runs_dir: str,
    sync_dir: str,
    arm: str,
    steps: int,
    micro_batch: int,
    train_batch: int,
    num_workers: int,
    repo_sha: str,
    dataset_id: str,
    creds_b64: str,
    install_deps: bool = False,
    extra_overrides: tuple[str, ...] = (),
) -> str:
    """Build a self-contained Python script executed on the Colab VM via ``colab exec``."""
    deps = [
        "hydra-core>=1.3", "omegaconf>=2.3", "transformers>=4.57,<5", "safetensors", "polars>=1.0",
        "pyarrow>=19", "pandas<3", "click", "tqdm", "tensorboard", "einops", "huggingface_hub", "packaging",
        "kaggle>=2.2",
    ]
    mirror_ov = f"data.symbol_major_dir={data_dir}/symmajor"
    ov_list = [mirror_ov, "trainer.save_freq=500", "trainer.save_time_interval_sec=1200", "trainer.diag_freq=50",
               *extra_overrides]
    rp_cmd = [
        "python3", "-u", "-m", "tools.remote_pipeline", "--stages", "train",
        "--repo-dir", repo, "--data-dir", data_dir, "--runs-dir", runs_dir, "--sync-dir", sync_dir,
        "--arms", arm, "--steps", str(steps), "--micro-batch", str(micro_batch), "--train-batch", str(train_batch),
    ]
    for o in ov_list:
        rp_cmd += ["--extra-override", o]
    mirror_cmd = [
        "python3", "-u", "-m", "tools.build_symbol_major_mirror",
        "--prefix", f"{data_dir}/mmap-v4/all-ohlcv", "--out-dir", f"{data_dir}/symmajor",
        "--time-chunk", "8192", "--write-symbols", "64",
    ]
    # Alpha158 with 1 worker at nice +15 so it never starves the 2-vCPU training DataLoader
    alpha_cmd = (
        f"nice -n 15 python3 -u -m tools.eval_jepa_probe alpha158 "
        f"--prefix {data_dir}/mmap-v4/all-ohlcv --out {data_dir}/probe/alpha158.npz "
        f"--start 20190101 --end 20260101 --symbol-major-dir {data_dir}/symmajor --num-workers 1"
    )
    uploader_cmd = [
        "python3", "-u", "-m", "tools.kaggle_ckpt_sync", "loop",
        "--sync-dir", sync_dir, "--dataset", dataset_id,
        "--keep", "2", "--interval-sec", "180",
    ]
    data_cmd = [
        "python3", "-u", "-m", "tools.remote_pipeline", "--stages", "data",
        "--repo-dir", repo, "--data-dir", data_dir, "--runs-dir", runs_dir, "--sync-dir", sync_dir,
        "--start", "20150101", "--end", "20251231",
    ]
    bs_py = (
        "import subprocess, os, sys, time\n"
        "repo = " + repr(repo) + "\n"
        "env = dict(os.environ, PYTHONPATH=repo, PYTHONUNBUFFERED='1', HOME='/root', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')\n"
        "def train_running():\n"
        "    out = subprocess.run(['ps', '-eo', 'pid,args'], capture_output=True, text=True).stdout\n"
        "    me = {os.getpid(), os.getppid()}\n"
        "    for l in out.splitlines():\n"
        "        parts = l.strip().split(None, 1)\n"
        "        if len(parts) != 2 or not parts[0].isdigit() or int(parts[0]) in me or 'bash -lc' in l:\n"
        "            continue\n"
        "        if 'panel_jepa_trainer' in l or ('tools.remote_pipeline' in l and '--stages train' in l):\n"
        "            return True\n"
        "    return False\n"
        "if train_running():\n"
        "    print('train already running; bootstrap exiting', flush=True)\n"
        "    sys.exit(0)\n"
        "subprocess.run(" + repr(data_cmd) + ", cwd=repo, env=env, check=True)\n"
        "subprocess.run(" + repr(mirror_cmd) + ", cwd=repo, env=env, check=True)\n"
        "logf = open('/content/train_driver.log', 'w', buffering=1)\n"
        "p = subprocess.Popen(" + repr(rp_cmd) + ", cwd=repo, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "open('/content/train_driver.pid', 'w').write(str(p.pid))\n"
        "print('bootstrap launched train driver', p.pid, flush=True)\n"
    )
    script = f'''
import subprocess, os, sys, time, base64, pathlib, shutil

repo = {repo!r}
env_base = dict(os.environ, PYTHONPATH=repo, PYTHONUNBUFFERED="1", HOME="/root", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
os.makedirs({data_dir!r}, exist_ok=True)
os.makedirs({data_dir!r} + "/probe", exist_ok=True)

def _ps_python_lines():
    raw = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    out = []
    for l in raw.splitlines():
        parts = l.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit() or int(parts[0]) in (os.getpid(), os.getppid()) or "bash -lc" in l:
            continue
        out.append(l)
    return out

if {install_deps!r}:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{deps!r}], check=False, env=env_base)
    if not os.path.exists(repo + "/mc_jepa"):
        subprocess.run(["git", "clone", "-q", "https://github.com/luyanaa/MC-JEPA.git", repo], check=True, env=env_base)
    subprocess.run(["git", "-C", repo, "fetch", "-q", "origin", "main"], check=False, env=env_base)
    subprocess.run(["git", "-C", repo, "checkout", "-q", {repo_sha!r}], check=True, env=env_base)
    kd = pathlib.Path("/root/.kaggle")
    kd.mkdir(parents=True, exist_ok=True)
    kd.joinpath("credentials.json").write_bytes(base64.b64decode({creds_b64!r}))
    os.chmod(kd / "credentials.json", 0o600)
    subprocess.run(["bash", "-lc", "hash -r; which kaggle && kaggle --version"], check=False, env=env_base)
    # restore latest checkpoints from Kaggle dataset into sync_dir (resume_from_checkpoint=auto pulls from there)
    r = subprocess.run(
        [sys.executable, "-u", "-m", "tools.kaggle_ckpt_sync", "restore",
         "--sync-dir", {sync_dir!r}, "--dataset", {dataset_id!r}, "--kaggle-bin", "/usr/local/bin/kaggle"],
        cwd=repo, env=env_base, capture_output=True, text=True, timeout=1800,
    )
    print("RESTORE rc=", r.returncode, r.stdout[-800:], r.stderr[-500:], flush=True)

action = {action!r}
if action == "restart_mirror":
    logf = open({data_dir!r} + "/mirror_resume.log", "a", buffering=1)
    subprocess.Popen({mirror_cmd!r}, cwd=repo, env=env_base, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    print("STARTED mirror resume", flush=True)

if action in ("start_train", "healthy", "bootstrap_data"):
    # ensure uploader loop alive
    ps_lines = _ps_python_lines()
    if not any("kaggle_ckpt_sync" in l and "loop" in l for l in ps_lines):
        ul = open("/content/kaggle_sync.log", "a", buffering=1)
        ucmd = list({uploader_cmd!r}) + ["--kaggle-bin", "/usr/local/bin/kaggle"]
        subprocess.Popen(ucmd, cwd=repo, env=env_base, stdout=ul, stderr=subprocess.STDOUT, start_new_session=True)
        print("STARTED kaggle uploader", flush=True)
    # if legacy mirror wrapper is still running alpha158 on CPU, renice its processes
    subprocess.run(["bash", "-lc", "for p in $(pgrep -f 'tools.eval_jepa_probe alpha158'); do renice -n 15 -p $p >/dev/null 2>&1; done"], env=env_base)

if action == "bootstrap_data":
    ps_lines = _ps_python_lines()
    if not any("mcjepa_bootstrap.py" in l for l in ps_lines):
        with open("/content/mcjepa_bootstrap.py", "w") as f:
            f.write({bs_py!r})
        blog = open({data_dir!r} + "/bootstrap.log", "a", buffering=1)
        bp = subprocess.Popen([sys.executable, "-u", "/content/mcjepa_bootstrap.py"], cwd=repo, env=env_base,
                              stdout=blog, stderr=subprocess.STDOUT, start_new_session=True)
        print("STARTED data bootstrap pid", bp.pid, flush=True)
    else:
        print("data bootstrap already running", flush=True)

if action == "start_train":
    ps_lines = _ps_python_lines()
    already = any("panel_jepa_trainer" in l or ("tools.remote_pipeline" in l and "--stages train" in l) for l in ps_lines)
    if not already:
        logf = open("/content/train_driver.log", "w", buffering=1)
        p = subprocess.Popen({rp_cmd!r}, cwd=repo, env=env_base, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        open("/content/train_driver.pid", "w").write(str(p.pid))
        print("STARTED train driver pid", p.pid, flush=True)
        # also run alpha158 politely in background once mirror exists and not already present/running
        if not os.path.exists({data_dir!r} + "/probe/alpha158.npz"):
            pg = subprocess.run(["pgrep", "-f", "tools.eval_jepa_probe alpha158"], capture_output=True)
            if pg.returncode != 0:
                subprocess.run(["bash", "-lc", {("nohup " + alpha_cmd + " > /content/mcjepa_data/probe/alpha158_sm.log 2>&1 &")!r}], cwd=repo, env=env_base)
                print("STARTED background alpha158 (nice 15, 1 worker)", flush=True)
    else:
        print("train already running; start_train skipped", flush=True)
'''
    return script


def is_local_auth_error(text: str) -> bool:
    """True when failure is local OAuth token refresh / interactive consent prompt, NOT VM death."""
    return any(
        s in text
        for s in (
            "Enter the authorization code",
            "prompt=consent",
            "token_usage=remote",
            "\nAborted.",
            "Failed to refresh token",
        )
    )


class ColabClient:
    def __init__(self, colab_bin: str):
        self.colab_bin = colab_bin

    def exec_script(self, session: str, script: str, timeout: int = 240) -> str:
        fd, path = tempfile.mkstemp(prefix="mcjepa_sup_", suffix=".py")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(script)
            p = subprocess.run(
                [self.colab_bin, "exec", "-s", session, "-f", path, "--timeout", str(timeout)],
                capture_output=True, text=True, timeout=timeout + 60, stdin=subprocess.DEVNULL,
            )
            if p.returncode != 0:
                combined = (p.stderr or "") + "\n" + (p.stdout or "")
                raise RuntimeError(f"colab exec rc={p.returncode}: {combined[-600:]}")
            return p.stdout
        finally:
            Path(path).unlink(missing_ok=True)

    def create_t4(self, session: str) -> None:
        p = subprocess.run(
            [self.colab_bin, "new", "-s", session, "--gpu", "T4"],
            capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL,
        )
        if p.returncode != 0:
            raise RuntimeError(f"colab new failed: {(p.stdout or '')[-400:]} {(p.stderr or '')[-400:]}")

    def stop_session(self, session: str) -> None:
        p = subprocess.run(
            [self.colab_bin, "stop", "-s", session],
            capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
        )
        if p.returncode != 0:
            raise RuntimeError(f"colab stop rc={p.returncode}: {(p.stderr or '')[-300:]} {(p.stdout or '')[-300:]}")


def _load_creds_b64() -> str:
    cf = Path.home() / ".kaggle" / "credentials.json"
    return base64.b64encode(cf.read_bytes()).decode()


@click.group()
def cli() -> None:
    pass


@cli.command("run")
@click.option("--session", default="mcjepa-20k", show_default=True, help="initial Colab session name")
@click.option("--repo-sha", required=True, help="pinned GitHub commit SHA to checkout on (re)provisioned VMs")
@click.option("--steps", default=20000, type=int, show_default=True)
@click.option("--arm", default="mc-jepa", show_default=True)
@click.option("--micro-batch", default=16, type=int, show_default=True)
@click.option("--train-batch", default=128, type=int, show_default=True)
@click.option("--num-workers", default=2, type=int, show_default=True)
@click.option("--dataset", default="mcjepa-20k-checkpoints", show_default=True)
@click.option("--username", default="robinlu2001", show_default=True)
@click.option("--repo", default="/content/repo", show_default=True)
@click.option("--data-dir", default="/content/mcjepa_data", show_default=True)
@click.option("--runs-dir", default="/content/mcjepa_runs", show_default=True)
@click.option("--sync-dir", default="/content/mcjepa_sync", show_default=True)
@click.option("--state-file", default="/tmp/mcjepa_supervisor_state.json", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--poll-sec", default=120, type=int, show_default=True)
@click.option("--max-exec-failures", default=15, type=int, show_default=True)
@click.option("--max-hours", default=72, type=float, show_default=True)
@click.option("--colab-bin", default=None)
def run_cmd(
    session, repo_sha, steps, arm, micro_batch, train_batch, num_workers, dataset, username, repo, data_dir, runs_dir,
    sync_dir, state_file, poll_sec, max_exec_failures, max_hours, colab_bin,
) -> None:
    cb = ColabClient(colab_bin or os.environ.get("COLAB_BIN") or shutil.which("colab") or str(Path.home() / ".local/bin/colab"))
    dataset_id = dataset if "/" in dataset else f"{username}/{dataset}"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state = {"session": session, "roll": 0, "exec_failures": 0}
    if state_file.exists():
        try:
            state.update(json.loads(state_file.read_text()))
        except Exception:
            pass

    def save_state():
        state_file.write_text(json.dumps(state, indent=2))

    # Background heartbeat so long blocking operations (create_t4 retries, pip+restore on a new VM)
    # do not make state_file mtime look stale to external watchdogs.
    import threading
    hb_stop = threading.Event()

    def _heartbeat_loop():
        while not hb_stop.wait(30):
            try:
                save_state()
            except Exception:
                pass

    threading.Thread(target=_heartbeat_loop, daemon=True).start()

    t_start = time.time()
    status_script = remote_status_script(repo, data_dir, runs_dir, sync_dir, arm, steps, dataset_id)

    while time.time() - t_start < max_hours * 3600:
        cur = state["session"]
        remote = None
        out_txt = ""
        try:
            out_txt = cb.exec_script(cur, status_script, timeout=180)
            line = next((l for l in out_txt.splitlines() if l.startswith("REMOTE_JSON ")), None)
            if line is not None:
                remote = json.loads(line[len("REMOTE_JSON "):])
                state["exec_failures"] = 0
        except Exception as e:
            err_s = str(e)
            print(f"[sup] poll failed for {cur}: {err_s}", flush=True)
            if is_local_auth_error(err_s):
                # Local OAuth refresh failure / stale proxy env in supervisor process must NEVER trigger VM rotation.
                # Also skip action dispatch so a previously accumulated exec_failures cannot fire rotate_session.
                state["exec_failures"] = 0
                save_state()
                print(f"[sup] local OAuth/auth failure (not a VM fault); keeping {cur} and retrying in {poll_sec}s", flush=True)
                time.sleep(min(poll_sec, 60))
                continue
        if remote is None:
            state["exec_failures"] = int(state.get("exec_failures", 0)) + 1
        save_state()
        action = decide_action(remote, state["exec_failures"], max_exec_failures)
        print(f"[sup] session={cur} action={action} remote={json.dumps(remote) if remote else None}", flush=True)

        if action == "done":
            print("[sup] TRAINING REACHED TARGET STEPS. Exiting supervisor (VM left running for probes; stop via colab stop if desired).", flush=True)
            return
        try:
            if action in ("restart_mirror", "start_train", "healthy", "bootstrap_data", "provision_vm"):
                # healthy: only ensure uploader/renice periodically (cheap script without action side effects)
                is_prov = action == "provision_vm"
                effective = "bootstrap_data" if action in ("restart_mirror", "provision_vm") else action
                scr = build_remote_action_script(
                    effective, repo, data_dir, runs_dir, sync_dir, arm, steps, micro_batch, train_batch,
                    num_workers, repo_sha, dataset_id, _load_creds_b64(), install_deps=is_prov,
                )
                out = cb.exec_script(cur, scr, timeout=2400 if is_prov else 300)
                for l in out.splitlines():
                    if "STARTED" in l or "RESTORE" in l or "already" in l:
                        print("[sup/remote]", l, flush=True)
            elif action == "rotate_session":
                # Final guard against killing a healthy VM because of local proxy/network flaps:
                # verify once more right before stopping; if it answers, keep it and keep building/training.
                try:
                    ping_out = cb.exec_script(cur, "print('PING_OK')", timeout=45)
                    if "PING_OK" in ping_out:
                        print(f"[sup] rotation aborted: {cur} responded to pre-rotation ping; keeping VM", flush=True)
                        state["exec_failures"] = 0
                        save_state()
                        time.sleep(poll_sec)
                        continue
                except Exception as pe:
                    print(f"[sup] pre-rotation ping also failed ({str(pe)[:120]}); proceeding to rotate", flush=True)
                state["roll"] += 1
                new_name = f"{session.rsplit('-r', 1)[0]}-r{state['roll']}" if state["roll"] > 0 else session
                if new_name == cur:
                    new_name = f"{new_name}-r{int(time.time()) % 100000}"
                print(f"[sup] rotating from {cur} to new T4 session {new_name}; stopping old session first...", flush=True)
                try:
                    cb.stop_session(cur)
                except Exception as se:
                    # Never create a replacement VM if we could not stop the old one (split-brain / double billing).
                    print(f"[sup] stop old session {cur} FAILED ({str(se)[:200]}); aborting rotation and keeping {cur}", flush=True)
                    state["session"] = cur
                    state["exec_failures"] = 0
                    save_state()
                    time.sleep(poll_sec)
                    continue
                created = False
                for attempt in range(12):
                    try:
                        cb.create_t4(new_name)
                        created = True
                        break
                    except Exception as e:
                        print(f"[sup] create_t4 attempt {attempt+1} failed: {e}; retry in 180s", flush=True)
                        time.sleep(180)
                if not created:
                    state["exec_failures"] = 0  # re-poll old VM before trying again
                    save_state()
                    time.sleep(poll_sec)
                    continue
                # Commit new session immediately so a transient failure during provisioning re-polls THIS VM
                # (self-healed via provision_vm action) instead of abandoning it and allocating another T4.
                state["session"] = new_name
                state["exec_failures"] = 0
                save_state()
                # Fresh VM has empty /content: restore ckpts from Kaggle then bootstrap data -> mirror -> train.
                scr = build_remote_action_script(
                    "bootstrap_data", repo, data_dir, runs_dir, sync_dir, arm, steps, micro_batch, train_batch,
                    num_workers, repo_sha, dataset_id, _load_creds_b64(), install_deps=True,
                )
                out = cb.exec_script(new_name, scr, timeout=2400)
                print("[sup] new VM provision output tail:\n", out[-1500:], flush=True)
                state["session"] = new_name
                state["exec_failures"] = 0
                save_state()
        except Exception as e:
            print(f"[sup] action {action} error on {cur}: {e}", flush=True)
        time.sleep(poll_sec)


if __name__ == "__main__":
    cli()
