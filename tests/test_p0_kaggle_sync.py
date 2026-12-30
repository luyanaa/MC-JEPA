"""Offline unit tests for tools/kaggle_ckpt_sync.py (mocked Kaggle CLI, no network)."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from click.testing import CliRunner

from tools import kaggle_ckpt_sync as ks


class TestKaggleCkptSync(unittest.TestCase):
    def test_stage_prune_upload_and_restore_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sync = root / "sync"
            for step in (100, 200, 300):
                d = sync / "mc-jepa" / f"global_step_{step}"
                d.mkdir(parents=True)
                (d / "model.safetensors").write_bytes(f"weights-{step}".encode())
                (d / "trainer_state.pt").write_bytes(f"optim-{step}".encode())
            # step 400 is incomplete (no trainer_state.pt) and must never be staged
            (sync / "mc-jepa" / "global_step_400").mkdir(parents=True)
            (sync / "mc-jepa" / "global_step_400" / "model.safetensors").write_bytes(b"partial")

            ckpts = ks.find_complete_checkpoints(sync, keep=2)
            self.assertEqual([(a, s) for a, s, _ in ckpts], [("mc-jepa", 200), ("mc-jepa", 300)])

            staging = root / "staging"
            names = ks.stage_selected(ckpts, staging, keep=2, dataset_slug="mcjepa-20k-checkpoints")
            self.assertEqual(names, ["mc-jepa_global_step_200.tar.gz", "mc-jepa_global_step_300.tar.gz"])
            self.assertTrue((staging / "latest_state.json").exists())

            # simulate kaggle CLI remote state
            remote = {"exists": False}

            def fake_run(args, kb):
                if args[0] == "datasets" and args[1] == "files":
                    return subprocess.CompletedProcess(args, 0 if remote["exists"] else 1, "", "")
                if args[1] == "create":
                    remote["exists"] = True
                    return subprocess.CompletedProcess(args, 0, "created", "")
                if args[1] == "version":
                    return subprocess.CompletedProcess(args, 0, "versioned", "")
                if args[1] == "download":
                    p_idx = args.index("-p") + 1
                    out_dir = Path(args[p_idx])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(out_dir / "dl.zip", "w") as zf:
                        for arc in staging.glob("*.tar.gz"):
                            zf.write(arc, arc.name)
                    return subprocess.CompletedProcess(args, 0, "downloaded", "")
                raise AssertionError(f"unexpected args {args}")

        # Full mocked run in fresh temp dir
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sync = root / "sync"
            for step in (200, 300):
                d = sync / "mc-jepa" / f"global_step_{step}"
                d.mkdir(parents=True)
                (d / "model.safetensors").write_bytes(f"weights-{step}".encode())
                (d / "trainer_state.pt").write_bytes(f"optim-{step}".encode())
            staging = root / "staging"
            remote = {"exists": False}
            calls = []

            def fake_run2(args, kb):
                calls.append(args[1])
                if args[1] == "files":
                    return subprocess.CompletedProcess(args, 0 if remote["exists"] else 1, "", "")
                if args[1] == "create":
                    remote["exists"] = True
                    return subprocess.CompletedProcess(args, 0, "", "")
                if args[1] == "version":
                    return subprocess.CompletedProcess(args, 0, "", "")
                if args[1] == "download":
                    p_idx = args.index("-p") + 1
                    out_dir = Path(args[p_idx])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(out_dir / "dl.zip", "w") as zf:
                        for arc in staging.glob("*.tar.gz"):
                            zf.write(arc, arc.name)
                    return subprocess.CompletedProcess(args, 0, "", "")
                raise AssertionError(args)

            with mock.patch.object(ks, "_find_kaggle", return_value="/fake/kaggle"), mock.patch.object(
                ks, "_run_kaggle", side_effect=fake_run2
            ):
                r1 = CliRunner().invoke(ks.once_cmd, ["--sync-dir", str(sync), "--dataset", "robinlu2001/mcjepa-test", "--staging-dir", str(staging)])
                self.assertEqual(r1.exit_code, 0, r1.output)
                r2 = CliRunner().invoke(ks.once_cmd, ["--sync-dir", str(sync), "--dataset", "robinlu2001/mcjepa-test", "--staging-dir", str(staging)])
                self.assertEqual(r2.exit_code, 0, r2.output)
                self.assertEqual(calls, ["files", "create", "files", "version"])

                # add step 400 complete -> keep=2 drops step 200
                d4 = sync / "mc-jepa" / "global_step_400"
                d4.mkdir()
                (d4 / "model.safetensors").write_bytes(b"weights-400")
                (d4 / "trainer_state.pt").write_bytes(b"optim-400")
                r3 = CliRunner().invoke(ks.once_cmd, ["--sync-dir", str(sync), "--dataset", "robinlu2001/mcjepa-test", "--staging-dir", str(staging)])
                self.assertEqual(r3.exit_code, 0, r3.output)
                self.assertFalse((staging / "mc-jepa_global_step_200.tar.gz").exists())
                self.assertTrue((staging / "mc-jepa_global_step_300.tar.gz").exists())
                self.assertTrue((staging / "mc-jepa_global_step_400.tar.gz").exists())

                # restore into a brand new sync root
                dest_sync = root / "restored_sync"
                r4 = CliRunner().invoke(
                    ks.restore_cmd,
                    ["--sync-dir", str(dest_sync), "--dataset", "robinlu2001/mcjepa-test"],
                )
                self.assertEqual(r4.exit_code, 0, r4.output)
                self.assertEqual(
                    (dest_sync / "mc-jepa" / "global_step_400" / "model.safetensors").read_bytes(), b"weights-400"
                )
                self.assertEqual(
                    (dest_sync / "mc-jepa" / "global_step_300" / "trainer_state.pt").read_bytes(), b"optim-300"
                )
                meta = json.loads((staging / "dataset-metadata.json").read_text())
                self.assertEqual(meta["id"], "robinlu2001/mcjepa-test")


if __name__ == "__main__":
    unittest.main()
