"""Offline unit tests for tools/kaggle_ckpt_sync.py (mocked Kaggle CLI, no network)."""
from __future__ import annotations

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
                (d / "config.json").write_text('{"s": %d}' % step)
            (sync / "mc-jepa" / "global_step_400").mkdir(parents=True)
            (sync / "mc-jepa" / "global_step_400" / "model.safetensors").write_bytes(b"partial")

            ckpts = ks.find_complete_checkpoints(sync, keep=2)
            self.assertEqual([(a, s) for a, s, _ in ckpts], [("mc-jepa", 200), ("mc-jepa", 300)])

            staging = root / "staging"
            names = ks.stage_selected(ckpts, staging, keep=2, dataset_slug="mcjepa-test")
            self.assertEqual(names, ["mc-jepa_global_step_200__trainer_state.pt", "mc-jepa_global_step_300__trainer_state.pt"])
            self.assertTrue((staging / "mc-jepa_global_step_300__model.safetensors").exists())
            self.assertFalse((staging / "dataset-metadata.json").exists())

            bad_dir = root / "bad_dl"
            bad_dir.mkdir()
            (bad_dir / "mc-jepa_global_step_999__model.safetensors").write_bytes(b"only-weights")
            out_bad = ks.extract_checkpoint_files_from_download(bad_dir, root / "bad_sync")
            self.assertEqual(out_bad, [])
            self.assertFalse((root / "bad_sync").exists())

            remote = {"exists": False}
            calls = []

            def fake_run(args, kb):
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
                        for f in staging.glob("*__*"):
                            zf.write(f, f.name)
                        zf.writestr("latest_state.json", "{}")
                    return subprocess.CompletedProcess(args, 0, "", "")
                raise AssertionError(args)

            with mock.patch.object(ks, "_find_kaggle", return_value="/fake/kaggle"), mock.patch.object(
                ks, "_run_kaggle", side_effect=fake_run
            ):
                opts = ["--sync-dir", str(sync), "--dataset", "robinlu2001/mcjepa-test", "--staging-dir", str(staging)]
                r1 = CliRunner().invoke(ks.once_cmd, opts)
                self.assertEqual(r1.exit_code, 0, r1.output)
                r2 = CliRunner().invoke(ks.once_cmd, opts)
                self.assertEqual(r2.exit_code, 0, r2.output)
                self.assertEqual(calls, ["files", "create", "files", "version"])

                d4 = sync / "mc-jepa" / "global_step_400"
                (d4 / "model.safetensors").write_bytes(b"weights-400")
                (d4 / "trainer_state.pt").write_bytes(b"optim-400")
                (d4 / "config.json").write_text('{"s": 400}')
                r3 = CliRunner().invoke(ks.once_cmd, opts)
                self.assertEqual(r3.exit_code, 0, r3.output)
                self.assertFalse((staging / "mc-jepa_global_step_200__model.safetensors").exists())
                self.assertTrue((staging / "mc-jepa_global_step_300__model.safetensors").exists())
                self.assertTrue((staging / "mc-jepa_global_step_400__model.safetensors").exists())

                dest_sync = root / "restored_sync"
                r4 = CliRunner().invoke(
                    ks.restore_cmd, ["--sync-dir", str(dest_sync), "--dataset", "robinlu2001/mcjepa-test"]
                )
                self.assertEqual(r4.exit_code, 0, r4.output)
                self.assertEqual(
                    (dest_sync / "mc-jepa" / "global_step_400" / "model.safetensors").read_bytes(), b"weights-400"
                )
                self.assertEqual(
                    (dest_sync / "mc-jepa" / "global_step_300" / "trainer_state.pt").read_bytes(), b"optim-300"
                )
                self.assertEqual(
                    (dest_sync / "mc-jepa" / "global_step_400" / "config.json").read_text(), '{"s": 400}'
                )


if __name__ == "__main__":
    unittest.main()
