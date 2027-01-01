"""Offline unit tests for tools/colab_supervisor.py decision logic and generated scripts."""
from __future__ import annotations

import unittest

from tools import colab_supervisor as cs


class TestColabSupervisor(unittest.TestCase):
    def test_decide_action_transitions(self):
        self.assertEqual(cs.decide_action(None, 1, 3), "retry_poll")
        self.assertEqual(cs.decide_action(None, 3, 3), "rotate_session")
        self.assertEqual(cs.decide_action({"train_done": True}, 0), "done")
        self.assertEqual(
            cs.decide_action({"train_done": False, "deps_ready": False, "mirror_complete": False}, 0),
            "provision_vm",
        )
        self.assertEqual(
            cs.decide_action({"train_done": False, "mirror_complete": False, "mirror_alive": True}, 0),
            "wait_mirror",
        )
        self.assertEqual(
            cs.decide_action({"train_done": False, "mirror_complete": False, "mirror_alive": False}, 0),
            "bootstrap_data",
        )
        self.assertEqual(
            cs.decide_action(
                {"train_done": False, "mmap_complete": False, "mirror_complete": False, "bootstrap_alive": True}, 0
            ),
            "wait_mirror",
        )
        self.assertEqual(
            cs.decide_action(
                {"train_done": False, "mmap_complete": False, "mirror_complete": False, "bootstrap_alive": False}, 0
            ),
            "bootstrap_data",
        )
        self.assertEqual(
            cs.decide_action({"train_done": False, "mirror_complete": True, "train_driver_alive": True}, 0),
            "healthy",
        )
        self.assertEqual(
            cs.decide_action(
                {"train_done": False, "mirror_complete": True, "train_driver_alive": False, "trainer_proc_alive": True}, 0
            ),
            "healthy",
        )
        self.assertEqual(
            cs.decide_action({"train_done": False, "mirror_complete": True, "train_driver_alive": False, "trainer_proc_alive": False}, 0),
            "start_train",
        )

    def test_generated_scripts_compile_and_include_key_steps(self):
        for action in ("restart_mirror", "start_train", "healthy", "bootstrap_data"):
            scr = cs.build_remote_action_script(
                action, "/content/repo", "/content/mcjepa_data", "/content/mcjepa_runs",
                "/content/mcjepa_sync", "mc-jepa", 20000, 16, 128, 2,
                "98ca35bfea161697571ccd837478e283ad82c971", "robinlu2001/mcjepa-20k-checkpoints", "e30=",
                install_deps=True,
            )
            compile(scr, "remote_action.py", "exec")
            if action == "start_train":
                self.assertIn("tools.remote_pipeline", scr)
                self.assertIn("data.symbol_major_dir=", scr)
                self.assertIn("tools.kaggle_ckpt_sync", scr)
            if action == "bootstrap_data":
                self.assertIn("mcjepa_bootstrap.py", scr)
                self.assertIn("mcjepa_bootstrap.py", scr)
                # Extract embedded bootstrap source literal and compile it too
                ns = {}
                import ast
                tree = ast.parse(scr)
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "write"
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                        and node.args[0].value.startswith("import subprocess")
                    ):
                        bs_src = ast.literal_eval(node.args[0])
                        compile(bs_src, "mcjepa_bootstrap.py", "exec")
                        self.assertIn("tools.remote_pipeline", bs_src)
                        self.assertIn("isdigit()", bs_src)
            self.assertIn('parts[0].isdigit()', scr)
            st = cs.remote_status_script(
                "/content/repo", "/content/mcjepa_data", "/content/mcjepa_runs", "/content/mcjepa_sync",
                "mc-jepa", 20000, "robinlu2001/mcjepa-20k-checkpoints",
            )
            compile(st, "remote_status.py", "exec")
            self.assertIn("REMOTE_JSON", st)


if __name__ == "__main__":
    unittest.main()


class TestAuthSafety(unittest.TestCase):
    def test_is_local_auth_error_detection(self):
        self.assertTrue(cs.is_local_auth_error("Enter the authorization code: https://accounts.google.com...prompt=consent\nAborted."))
        self.assertTrue(cs.is_local_auth_error("Failed to refresh token: SSLEOFError"))
        self.assertFalse(cs.is_local_auth_error("SSLEOFError during HTTPS request"))
        self.assertFalse(cs.is_local_auth_error("[colab] Session 'mcjepa-20k-r3' not found."))

    def test_stop_session_uses_devnull_and_raises_on_rc(self):
        from unittest import mock
        cb = cs.ColabClient("/fake/colab")
        with mock.patch("subprocess.run") as mrun:
            mrun.return_value = mock.Mock(returncode=1, stdout="Aborted.", stderr="")
            with self.assertRaises(RuntimeError):
                cb.stop_session("mcjepa-20k-r3")
            kwargs = mrun.call_args.kwargs
            import subprocess
            self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
