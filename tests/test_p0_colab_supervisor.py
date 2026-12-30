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
            cs.decide_action({"train_done": False, "mirror_complete": False, "mirror_alive": True}, 0),
            "wait_mirror",
        )
        self.assertEqual(
            cs.decide_action({"train_done": False, "mirror_complete": False, "mirror_alive": False}, 0),
            "restart_mirror",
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
        for action in ("restart_mirror", "start_train", "healthy"):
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
            st = cs.remote_status_script(
                "/content/repo", "/content/mcjepa_data", "/content/mcjepa_runs", "/content/mcjepa_sync",
                "mc-jepa", 20000, "robinlu2001/mcjepa-20k-checkpoints",
            )
            compile(st, "remote_status.py", "exec")
            self.assertIn("REMOTE_JSON", st)


if __name__ == "__main__":
    unittest.main()
