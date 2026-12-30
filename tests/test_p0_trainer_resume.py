"""P0 trainer tests on CPU gloo: full checkpoint resume (weights, optimizer, cursor, scheduler), sync_dir pull, pruning,
placebo micro-batch guard, fund_path guard."""
from __future__ import annotations

import json
import os
import random
import socket
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from mc_jepa.trainer.panel_jepa_trainer import PanelJepaTrainer, find_checkpoints
from tests.p0_test_utils import make_synthetic_bars, write_v4_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CFG = REPO_ROOT / "mc_jepa" / "configs" / "panel" / "mc-jepa-panel-10m.yaml"


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class TestTrainerResumeCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(_free_port()))
        os.environ["MASTER_PORT"] = str(_free_port())
        dist.init_process_group("gloo", rank=0, world_size=1)
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        symbols, dates, tods, per_symbol, full_ts = make_synthetic_bars(n_days=40, n_symbols=24, start_date="2020-01-02", seed=21, with_halts=False, with_corp_action=False)
        cls.prefix = str(root / "v4tiny")
        write_v4_dataset(cls.prefix, symbols, full_ts, per_symbol, block_size=64, out_of_core=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        if dist.is_initialized():
            dist.destroy_process_group()

    def _make_cfg(self, local_dir: Path, sync_dir: Path | None, total_steps: int, save_freq: int, resume: str | None = "auto"):
        cfg = OmegaConf.load(BASE_CFG)
        cfg.data.train.prefix = self.prefix
        cfg.data.val = None
        cfg.data.lookback = 80
        cfg.data.times_of_day = [100000, 110000, 140000, 150000]  # 4 TODs/day x 40 days = 160 anchors
        cfg.data.min_symbols = 5
        cfg.data.num_workers = 0
        cfg.data.train.max_symbols = 12
        cfg.data.train_batch_size = 8   # decision times per optimizer step
        cfg.data.micro_batch_size_per_gpu = 4  # grad_accum = 2 -> len(dataloader) ~ 40 micro batches -> 20 steps/epoch
        cfg.data.total_training_steps = total_steps

        cfg.model.hidden_size = 32
        cfg.model.num_hidden_layers = 2
        cfg.model.num_attention_heads = 2
        cfg.model.intermediate_size = 64
        cfg.model.predictor_layers = 1
        cfg.model.num_market_tokens = 2
        cfg.model.horizons = [1, 10]
        cfg.model.target_block_len = 10
        cfg.model.max_patches = 8  # lookback 80 / patch 10 = 8 patches
        cfg.model.context_symbols = 4
        cfg.optim.warmup_steps = 1
        cfg.optim.lr = 1e-3

        cfg.trainer.default_local_dir = str(local_dir)
        cfg.trainer.project_name = "unit"
        cfg.trainer.experiment_name = "test"
        cfg.trainer.logger = "console"
        cfg.trainer.save_freq = save_freq
        cfg.trainer.test_freq = 1000
        cfg.trainer.diag_freq = 1000
        cfg.trainer.model_path = None
        cfg.trainer.bf16 = False
        cfg.trainer.allow_cpu = True
        cfg.trainer.seed = 666
        cfg.trainer.sync_dir = None if sync_dir is None else str(sync_dir)
        cfg.trainer.save_total_limit = 3
        cfg.trainer.sync_total_limit = 4
        cfg.trainer.save_time_interval_sec = None
        cfg.trainer.resume_from_checkpoint = resume
        return cfg

    @staticmethod
    def _seed_all(seed: int = 666):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    @staticmethod
    def _params(t: PanelJepaTrainer) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in t.model.state_dict().items()}

    def test_resume_across_epoch_and_sync_pull_and_pruning(self):
        from safetensors.torch import load_file

        from mc_jepa.datasets.v4.indexed_dataset import MMapIndexedDatasetV4
        from mc_jepa.datasets.v4.panel_dataset import CrossSectionPanelDataset

        root = Path(self.tmp.name) / "resume_case"
        root.mkdir(parents=True, exist_ok=True)

        # Choose end_timestamp so 24..27 anchors remain -> 6 micro batches -> 3 optimizer steps/epoch,
        # so resuming from step 5 crosses an epoch boundary before reaching step 7.
        timeline = MMapIndexedDatasetV4(self.prefix).timeline
        tids_tod = np.isin(timeline % 1_000_000, [100000, 110000, 140000, 150000])
        t_sel = timeline[tids_tod]
        end_ts = None
        for k in range(20, 32):
            cand = int(t_sel[k]) + 1
            cfg_tmp = self._make_cfg(root / "tmp_probe", None, total_steps=7, save_freq=5, resume=None)
            cfg_tmp.data.train.end_timestamp = cand
            tr_tmp = PanelJepaTrainer(cfg_tmp, local_rank=0)
            n_micro = len(tr_tmp.train_dataloader)
            if 24 <= len(tr_tmp.train_dataset) <= 27 and n_micro == 6:
                end_ts = cand
                break
            del tr_tmp
        self.assertIsNotNone(end_ts, "could not find a 24-anchor window with 6 micro batches")

        # 1) Uninterrupted reference via real fit(): total 7 steps, saves at step 5 and at last step 7
        ref_dir = root / "ref"
        sync_ref = root / "sync_ref"
        self._seed_all()
        cfg_ref = self._make_cfg(ref_dir, sync_ref, total_steps=7, save_freq=5, resume=None)
        cfg_ref.data.train.end_timestamp = end_ts
        ref_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg_ref, ref_dir / "config.yaml")
        tr_ref = PanelJepaTrainer(cfg_ref, local_rank=0)
        tr_ref.fit()
        ref_w5 = load_file(str(ref_dir / "global_step_5" / "model.safetensors"))
        ref_w7 = load_file(str(ref_dir / "global_step_7" / "model.safetensors"))
        ref_state5 = torch.load(ref_dir / "global_step_5" / "trainer_state.pt", map_location="cpu", weights_only=False)
        cursor_at_5 = (int(ref_state5["epoch"]), int(ref_state5["batches_in_epoch"]))
        self.assertEqual(cursor_at_5, (1, 4))  # 3 steps (6 micro batches) in epoch 0, then 2 steps (4 micro batches) into epoch 1
        ref_lr = tr_ref.lr_scheduler.get_last_lr()[0]

        # 2) Partial run via real fit(): scheduler built for 7 steps, loop stopped at 5 -> saves global_step_5
        partial_dir = root / "partial"
        partial_sync = root / "sync_partial"
        self._seed_all()
        cfg_p = self._make_cfg(partial_dir, partial_sync, total_steps=7, save_freq=5, resume=None)
        cfg_p.data.train.end_timestamp = end_ts
        partial_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg_p, partial_dir / "config.yaml")
        tr_p = PanelJepaTrainer(cfg_p, local_rank=0)

        class SimulatedPreemption(RuntimeError):
            pass

        orig_save = tr_p.save_checkpoint

        def save_then_preempt(step, epoch=0, batches_in_epoch=0):
            orig_save(step, epoch, batches_in_epoch)
            if step == 5:
                raise SimulatedPreemption("simulated VM preemption right after checkpoint at step 5")

        tr_p.save_checkpoint = save_then_preempt
        with self.assertRaises(SimulatedPreemption):
            tr_p.fit()
        self.assertTrue((partial_dir / "global_step_5" / "trainer_state.pt").exists())
        self.assertTrue((partial_sync / "global_step_5" / "trainer_state.pt").exists(), "sync_dir mirror missing")
        self.assertTrue((partial_dir / "global_step_5" / "config.yaml").exists())
        p_w5 = load_file(str(partial_dir / "global_step_5" / "model.safetensors"))
        for k in ref_w5:
            torch.testing.assert_close(p_w5[k], ref_w5[k], rtol=1e-5, atol=1e-6)

        # 3) Resume from sync_dir into a brand-new empty local run dir (simulates VM loss + restore from mirror)
        resumed_dir = root / "resumed_fresh_local"
        self._seed_all(12345)
        cfg_r = self._make_cfg(resumed_dir, partial_sync, total_steps=7, save_freq=7, resume="auto")
        cfg_r.data.train.end_timestamp = end_ts
        tr_r = PanelJepaTrainer(cfg_r, local_rank=0)
        self.assertIsNotNone(tr_r.resume_dir)
        self.assertEqual(tr_r.start_step, 5)
        self.assertEqual((tr_r.start_epoch, tr_r.start_batches_in_epoch), cursor_at_5)
        self.assertTrue((resumed_dir / "global_step_5").is_dir(), "checkpoint was not pulled from sync_dir to local dir")
        tr_r.fit()

        r_w7 = load_file(str(resumed_dir / "global_step_7" / "model.safetensors"))
        for k in ref_w7:
            if not ref_w7[k].is_floating_point():
                self.assertTrue(torch.equal(ref_w7[k], r_w7[k]), f"non-float tensor {k} differs after resume")
        max_diff = max((ref_w7[k] - r_w7[k]).abs().max().item() for k in ref_w7 if ref_w7[k].is_floating_point())
        self.assertLess(max_diff, 1e-5, f"resumed run diverged from uninterrupted run (max weight diff {max_diff})")
        self.assertAlmostEqual(tr_r.lr_scheduler.get_last_lr()[0], ref_lr, places=12)

        # 4) Pruning: save_total_limit=2 keeps only newest 2 checkpoints locally
        for step in (11, 12):
            tr_r.save_checkpoint(step, epoch=2, batches_in_epoch=4)
        cfg_r.trainer.save_total_limit = 2
        tr_r._prune_and_sync(str(resumed_dir / "global_step_12"))
        local_ckpts = find_checkpoints(str(resumed_dir), require_state=True)
        self.assertEqual(len(local_ckpts), 2)
        self.assertEqual(local_ckpts[-1][0], 12)
        synced_ckpts = find_checkpoints(str(partial_sync), require_state=True)
        self.assertLessEqual(len(synced_ckpts), 4)

    def test_placebo_micro1_and_fund_without_path_rejected(self):
        root = Path(self.tmp.name) / "guard_case"
        # placebo with micro=1 must raise ValueError
        self._seed_all()
        cfg = self._make_cfg(root / "p1", None, total_steps=4, save_freq=2, resume=None)
        cfg.model.condition_placebo = True
        cfg.data.micro_batch_size_per_gpu = 1
        with self.assertRaises(ValueError):
            PanelJepaTrainer(cfg, local_rank=0)

        # fund_features > 0 without fund_path must raise ValueError
        cfg2 = self._make_cfg(root / "f1", None, total_steps=4, save_freq=2, resume=None)
        cfg2.model.fund_features = 4
        cfg2.data.fund_path = None
        with self.assertRaises(ValueError):
            PanelJepaTrainer(cfg2, local_rank=0)


if __name__ == "__main__":
    unittest.main()
