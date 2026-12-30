"""P0 tests: placebo never-self + same-TOD preference + B>=2 guard, model forward metrics, purged probe splits."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from mc_jepa.models.qtsmfjepa.modeling_qtsmfjepa import QTSMFJepaModel
from tools import eval_jepa_probe as ejp


class TestPlacebo(unittest.TestCase):
    def test_b1_raises_value_error(self):
        with self.assertRaises(ValueError):
            QTSMFJepaModel._placebo_source(torch.tensor([20240102100000]), 1, torch.device("cpu"))

    def test_derangement_across_dates_and_tods(self):
        B = 16
        # 4 different dates, 4 decision times each -> perfect cross-date same-TOD pairing exists
        dates = [20240102, 20240103, 20240104, 20240105]
        tods = [100000, 110000, 140000, 150000]
        ts = torch.tensor([dates[i // 4] * 1_000_000 + tods[i % 4] for i in range(B)], dtype=torch.long)
        torch.manual_seed(0)
        for _ in range(20):
            source, sd, dt = QTSMFJepaModel._placebo_source(ts, B, torch.device("cpu"))
            self.assertEqual(source.shape, (B,))
            for b in range(B):
                self.assertNotEqual(int(source[b]), b, "placebo mapped a panel to itself")
            # every panel must get a different date; TOD matching is optimized via pair swaps (small residual ok)
            for b in range(B):
                self.assertNotEqual(ts[b].item() // 1_000_000, ts[source[b]].item() // 1_000_000)
            self.assertEqual(sd, 0.0)
            self.assertLessEqual(dt, 0.25)

    def test_single_date_falls_back_without_self_leakage(self):
        # all panels on the same date: must still never pick itself
        ts = torch.tensor([20240102 * 1_000_000 + t for t in (100000, 100000, 110000, 110000, 140000, 140000)])
        for _ in range(10):
            source, sd, _ = QTSMFJepaModel._placebo_source(ts, len(ts), torch.device("cpu"))
            for b in range(len(ts)):
                self.assertNotEqual(int(source[b]), b)
            self.assertEqual(sd, 1.0)  # unavoidable same-date share reported honestly

    def test_model_forward_placebo_metrics(self):
        from transformers import AutoConfig

        cfg = AutoConfig.for_model(
            "qtsmfjepa",
            in_features=5, patch_len=10, max_patches=16, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=2, intermediate_size=64, predictor_layers=1, num_market_tokens=2,
            horizons=[1, 20], target_block_len=10, target_mode="single", use_peer_context=False,
            market_condition="loo_mean", condition_predictor="factor", condition_dim=1,
            condition_placebo=True, context_symbols=4,
        )
        model = QTSMFJepaModel(cfg).eval()
        B, S, L = 4, 12, 40
        ctx = torch.randn(B, S, L, 5)
        fut = torch.randn(B, S, 29, 5)
        mask = torch.ones(B, S, dtype=torch.bool)
        timestamp = torch.tensor([20240102 * 1_000_000 + 100000, 20240103 * 1_000_000 + 100000,
                                  20240104 * 1_000_000 + 100000, 20240105 * 1_000_000 + 100000])
        with torch.no_grad():
            out = model(context=ctx, future=fut, symbol_mask=mask, timestamp=timestamp, return_diagnostics=True)
        self.assertTrue(torch.isfinite(out.loss))
        self.assertIn("cond/placebo_same_date", out.metrics)
        self.assertIn("cond/placebo_diff_tod", out.metrics)


class TestPurgedSplits(unittest.TestCase):
    def test_purge_excludes_cross_boundary_labels(self):
        cal = pd_bdays("20220401", "20230310")
        # decision dates densely sampled around EVAL_START (20220701) and TEST_START (20230101)
        dates = cal[(cal >= 20220415) & (cal < 20230201)]
        rng = np.random.default_rng(0)
        n = len(dates)
        emb = {"date": dates, "online": rng.normal(size=(n, 4)).astype(np.float32)}
        label = rng.normal(size=n).astype(np.float32)

        res_p = ejp.probe_splits(emb, label, "return_20d", "online", 20220415, torch.device("cpu"), purge=True, calendar=cal)
        res_np = ejp.probe_splits(emb, label, "return_20d", "online", 20220415, torch.device("cpu"), purge=False, calendar=cal)

        ends_p = ejp.label_end_dates(dates[res_p["train"]["rows"]], "return_20d", cal)
        self.assertTrue(np.all(ends_p < ejp.EVAL_START), "train set leaked label windows into eval")
        ends_eval = ejp.label_end_dates(dates[res_p["eval"]["rows"]], "return_20d", cal)
        self.assertTrue(np.all(ends_eval < ejp.TEST_START), "eval set leaked label windows into test")
        # legacy non-purged train includes dates in the last 21 trading days before EVAL_START
        ends_np = ejp.label_end_dates(dates[res_np["train"]["rows"]], "return_20d", cal)
        self.assertTrue(np.any(ends_np >= ejp.EVAL_START))
        self.assertLess(len(res_p["train"]["rows"]), len(res_np["train"]["rows"]))

        # embargo_days=5 pushes the cutoff earlier by 5 trading days
        res_emb = ejp.probe_splits(emb, label, "return_20d", "online", 20220415, torch.device("cpu"),
                                   purge=True, embargo_days=5, calendar=cal)
        ends_emb = ejp.label_end_dates(dates[res_emb["train"]["rows"]], "return_20d", cal, embargo_days=5)
        self.assertTrue(np.all(ends_emb < ejp.EVAL_START))
        self.assertLess(len(res_emb["train"]["rows"]), len(res_p["train"]["rows"]))

        # daily return (2 trading-day label window) purges 2 trading days
        res_1d = ejp.probe_splits(emb, label, "return", "online", 20220415, torch.device("cpu"), purge=True, calendar=cal)
        ends_1d = ejp.label_end_dates(dates[res_1d["train"]["rows"]], "return", cal)
        self.assertTrue(np.all(ends_1d < ejp.EVAL_START))
        self.assertGreater(len(res_1d["train"]["rows"]), len(res_p["train"]["rows"]))


def pd_bdays(start: str, end: str) -> np.ndarray:
    import pandas as pd

    return pd.bdate_range(start, end).strftime("%Y%m%d").astype(np.int64).to_numpy()


if __name__ == "__main__":
    unittest.main()
