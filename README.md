# MC-JEPA

Code for **[Market-Conditioned JEPA: Learning from Unpredictable Market Shocks](https://arxiv.org/abs/2611.13572)**.

Much of the variation in a stock's price comes from market-wide shocks that cannot be predicted from
the stock's own history. MC-JEPA conditions the JEPA predictor on a leave-one-out market condition built
from the other stocks' future target embeddings (training only), combined through factor loadings derived
from the stock's own representation. This makes market exposure necessary for prediction and reduces the
noise in learning the stock-specific component. The predictor also makes an unconditioned prediction from
the context alone, and the two losses are mixed with weight λ.

![MC-JEPA overview](assets/overview.png)

Self-supervised representation learning for stock time series with a factorized panel JEPA
(`mc_jepa/models/qtsmfjepa`), plus series SSL baselines (CPC, MAE, TS2Vec, autoregressive) and
pretrained time-series foundation-model baselines (Chronos-2, Kronos, MOMENT, TimesFM).

## Layout

```
mc_jepa/
  models/        qtsmfjepa (ours), qtsmcpc, qtsmmae, qtsmts2vec, qtsmar
  datasets/      v3 per-stock series and v4 cross-sectional panel mmap datasets
  trainer/       panel_jepa_trainer.py (Hydra entry point for all models above)
  configs/panel/ training configs
tools/
  mmap/          build the v3/v4 mmap datasets from OHLCV bars
  daily_bars.py  daily-bar table for the optional daily context (data.daily_dir)
  eval_jepa_probe.py   embedding extraction and linear probes
  baselines/     feature (alpha158) and foundation-model baselines
external/        vendored upstream code for the foundation-model baselines (see each LICENSE)
```

## Usage

Requires Python >= 3.12. Install a CUDA build of PyTorch for your driver first, then the rest:

```bash
conda create -n mc-jepa python=3.12 -y && conda activate mc-jepa
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### Data

Training reads 1-min OHLCV bars from mmap datasets: v3 (per-stock series) for the `*-series-*` configs and
v4 (cross-sectional panels) for `qtsmfjepa-panel-ohlcv-10m`. Build them from by-symbol parquet chunks
(`chunk_*.parquet` with `stock_symbol`, `date_int`, `time_int`, `open`, `high`, `low`, `close`, `volume`):

```bash
PYTHONPATH=. python tools/mmap/process_mmap_v3_dataset.py \
    --src-dir /path/to/ohlcv-1min-by-symbol --out-prefix /path/to/mmap-v3/1min/train-ohlcv --feature-set ohlcv
PYTHONPATH=. python tools/mmap/process_mmap_v4_dataset.py \
    --src-dir /path/to/ohlcv-1min-by-symbol --out-prefix /path/to/mmap-v4/1min/train-ohlcv --feature-set ohlcv
```

### Data paths

The configs in `mc_jepa/configs/panel/` ship with placeholder data paths
(`data.train.prefix: /path/to/mmap-v3/1min/train-ohlcv`, or `/path/to/mmap-v4/...` for the panel config);
`data.val.prefix` reuses it. Edit the config or override it on the command line.

### Train

```bash
torchrun --nproc_per_node=1 -m mc_jepa.trainer.panel_jepa_trainer --config-name=qtsmfjepa-panel-ohlcv-10m \
    data.train.prefix=/path/to/mmap-v4/1min/train-ohlcv
```

## Consolidated 10M-scale configs & P0 pipeline (2026-12)

Four canonical configs in `mc_jepa/configs/panel/` consolidate the paper baselines, paper MC-JEPA and the local
fundamental-prefix extension. All default to 20,000 steps and full trainer checkpointing:

| Config | Data / target | Key settings | Params |
| --- | --- | --- | --- |
| `jepa-series-10m.yaml` | per-stock series (v3 or v4), no peers | `target_mode=single`, `use_peer_context=false`, `market_condition=none`, batch 1024 (micro 128) | 20.28M |
| `jepa-panel-factorized-10m.yaml` | panel, factorized market+residual | `target_mode=factorized`, `use_peer_context=true`, `market_condition=none`, `max_symbols=128`, `context_symbols=8`, batch 128 (micro 8). Comment in file gives H800 `M=1024, S=0` overrides | 23.05M |
| `mc-jepa-panel-10m.yaml` | **paper MC-JEPA core** (Tables 4/5) | `single`, `loo_mean`, `factor`, `condition_dim=1` (K=1), `condition_weight=0.75` (λ), `max_symbols=32` (M=32), `context_symbols=8` (S=8), horizons `[1,60,240]`, batch 128 (micro 16) | 21.60M |
| `mc-jepa-fund-panel-10m.yaml` | paper core + PIT fundamental tokens | same as `mc-jepa-panel-10m` plus `model.fund_features`, `model.fund_tokens=2`, `data.fund_path` (must be set; trainer raises otherwise) | 21.88M |

The series config runs on a v3 prefix via `StockSeriesDataset` or on a **v4 prefix** via `StockSeriesDatasetV4`
(auto-detected in `data.format: series`; same last-`lookback`-bars + next-`lookahead`-bars window semantics skipping halts).

### P0 code fixes included

- **Full checkpoint save/resume**: `trainer_state.pt` stores optimizer, LR scheduler, `global_step`, `(epoch, batches_in_epoch)`
  and `world_size`, plus per-rank Python/NumPy/Torch(CPU/CUDA) RNG in `rng_state_rank{rank}.pt` and model `model.safetensors`
  (plus `config.yaml` inside each checkpoint dir). Checkpoints are only saved at optimizer-step boundaries
  (`micro_batches` empty), and on resume the RNG snapshot from checkpoint time is restored *after* skipping consumed
  micro-batches so random stock subsampling of the next unconsumed batch matches an uninterrupted run.
  - `trainer.resume_from_checkpoint=auto` (or `true`/`latest`/path) resumes from newest local checkpoint, or pulls a newer
    `global_step_<N>` from `trainer.sync_dir` into `default_local_dir` first. Interrupted runs with `auto` do not change
    `default_local_dir`, so repeated launches find local checkpoints too.
  - Mirroring & limits: every save atomically mirrors into `trainer.sync_dir`; `trainer.save_total_limit` (default 3) and
    `trainer.sync_total_limit` (default 4) prune old checkpoints, and `trainer.save_time_interval_sec` (default 1800) also
    checkpoints on a wall-clock timer. `trainer.allow_cpu: true` enables single-process `gloo` smoke tests on CPU.
- **Placebo self-leakage fix**: `model.condition_placebo=true` now maps every panel to a source via a guaranteed derangement
  (a single random cycle + derangement-preserving swaps), optimized to prefer sources on a **different date with the same
  time of day**, and logs `cond/placebo_same_date` and `cond/placebo_diff_tod`. `B < 2` raises `ValueError` in the model and
  `data.micro_batch_size_per_gpu < 2` is rejected by the trainer (previously micro=1 received the panel's own mean target).
- **v4 dataset & writer fixes**: `CrossSectionSeriesDataset._read_wide` handles empty selections; `process_mmap_v4_dataset.py`
  is now out-of-core (`OutOfCoreV4Writer` maps sparse pre-sized grids on disk, never a 13 GiB RAM grid per feature), defaults
  `--end` to keeping all dates (previously silently `20221231`, dropping 2023–2025 test data), and uses pure-NumPy RLE so it
  works on both Polars 1.x and 2.x.
- **Labels & probes**: `eval_jepa_probe.py labels` streams 2-pass label computation for both v3 and v4 (bounded RAM, atomic
  parquet write, summary table no longer raises `KeyError`), adds `return_60d_delay_1d` (`return_60d` task) and optional
  `beta_20d_idx` via `--index-closes` (CSV/parquet with `date,close`). Probes use **Purged splits by default** (`--purge`,
  `--embargo-days N`): rows are kept in `[lo, hi)` only when the task's label-end trading day (`TASK_LABEL_END_DAYS`) is `< hi`,
  preventing 5d/20d/60d label windows from crossing into eval/test. `--no-purge` restores legacy behavior.
- **Memory-bounded embeddings & Alpha158**: embeddings, hand/stat features and Alpha158 stream to memmap spill files
  (`SpillWorkspace`/`SpillAccumulator`) instead of `np.concatenate` copies; `model.encode` is chunked along panel stocks
  (`encode_chunk=512`) to avoid T4 OOM. Ridge/GBDT probe hyperparameter selection tolerates all-NaN eval metrics (e.g. dates
  with <20 stocks) and missing splits instead of crashing a multi-arm sweep. Probe output dirs from `remote_pipeline` live
  outside `global_step_*` so `save_total_limit` pruning never deletes finished probe results.

## Remote Colab / Kaggle runs (20k steps + full A-share rebuild)

### 1. Rebuild full A-share v4 mmap directly from Hugging Face on Colab

`tools/build_hf_v4_dataset.py` pulls `neigezhu/china-a-share-1min-ohlcv` (Apache-2.0) over HTTP without writing raw parquets
to disk and scatters directly into an `OutOfCoreV4Writer` mmap:

- Default universe is **SH + SZ including delisted stocks** (`--exchanges SH,SZ`, pass `SH,SZ,BJ` to include Beijing; BJ
  excluded by default for its 30% price limit), chosen solely from `instrument_coverage` overlap with `[--start, --end]` —
  no turnover or survivorship filter. Symbols are `<code>.<EXCH>` (Tushare style, e.g. `600000.SH`).
- Timeline is the canonical trading calendar (`market_calendar`: `is_trading_day & has_any_bars`) × 240 end-of-minute bars.
  The upstream files have 241 bars/day (an extra `09:30` bar + `09:31..11:30, 13:01..15:00`); dropping `09:30` gives the exact
  official 240-bar grid.
- Prices are **unadjusted**, matching the official repo convention (corporate-action moves >20.5% are filtered by labels
  and `DailyBars`); no adjustment-factor requests are needed.
- Writes `--daily-dir` (`dates.npy`, `symbols.npy`, `ohlcv.npy` compatible with `DailyBars`) and `universe.csv`, and saves
  `*.build_progress.json` per batch. If a restart finds the progress file but a missing/mismatched `.bin.tmp`, it safely
  restarts from batch 0 instead of skipping empty grids. Default 2015-01-01..2025-12-31 SH+SZ is ~5,415 symbols (2,674
  trading days, 641,760 bars) and ~68 GiB logical `.bin` size (sparse pre-sized file).

```bash
PYTHONPATH=. python -m tools.build_hf_v4_dataset \
    --out-prefix /content/mcjepa_data/mmap-v4/all-ohlcv \
    --daily-dir /content/mcjepa_data/daily_bars \
    --universe-csv /content/mcjepa_data/universe.csv \
    --start 20150101 --end 20251231 --exchanges SH,SZ
```

### 2. End-to-end pipeline, experiment matrix and host-side checkpoint pull

`tools/experiment_matrix.py` materializes commands for arms: `series-jepa`, `panel-factorized`, `mc-jepa`, `mc-jepa-fund`
plus paper ablations `mc-jepa-l0` (λ=0), `mc-jepa-l0.25`, `mc-jepa-l0.5`, `mc-jepa-l1` (λ=1), `mc-jepa-placebo`,
`mc-jepa-k4` (K=4), `mc-jepa-scale-token`, `mc-jepa-scale-aux`, `mc-jepa-daily20`, `panel-factorized-h800`.
`CORE_DEFAULT_ARMS = (series-jepa, panel-factorized, mc-jepa-l0, mc-jepa, mc-jepa-placebo)`.

`tools/remote_pipeline.py` orchestrates `setup,data,labels,alpha158,train,probe,package` with restart loops and
`trainer.resume_from_checkpoint=auto` (skipping arms already at `>= steps`):

```bash
# On a Colab GPU runtime (non-interactive CLI session; Drive mount is only needed if you choose it interactively):
PYTHONPATH=. python -m tools.remote_pipeline \
    --stages data,labels,alpha158 --arms mc-jepa --steps 20000 \
    --data-dir /content/mcjepa_data --runs-dir /content/mcjepa_runs --sync-dir /content/mcjepa_sync

# Then train + probe + package selected arms (resumes automatically on preemption / rerun):
PYTHONPATH=. python -m tools.remote_pipeline \
    --stages train,probe,package --arms mc-jepa,mc-jepa-l0,mc-jepa-placebo --steps 20000 \
    --data-dir /content/mcjepa_data --runs-dir /content/mcjepa_runs --sync-dir /content/mcjepa_sync
```

Because `colab drivemount` is interactive-only, non-interactive Colab CLI runs store checkpoints locally and mirror them to
`/content/mcjepa_sync`. From the **host Mac**, `tools/colab_pull.py` periodically tars and downloads the newest complete
checkpoint and can upload it into a fresh VM's `sync_dir` for seamless resume:

```bash
python tools/colab_pull.py loop --session mcjepa --arm mc-jepa --backup-root ./colab_backups --interval-sec 1800
python tools/colab_pull.py restore --session mcjepa-new --arm mc-jepa --backup-root ./colab_backups \
    --sync-root /content/mcjepa_sync --backup-session mcjepa
# If a sandbox prevents reading ~/.ssh/id_ed25519, generate a temporary key and export COLAB_SSH_KEY=/path/to/key.
# Note: Colab allows only ONE concurrent `colab ssh` session per runtime (HTTP 429 otherwise), so avoid running a
# backup loop simultaneously with a long interactive `ssh` job (or use `colab exec` for quick inspection).
# Also: on standard Colab tiers only T4 may be allocatable (L4/A100 can return HTTP 503). On T4 with 2 vCPUs,
# paper MC-JEPA at batch 128 / micro 16 ran ~4.2 s/step (~23 h for 20k steps; plan multi-session resume via backups).
# Streaming Alpha158 on v4 uses boolean `data.valid()` (never uint8 fancy indexing) and matches v3 row-for-row.
```

Notebooks:
- [`notebooks/colab_mc_jepa_20k.ipynb`](notebooks/colab_mc_jepa_20k.ipynb) — Colab T4/A100: full `neigezhu` → v4 rebuild,
  labels, Alpha158, 20k training, resume, probes and weight-inclusive bundles.
- [`notebooks/kaggle_mc_jepa_20k.ipynb`](notebooks/kaggle_mc_jepa_20k.ipynb) — Kaggle GPU: training/probing from an attached
  or subset mmap (Kaggle `/kaggle/working` disk is smaller, so full 69 GiB builds belong on Colab or external volumes).
- [`tools/kaggle_push_run.py`](tools/kaggle_push_run.py) — host-side helper that packages a small kernel bootstrap pushing
  a Kaggle GPU kernel (`kaggle kernels push`) and pulls outputs/checkpoints back via `kaggle kernels output`.

### Symbol-major mirror & unattended 20k runs (12h Colab T4 rollover)

Full A-share v4 (`[K, S, B]` layout, 5,415 symbols, ~68 GiB) random panels read ~64-byte runs 346 KB apart, touching
~12k pages per item (~530 ms/item on 12 GiB RAM). `tools/build_symbol_major_mirror.py` transposes v4 in ONE sequential
stream into a contiguous `[S, T, F]` `ohlcv.npy` + `valid.npy` mirror (~14 min, resumable by time chunk). With
`data.symbol_major_dir` (auto-set by `tools/remote_pipeline` when `<data_dir>/symmajor` exists), `CrossSectionPanelDataset`
reads each stock window via one contiguous `pread` and uses a chunk-cumsum precomputed eligibility table (identical
windows, normalization, RNG subsampling, and exact resume; unit-tested). Alpha158 accepts `--symbol-major-dir` +
`--num-workers` to read contiguous stock rows in parallel instead of thrashing the v4 grid.

Checkpoints are persisted off-VM to a private Kaggle Dataset via `tools/kaggle_ckpt_sync.py` (`once`/`loop`/`restore`),
and `tools/colab_supervisor.py run` runs on the host (light HTTPS polling) to finish the mirror, start 20k training,
restart crashed jobs, and rotate to a new Colab T4 session after 12h VM reclamation by restoring from Kaggle Dataset.

### 3. Tests

Pure stdlib `unittest` suites in `tests/test_p0_*.py` run offline on CPU:

```bash
PYTHONPATH=. python -m unittest discover -s tests -p "test_p0_*.py" -v
```

They cover out-of-core v4 byte parity, v3/v4 window, label and streaming Alpha158 parity with halts and corporate actions,
mocked HF builds and resume guards, Polars chunk conversion, placebo never-self and micro>=2 guards, purged splits, and
exact cross-epoch trainer resume (`gloo`) including `sync_dir` pull-back and pruning (16 tests total).

### Evaluate

Frozen-encoder ridge probes on (stock, day) windows ending at the 15:00 close, supporting v3 or v4 mmap prefixes
(train/val/test split by date with label-window purging enabled by default; `--no-purge` for legacy splits;
see `tools/eval_jepa_probe.py` for task definitions):

```bash
PREFIX=/path/to/mmap-v4/all-ohlcv
CKPT=experiments/<run>/global_step_20000

# 1. labels (future returns, beta, volatility, volume, ...)
python -m tools.eval_jepa_probe labels --prefix $PREFIX --out var/probe/labels.parquet
# 2. embed with the frozen encoder -> $CKPT/probe/embeddings.npz
python -m tools.eval_jepa_probe embed --checkpoint $CKPT --prefix $PREFIX
# 3. fit probes -> metrics.json, metrics.txt and test predictions next to the embeddings
python -m tools.eval_jepa_probe probe --embeddings $CKPT/probe/embeddings.npz --labels var/probe/labels.parquet
```

Baselines are written as npz on the same rows and probed with `--extra`:

```bash
python -m tools.eval_jepa_probe alpha158 --prefix $PREFIX --out var/probe/alpha158.npz  # also: kronos, timesfm, chronos2, moment
python -m tools.eval_jepa_probe probe --embeddings $CKPT/probe/embeddings.npz --labels var/probe/labels.parquet \
    --extra var/probe/alpha158.npz --features alpha158
```

## Fundamental / valuation / event prefix tokens (`fund_token` extension, local modification)

Adds an optional online-only prefix-token input for point-in-time fundamental, valuation and aggregated event
features, on top of the paper-aligned MC-JEPA objective. With `model.fund_features > 0` (number of features `F_fund`)
and `model.fund_tokens` (`T_f`, default 1), the encoder projects each stock's `F_fund`-d vector through
`fund_embed` (Linear -> GELU -> Linear) into `T_f` prefix tokens inserted after CLS / scale / daily tokens and before
the 96 intraday patches, with no position embeddings (CLS stays at index 0, `readout=cls` unchanged, predictor input
width still `D`).

- **Online encoder only**: like `daily_lookback`, `fund` never enters `target_encoder`, so targets remain pure
  market-behavior embeddings and fundamentals act as conditioning priors rather than target leakage.
- **Where it plugs in**: `mc_jepa/models/qtsmfjepa/{configuration,modeling}_qtsmfjepa.py`,
  `mc_jepa/datasets/fund.py` (in-memory `(symbol, date)` lookup from a parquet table), all three datasets
  (`v3 StockSeriesDataset`, `v4 CrossSectionPanelDataset`, `v4 CrossSectionSeriesDataset`), `PanelJepaTrainer`
  (`data.fund_path`, `data.fund_columns`) and `tools/eval_jepa_probe.py` (`embed` and `compute_embeddings`).

### 1. Build the PIT feature table

```bash
python -m tools.build_fund_features \
  --prefix /data/mmap/v3/1min/all-ohlcv \
  --snapshots /data/pit/snapshots.parquet \
  --events /data/pit/events.parquet \
  --feature-cols ep,bp,roe,rev_yoy,profit_yoy,cons_eps_chg_1m \
  --industry-col industry \
  --start 20150101 --end 20251231 \
  --out /data/fund/ohlcv-fund \
  --probe-embeddings /path/to/existing/global_step_20000/probe/embeddings.npz   # optional: also writes fund_extra.npz
```

Input schema and exact visibility rules are documented in `tools/build_fund_features.py`'s module docstring. In short:
date-only announcements are assumed public **after close** of `announce_date`; row `(symbol, date=d)` only sees
records strictly before **`d 09:15:00`** (pre-open of trading day `d`), so the same leak-free vector serves all 24
intraday anchors of day `d` and 15:00 / 11:30 probes (identical features in training and probing -> zero train/serve
skew). Snapshot features are winsorized, optionally industry-demeaned, z-scored and clipped per date; event streams
become per-type `ev_<type>_{cnt20,val20,decay60,days_since}` columns.

Outputs in `--out`: `fund_table.parquet` (training table) and `fund_meta.json` (`feature_columns`, `fund_features`
count, `fund_tokens_suggestion`).

### 2. Train with `fund_token` (or warm-start from an existing MC-JEPA run)

Config template: `mc_jepa/configs/panel/mc-jepa-fund-panel-ohlcv-10m.yaml` (paper MC-JEPA + `fund_features`/`fund_tokens`).

```bash
# Set data.fund_path to an ABSOLUTE plain-string path (not a ${...} Hydra interpolation), and model.fund_features
# to fund_meta.json["fund_features"] (encoder asserts fund.shape[-1] == config.fund_features).
torchrun --nproc_per_node=2 -m mc_jepa.trainer.panel_jepa_trainer \
  --config-name=mc-jepa-fund-panel-ohlcv-10m \
  data.train.prefix=/data/mmap/v4/1min/all-ohlcv \
  data.fund_path=/data/fund/ohlcv-fund/fund_table.parquet \
  model.fund_features=<F_from_fund_meta_json> model.fund_tokens=2 \
  trainer.default_local_dir=/runs/mc-jepa-fund/exp1 \
  trainer.init_model_from=/runs/mc-jepa-vanilla/global_step_20000   # optional warm start
```

Warm start tip: use `trainer.init_model_from` (modules absent from the old checkpoint, i.e. `fund_embed`, keep fresh
initialization and CLS output width is unchanged). Do **not** use `trainer.init_encoder_from` from a non-fund
checkpoint — `load_encoders` asserts strict key equality for encoder weights.

### 3. Probe and validate incremental value

`embed` rebuilds `fund` automatically from the parent `config.yaml` (`data.fund_path` / `data.fund_columns`) when
`model.fund_features > 0`, so the exported `online` state already conditions on fundamentals. Standard ridge probe
(`--all-preds` for paired tests) works as usual.

To check how much gain is genuine representation improvement vs. simply reading fundamentals, also run:
1. `online` from a vanilla MC-JEPA checkpoint (no fund input in pretraining);
2. `fund_extra.npz` alone via `probe --extra fund_extra.npz --features fund`;
3. `online + fund` on the vanilla encoder via `probe --extra fund_extra.npz --features online+fund` (late fusion);
4. compare against the pretraining-time fused model's `online` on 20d / 60d targets (and orthogonalize predictions
   against industry/size/value to isolate incremental signal).

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Code vendored under `external/` keeps its own license.
