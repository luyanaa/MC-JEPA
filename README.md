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

### Evaluate

Frozen-encoder ridge probes on (stock, day) windows ending at the 15:00 close, using the v3 data
(train/val/test split by date; see `tools/eval_jepa_probe.py` for the task definitions):

```bash
PREFIX=/path/to/mmap-v3/1min/train-ohlcv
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
