# Teus

Teus provides an event-focused forecasting pipeline for continuous hourly
discharge data. Classical scikit-learn regressors and curated Torch time-series
models share the same peak-event selection, expanding backtests, prediction
tables, and metrics.

## Classical ML

Users provide any cloneable scikit-learn regressor:

```python
from sklearn.linear_model import LinearRegression

from teus.experiments import ArtifactConfig, run_ml_experiment
from teus.forecasting import DatasetRegistry

datasets = DatasetRegistry("data/overprocessed")
df = datasets.load("D08A084")

ml_result = run_ml_experiment(
    model=LinearRegression(),
    data=df,
    history=168,
    horizon=72,
    backtest_count=3,
    progress=True,
    artifacts=ArtifactConfig(dataset_label="D08A084"),
)
print(ml_result.metrics)
```

Classical models are fitted as one-step regressors and forecast recursively; known future covariates are advanced at each step.

## Torch models

Torch architectures are created through the curated registry:

```python
from teus.experiments import ArtifactConfig, TorchTrainingConfig, run_torch_experiment
from teus.forecasting import DatasetRegistry, TorchModelRegistry

datasets = DatasetRegistry("data/overprocessed")
df = datasets.load("D08A084")

models = TorchModelRegistry()
print(models.list())
model = models.create("attention_seq2seq", hidden_dim=64, num_layers=1)

torch_result = run_torch_experiment(
    model=model,
    training=TorchTrainingConfig(device="auto", progress=True),
    data=df,
    history=168,
    horizon=72,
    backtest_count=3,
    artifacts=ArtifactConfig(dataset_label="D08A084"),
)
print(torch_result.metrics)
```

The registry contains `mlp`, `gru`, `lstm`, `seq2seq`, and
`attention_seq2seq`. Torch models predict the full horizon directly from the
historical target/covariate sequence and horizon-aligned known future
covariates. Training uses a purged chronological validation tail, early
stopping, and statistics fitted only on optimizer-training rows. LSTM and
attention default to 64 hidden units and one recurrent layer for
laptop-GPU throughput. Explicit `hidden_dim` and `num_layers` overrides remain
available. MLP keeps its 128-unit default. Returned `FittedTorchModel` objects
retain preprocessing statistics and can forecast raw values:

```python
fitted = torch_result.models[-1]
prediction = fitted.forecast(history_values, future_covariates)
```

Both approaches display event progress. Torch runs additionally display live
epoch training loss, validation loss, best loss, early-stopping patience, and
the selected device. CUDA training uses automatic mixed precision by default;
set `mixed_precision=False` to disable it. Scheduled sampling is generated once
per batch without synchronizing the GPU at every forecast lead. CUDA loaders
also pin host memory, use non-blocking transfers, and select fused Adam.
Set `progress=False` on `run_ml_experiment` or `TorchTrainingConfig` to keep
automated runs silent.

Metrics include MAE, RMSE, R², and thresholded MAPE. MAPE uses only observations
where the actual discharge is strictly above
`data[target_col].quantile(peak_quantile)`, matching event detection. The
default percentile is `0.99`; pass `peak_quantile=0.995` to tighten both event
detection and MAPE evaluation. `mape_count` records how many forecast
observations qualified.

## Data contract

Both runners accept only a Polars `DataFrame`. The default columns are `Tarih`,
`Debi`, and `Yagis`; timestamps must be strictly increasing continuous hourly
observations, and target/covariate values must be finite numeric values without
nulls. Pass `covariate_cols=()` for target-only forecasting. Experiments
support exactly a 72-hour horizon.

Rainfall weights in `data/raw/agi.json` are percentages. The processing
workflow converts each weight to a multiplier by dividing it by 100; it does
not renormalize weights across the available gauges. Existing Parquet files are
not regenerated automatically.

`backtest_count` is a maximum, not a quota. If 50 backtests are requested but
only 12 non-overlapping events exceed the selected threshold and have enough
history plus a complete forecast horizon, the result contains those 12 events.
Teus never splits ranges or relaxes `peak_quantile` to reach the requested
count. If no event qualifies, the runner raises `ValueError` before training or
creating artifacts.

## Run artifacts and best models

Artifact persistence is enabled by default. Each successful experiment creates
an atomic directory under `runs/` containing:

- a JSON manifest with the dataset fingerprint, run settings, hyperparameters,
  environment, and event metadata;
- event, prediction, and metric tables in both Parquet and CSV;
- an RMSE/MAPE summary plot and one observed-versus-predicted plot per event;
- one fitted model per event (`joblib` for classical ML, or Torch weights plus
  model/scaler metadata);
- per-event Torch training-history tables and a training-loss graph;
- a `report.html` page containing run metadata, hyperparameters, metrics,
  events, forecast/training graphs, predictions, and links to the saved files.

Use `ArtifactConfig` to choose the locations and attach a human-readable dataset
label:

```python
from teus.experiments import ArtifactConfig

artifacts = ArtifactConfig(
    runs_dir="runs",
    checkpoints_dir="checkpoints",
    dataset_label="D08A084",
)
```

Pass `artifacts=None` to either runner to disable persistence.

Every saved run and checkpoint includes an explicit serving `input_contract`:

```json
{
  "input_mode": "multivariate",
  "target_column": "Debi",
  "required_covariates": ["Yagis"],
  "feature_columns": ["Debi", "Yagis"]
}
```

Target-only runs use `"input_mode": "univariate"` and an empty
`required_covariates` list. Input contracts are part of checkpoint grouping, so
target-only and rain-dependent versions of the same model/event remain separate
champions and are never merged into the same comparison.

For every matching dataset fingerprint, column configuration, history, horizon,
event, model family, and model identity, Teus promotes lower thresholded event
MAPE to `checkpoints/`, using lower event RMSE as the tie-breaker.
Hyperparameter variants therefore compete for the same model checkpoint. Each
event checkpoint directory also contains
`comparison.png`, `comparison.parquet`, and `comparison.json`, merging the
current best forecast from every referenced ML and Torch model.
The single `checkpoints/index.html` dashboard shows every current champion
across datasets and events, with filters and links back to each run report. It
is refreshed after every persisted experiment.
Call `ArtifactStore(artifacts).refresh_checkpoint_dashboard()` to rebuild it
manually after copying or restoring checkpoint directories.

Best models can be inspected and loaded without knowing their filesystem path:

```python
from teus.experiments import ArtifactStore

store = ArtifactStore(artifacts)
print(
    store.list_best(
        dataset_label="D08A084",
        input_mode="univariate",
        required_covariates=(),
    )
)

model = store.load_best(
    dataset_label="D08A084",
    family="torch",
    model_name="attention_seq2seq",
    event_id="start-20240101T000000_peak-20240101T120000",
    history=168,
    horizon=72,
    input_mode="univariate",
    required_covariates=(),
)
```

`load_checkpoint(path)` is available when the exact checkpoint directory is
already known. Only load trusted local checkpoints.

## Full experiment matrix

Running `main.py` executes the four literal datasets `E13A031`, `D22A082`,
`D22A114`, and `D13A074` at a 72-hour horizon in target-only mode. It runs all
three configured classical models and the `mlp`, `lstm`, and
`attention_seq2seq` Torch models, for 24 runs total. Each run evaluates at most
two events. MLP/LSTM receive 100 epochs and attention receives 20. Main uses
batch sizes 1024, 512, and 256 for MLP, LSTM, and attention respectively; LSTM
and attention both use their 64-unit, one-layer defaults. Individual failures
do not stop the remaining runs.
