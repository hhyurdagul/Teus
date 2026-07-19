# Teus — Forecasting Flash Floods Before They Happen

**A deep learning system that predicts river discharge up to 72 hours ahead at Turkish hydrometric stations — built end-to-end, from raw sensor data to a self-updating model-serving API.**

| | | | | |
| --- | --- | --- | --- | --- |
| **Horizon** 72 hours | **Stations** 5 | **Models** 5 + TimesFM | **Best flood MAPE** 8.2% | **Status** ongoing since mid-2025 |

I lead this project as **Lead R&D AI Engineer at Universal Software**, coordinating everyone involved: our R&D team on the modeling and engineering side, and domain experts from the water-management side who ground the event definitions, station selection, and rainfall weighting in real hydrology. The project started in mid-2025 and is under active development — the results below are the current state, not a final report.

**Code:** [github.com/hhyurdagul/Teus](https://github.com/hhyurdagul/Teus) · *Python · PyTorch · scikit-learn · Polars · FastAPI*

![72-hour flash flood forecast at station D22A114](results/portfolio/d22a114-flood-forecast.png)

*July 4, 2023, station D22A114. The river sat at ~5 m³/s all morning. By 4 PM it was at 72 m³/s — a 14× surge in four hours. The orange line is my model's forecast: peak magnitude matched almost exactly, timing within an hour. R² = 0.95, flood-window error ~10%.*

> Plot labels are in Turkish, from the original reports: **Debi** = discharge, **Yagis** = rainfall, **Taşkın** = flood, **Değer** = value, **Tarih** = date.

---

## The problem: floods are rare, and that breaks everything

River discharge data looks easy until you understand what you're actually being asked to predict. Here is five years of hourly data from one station:

![Five years of discharge and rainfall at D22A114, flood events marked in red](results/portfolio/d22a114-overview.png)

The blue line at the bottom is the river. The red bars are floods. That's the entire problem in one picture:

- **The events that matter are ~1% of the data.** A model that predicts "tomorrow looks like today" is right 99% of the time and useless 100% of the time it matters. Standard train/test splits and average-error metrics reward exactly that model.
- **Flash floods are violent and fast.** These are small Turkish basins where a storm turns a calm stream into a 10–14× surge within hours. The signal that a flood is coming lives almost entirely in the rainfall, not in the river's own history.
- **MAPE lies on this data.** When the river runs near zero for months, percentage errors explode on quiet days and hide catastrophic misses on flood days. Several of my baselines posted "great" average MAPE while missing every single peak.
- **Naive backtesting leaks.** Random splits put flood hours in both train and test. Normalization statistics computed over the full series leak the future. Validation sets adjacent to training data leak through autocorrelation.

So before writing a single model, I built an **evaluation protocol** that couldn't be gamed:

1. Detect flood events as peaks above the station's 99th-percentile discharge.
2. Backtest on **non-overlapping event windows**, walking forward in time with an expanding training window — every forecast is made by a model that has never seen its future.
3. Score with **flood-thresholded metrics**: MAPE and MAE computed *only* on hours where the river actually exceeded the event threshold, plus a 6-hour peak-window MAPE that isolates the moment of crisis.
4. Purge the boundary between training and validation, and fit all normalization statistics on training rows only.

This protocol shaped the project more than any architecture decision. It's the difference between a model that looks good and a model you'd let page someone at 3 AM.

## The models: a controlled shootout

Five architectures competed under identical conditions — same events, same expanding windows, same features (past discharge + basin-weighted rainfall, with future rainfall as a known covariate), at both 24-hour and 72-hour horizons across five stations:

| Model | Strategy |
| --- | --- |
| **Seq2Seq (encoder–decoder RNN)** | Encodes 168 h of history, decodes the full horizon step by step, conditioning on future rainfall |
| MIMO LSTM / MIMO MLP | Predict all horizon steps in one shot |
| Autoregressive LSTM / MLP | Predict one step, feed it back, repeat |

The result wasn't close. Flood-window MAPE on each station's best-forecast event, against the strongest baseline *on that same event* (lower is better):

| Station | Seq2Seq | Best baseline | Seq2Seq R² across events |
| --- | --- | --- | --- |
| D22A114 | **8.8%** | 86.4% | 0.90–0.95 |
| D13A074 | **8.2%** | 38.5% | 0.85–0.88 |
| D08A115 | **22.5%** | 65.2% | 0.65–0.74 |
| D22A082 | **22.5%** | 53.7% | 0.61–0.84 |
| D08A084 | **34.7%** | 88.8% | 0.27–0.55 |

The baselines' pattern was consistent and damning: MIMO models regressed to a smooth mean and flattened every peak (flood MAPE routinely 90–99% — they essentially predicted "no flood"); autoregressive models drifted as their own errors compounded over 72 steps. Only the seq2seq architecture, fed future rainfall through its decoder, reconstructed the *shape* of a flood: onset, peak, recession.

Two details mattered more than model size:

- **Scheduled sampling.** Training the decoder only on ground-truth histories produces a model that falls apart on its own predictions. Gradually exposing it to its own outputs during training fixed the 72-hour drift.
- **Rainfall as a first-class input.** Gauge readings are weighted by basin contribution (percentages from hydrological surveys) and the future rainfall sequence is fed to the decoder as a known covariate. Without it, no architecture sees a flash flood coming — the river itself gives almost no warning.

## Case study: seeing a flood three days out

The 24-hour results are strong, but the operationally interesting question is the 72-hour horizon — enough lead time to actually move people and equipment.

![72-hour forecast of the August 2020 flood at D22A082](results/portfolio/d22a082-h72-flood.png)

*August 2020, station D22A082, forecasting three full days. Two quiet days, then a surge from ~20 to 141 m³/s. The model — predicting 72 hours in a single shot — called the surge, its day, and its recession curve, overshooting the peak (~177 predicted) rather than sleeping through it. In flood forecasting that asymmetry is the right one: a false alarm costs a wasted precaution; a miss costs lives.*

## And where it fails — because it does

A portfolio result you can trust needs its failure cases. Station D08A084 is a small, flashy basin where discharge spikes from near-zero with minimal rainfall lead-in, and it produced my worst numbers (flood MAPE 35–52%):

![Underpredicted flood peak at D08A084](results/portfolio/d08a084-hard-event.png)

*April 2021: the model sees the event coming and gets the timing right, but predicts 5 m³/s against an observed 20. The rainfall-to-runoff relationship here is dominated by antecedent soil moisture the input data simply doesn't contain.*

Diagnosing *why* — near-zero baseflow making relative errors explosive, missing soil-state features, too few historical events to learn from — directly motivated the next iteration: pooled multi-station training, where data-rich stations act as training donors for sparse ones, and zero-shot foundation-model baselines (Google's TimesFM 2.5 with in-context rainfall regressors) to establish what's achievable with no training at all.

## From experiment to product

Research code that can't be reproduced or served is a demo, not a system. Teus is one pipeline from raw gauge readings to a live forecast endpoint:

```mermaid
flowchart TB
    subgraph DATA["Data pipeline"]
        RAW["Raw station data<br/>discharge + rain gauges"] --> PROC["Processing<br/>basin-weighted rainfall,<br/>continuous hourly series"] --> REG["Dataset registry<br/>(Parquet)"]
    end

    subgraph EXP["Experiment pipeline — one protocol for every model"]
        EVT["Flood event detection<br/>peaks > 99th percentile"] --> BT["Expanding-window backtests<br/>non-overlapping events"]
        BT --> ML["scikit-learn regressors<br/>(recursive)"]
        BT --> DL["Torch models<br/>MLP · GRU · LSTM · Seq2Seq · attention"]
        BT --> FM["TimesFM 2.5<br/>zero-shot baseline"]
    end

    subgraph ART["Artifacts & model selection"]
        RUNS["Run artifacts<br/>manifest · metrics · plots ·<br/>fitted models · HTML report"] --> CHAMP["Champion promotion<br/>best flood MAPE per station,<br/>event, and input contract"]
        CHAMP --> DASH["Champions dashboard"]
    end

    subgraph SERVE["Serving"]
        API["FastAPI service<br/>runtime checkpoint discovery,<br/>eligibility-aware champion selection,<br/>validated hot-swap on promotion"] --> OUT["72 h discharge forecast"]
    end

    REG --> EVT
    ML --> RUNS
    DL --> RUNS
    FM --> RUNS
    CHAMP --> API
```

Around the models, that means:

- **A unified experiment pipeline** — any scikit-learn regressor or curated Torch model (MLP, GRU, LSTM, Seq2Seq, attention Seq2Seq) runs through the same event selection, backtesting, and metrics, so every comparison is apples-to-apples by construction.
- **Reproducible run artifacts.** Every experiment atomically writes a manifest (dataset fingerprint, hyperparameters, environment), prediction and metric tables, plots, fitted models, and a self-contained HTML report. Every number in this page traces back to one.
- **Automatic champion promotion.** A checkpoint store compares runs per station, event, and input contract; promotes on flood MAPE with RMSE tie-break; and rebuilds a dashboard of current best models after every run.
- **A FastAPI serving layer** that discovers checkpoints at runtime and, per request, selects the best *eligible* champion — rain-dependent models compete only when future rainfall is actually supplied. Newly promoted checkpoints hot-swap in after validation; broken ones never displace a working model. CUDA training runs with mixed precision, pinned memory, and fused Adam, tuned to iterate on a laptop GPU.

## What this project taught me

- **Evaluation design is the product.** The honest protocol — event windows, expanding backtests, thresholded metrics — is what turned "my model has low error" into "my model predicts floods." Every impressive-looking shortcut I removed made the results smaller and more true.
- **Architecture should mirror the problem's causal structure.** Seq2Seq didn't win because it's fancier; it won because "condition a generated future on known future rainfall" is the shape of the actual physics.
- **Failure analysis is a feature.** Understanding D08A084's misses produced the roadmap — pooled training, foundation-model baselines, richer covariates — that a wall of green metrics never would have.

---

**Code:** [github.com/hhyurdagul/Teus](https://github.com/hhyurdagul/Teus)

**Full results:** per-model report sheets with every station, event, and forecast curve — [Seq2Seq](results/Seq2SeqModel.png) · [LSTM](results/LSTMModel.png) · [MLP](results/MLPModel.png) · [Linear](results/LinearModel.png) · [complete comparison tables (PDF)](results/experiments.pdf)

**Stack:** Python · PyTorch · scikit-learn · Polars · FastAPI · TimesFM · uv
