from __future__ import annotations

import html
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import polars as pl

from .input_contract import resolve_input_contract


_STYLES = """
:root { color-scheme: light; font-family: Inter, system-ui, sans-serif; }
body { margin: 0; background: #f4f7f9; color: #17212b; }
main { width: min(1400px, calc(100% - 2rem)); margin: 2rem auto 5rem; }
h1, h2, h3 { color: #123047; }
.hero, .card { background: white; border: 1px solid #dce5eb; border-radius: 14px;
  box-shadow: 0 5px 20px rgba(24, 49, 66, .07); padding: 1.25rem; margin: 1rem 0; }
.meta, .filters { display: flex; flex-wrap: wrap; gap: .6rem 1.2rem; }
.pill { background: #e7f4f4; border-radius: 999px; padding: .35rem .7rem; }
img { display: block; width: 100%; height: auto; border-radius: 8px; }
.plot { max-width: 1100px; margin: 1rem auto; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: .9rem; }
th, td { border-bottom: 1px solid #dce5eb; padding: .55rem; text-align: left;
  white-space: nowrap; }
th { background: #eef4f7; position: sticky; top: 0; }
details { margin-top: 1rem; }
summary { cursor: pointer; color: #175c73; font-weight: 650; }
pre { overflow-x: auto; background: #13232e; color: #e9f4f7; padding: 1rem;
  border-radius: 8px; }
a { color: #08748f; }
label { display: grid; gap: .25rem; font-size: .78rem; color: #456; }
input, select { min-width: 145px; padding: .55rem; border: 1px solid #b9c8d1;
  border-radius: 8px; background: white; }
.empty { color: #647680; font-style: italic; }
"""


def _display(value: object) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    return str(value)


def _escape(value: object) -> str:
    return html.escape(_display(value), quote=True)


def _dataframe_table(frame: pl.DataFrame) -> str:
    headings = "".join(f"<th>{_escape(column)}</th>" for column in frame.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{_escape(value)}</td>" for value in row) + "</tr>"
        for row in frame.iter_rows()
    )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        f"{headings}</tr></thead><tbody>{rows}</tbody></table></div>"
    )


def _json_block(value: object) -> str:
    serialized = json.dumps(value, indent=2, sort_keys=True, default=str)
    return f"<pre>{html.escape(serialized)}</pre>"


def write_run_report(
    run_dir: Path,
    *,
    manifest: dict[str, object],
    events: pl.DataFrame,
    predictions: pl.DataFrame,
    metrics: pl.DataFrame,
) -> Path:
    """Write the complete static report for a staged experiment run."""

    time_col = str(manifest["run_parameters"]["time_col"])
    event_sections: list[str] = []
    for event in manifest["events"]:
        backtest_id = int(event["backtest_id"])
        event_id = str(event["event_id"])
        event_metrics = metrics.filter(
            (pl.col("scope") == "event") & (pl.col("backtest_id") == backtest_id)
        )
        quantile_columns = [
            column for column in predictions.columns if column.startswith("q")
        ]
        event_predictions = predictions.filter(
            pl.col("backtest_id") == backtest_id
        ).select(
            time_col,
            "step",
            "actual",
            "predicted",
            *quantile_columns,
        )
        training_section = ""
        if event.get("training_plot"):
            training_section = f"""
              <h4>Training history</h4>
              <img class="plot" src="{_escape(event["training_plot"])}"
                alt="Training history for {_escape(event_id)}">
              <p>
                <a href="{_escape(event["training_history_csv"])}">History CSV</a>
                ·
                <a href="{_escape(event["training_history_parquet"])}">
                  History Parquet
                </a>
              </p>
            """
        event_sections.append(
            f"""
            <section class="card">
              <h3>{_escape(event_id)}</h3>
              <div class="meta">
                <span class="pill">Peak: {_escape(event["peak_time"])}</span>
                <span class="pill">Forecast: {_escape(event["forecast_start"])}
                  – {_escape(event["forecast_end"])}</span>
              </div>
              {_dataframe_table(event_metrics)}
              <img class="plot" src="{_escape(event["forecast_plot"])}"
                alt="Forecast graph for {_escape(event_id)}">
              <p><a href="{_escape(event["model_path"])}">Saved event model</a></p>
              {training_section}
              <details>
                <summary>Event predictions</summary>
                {_dataframe_table(event_predictions)}
              </details>
            </section>
            """
        )

    dataset = manifest["dataset"]
    input_contract = resolve_input_contract(manifest)
    required_inputs = ", ".join(input_contract["required_covariates"]) or "None"
    report = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Teus run {_escape(manifest["run_id"])}</title>
  <style>{_STYLES}</style>
</head>
<body>
<main>
  <section class="hero">
    <h1>Teus experiment run</h1>
    <div class="meta">
      <span class="pill">Run: {_escape(manifest["run_id"])}</span>
      <span class="pill">Dataset: {_escape(dataset["label"])}</span>
      <span class="pill">Model: {_escape(manifest["family"]).upper()} /
        {_escape(manifest["model_name"])}</span>
      <span class="pill">History: {_escape(manifest["history"])}</span>
      <span class="pill">Horizon: {_escape(manifest["horizon"])}</span>
      <span class="pill">Input mode: {_escape(input_contract["input_mode"])}</span>
      <span class="pill">Required inputs: {_escape(required_inputs)}</span>
      <span class="pill">Backtests:
        {_escape(manifest["run_parameters"]["actual_backtest_count"])} /
        {_escape(manifest["run_parameters"]["requested_backtest_count"])} requested
      </span>
    </div>
  </section>
  <section class="card">
    <h2>Metrics</h2>
    <p>Thresholded MAPE includes only observations strictly above the
      dataset discharge quantile threshold.</p>
    {_dataframe_table(metrics)}
    <img class="plot" src="metrics.png" alt="Experiment metric graph">
  </section>
  <section class="card">
    <h2>Run configuration</h2>
    <details><summary>Detected events</summary>
      {_dataframe_table(events)}</details>
    <details open><summary>Run parameters</summary>
      {_json_block(manifest["run_parameters"])}</details>
    <details><summary>Model hyperparameters</summary>
      {_json_block(manifest["model_hyperparameters"])}</details>
    <details><summary>Training hyperparameters</summary>
      {_json_block(manifest["training_hyperparameters"])}</details>
    <details><summary>Environment</summary>
      {_json_block(manifest["environment"])}</details>
    <p><a href="events.csv">Events CSV</a> ·
      <a href="predictions.csv">Predictions CSV</a> ·
      <a href="metrics.csv">Metrics CSV</a></p>
  </section>
  <h2>Events</h2>
  {"".join(event_sections)}
</main>
</body>
</html>
"""
    destination = run_dir / "report.html"
    destination.write_text(report, encoding="utf-8")
    return destination


def _select_options(values: set[str]) -> str:
    return '<option value="">All</option>' + "".join(
        f'<option value="{_escape(value)}">{_escape(value)}</option>'
        for value in sorted(values)
    )


def write_checkpoint_dashboard(checkpoints_dir: Path) -> Path:
    """Atomically rebuild the single dashboard for every promoted checkpoint."""

    grouped: dict[Path, list[dict[str, object]]] = defaultdict(list)
    for manifest_path in checkpoints_dir.rglob("manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("checkpoint_kind") == "best_model":
            manifest["_checkpoint_dir"] = manifest_path.parent
            grouped[manifest_path.parent.parent].append(manifest)

    datasets: set[str] = set()
    families: set[str] = set()
    models: set[str] = set()
    histories: set[str] = set()
    horizons: set[str] = set()
    input_modes: set[str] = set()
    cards: list[str] = []
    for event_root, champions in sorted(grouped.items(), key=lambda item: str(item[0])):
        champions.sort(key=lambda item: (str(item["family"]), str(item["model_name"])))
        first = champions[0]
        dataset_label = _display(first.get("dataset", {}).get("label"))
        family_values = {str(item["family"]) for item in champions}
        model_values = {str(item["model_name"]) for item in champions}
        history = str(first["history"])
        horizon = str(first["horizon"])
        first_contract = resolve_input_contract(first)
        input_mode = str(first_contract["input_mode"])
        required_inputs = ", ".join(first_contract["required_covariates"]) or "None"
        datasets.add(dataset_label)
        families.update(family_values)
        models.update(model_values)
        histories.add(history)
        horizons.add(horizon)
        input_modes.add(input_mode)

        rows = []
        for champion in champions:
            input_contract = resolve_input_contract(champion)
            checkpoint_dir = champion["_checkpoint_dir"]
            relative_checkpoint = checkpoint_dir.relative_to(checkpoints_dir)
            run_path = Path(str(champion.get("run_path", "")))
            try:
                run_report = (run_path / "report.html").relative_to(
                    checkpoints_dir, walk_up=True
                )
            except (ValueError, OSError):
                run_report = run_path / "report.html"
            mape = champion.get("event_mape")
            rows.append(
                "<tr>"
                f"<td>{_escape(champion['family'])}</td>"
                f"<td>{_escape(champion['model_name'])}</td>"
                f"<td>{_escape(input_contract['input_mode'])}</td>"
                f"<td>{_escape(', '.join(input_contract['required_covariates']) or 'None')}</td>"
                f"<td>{_escape(champion.get('event_rmse'))}</td>"
                f"<td>{_escape(mape)}</td>"
                f"<td>{_escape(champion.get('event_mape_count'))}</td>"
                f'<td><a href="{_escape(relative_checkpoint)}">checkpoint</a></td>'
                f'<td><a href="{_escape(run_report)}">run</a></td>'
                "</tr>"
            )
        comparison = event_root / "comparison.png"
        comparison_relative = comparison.relative_to(checkpoints_dir)
        search = " ".join(
            [
                dataset_label,
                str(first["event_id"]),
                *family_values,
                *model_values,
                input_mode,
                required_inputs,
            ]
        ).lower()
        cards.append(
            f"""
            <section class="card checkpoint-card"
              data-dataset="{_escape(dataset_label)}"
              data-family="{_escape(" ".join(sorted(family_values)))}"
              data-model="{_escape(" ".join(sorted(model_values)))}"
              data-input-mode="{_escape(input_mode)}"
              data-history="{_escape(history)}"
              data-horizon="{_escape(horizon)}"
              data-search="{_escape(search)}">
              <h2>{_escape(dataset_label)} · {_escape(first["event_id"])}</h2>
              <div class="meta">
                <span class="pill">History: {_escape(history)}</span>
                <span class="pill">Horizon: {_escape(horizon)}</span>
                <span class="pill">Input mode: {_escape(input_mode)}</span>
                <span class="pill">Required inputs: {_escape(required_inputs)}</span>
                <span class="pill">Threshold: {_escape(first.get("event_discharge_threshold"))}</span>
              </div>
              <img class="plot" src="{_escape(comparison_relative)}"
                alt="Best checkpoint comparison for {_escape(first["event_id"])}">
              <div class="table-wrap"><table>
                <thead><tr><th>Family</th><th>Model</th><th>Input mode</th>
                  <th>Required inputs</th><th>RMSE</th>
                  <th>Thresholded MAPE</th><th>Qualifying points</th>
                  <th>Checkpoint</th><th>Run report</th></tr></thead>
                <tbody>{"".join(rows)}</tbody>
              </table></div>
            </section>
            """
        )

    empty = (
        '<p class="card empty">No promoted checkpoints are available yet.</p>'
        if not cards
        else ""
    )
    dashboard = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Teus best checkpoints</title>
  <style>{_STYLES}</style>
</head>
<body>
<main>
  <section class="hero">
    <h1>Teus best checkpoints</h1>
    <p>Current per-event champions. Promotion uses lower thresholded MAPE,
      with lower RMSE as the tie-breaker.</p>
    <div class="filters">
      <label>Dataset<select id="dataset-filter">{_select_options(datasets)}</select></label>
      <label>Family<select id="family-filter">{_select_options(families)}</select></label>
      <label>Model<select id="model-filter">{_select_options(models)}</select></label>
      <label>Input mode<select id="input-mode-filter">{_select_options(input_modes)}</select></label>
      <label>History<select id="history-filter">{_select_options(histories)}</select></label>
      <label>Horizon<select id="horizon-filter">{_select_options(horizons)}</select></label>
      <label>Event search<input id="checkpoint-filter" type="search"
        placeholder="Event or model"></label>
    </div>
  </section>
  {empty}
  {"".join(cards)}
</main>
<script>
const controls = {{
  dataset: document.querySelector('#dataset-filter'),
  family: document.querySelector('#family-filter'),
  model: document.querySelector('#model-filter'),
  inputMode: document.querySelector('#input-mode-filter'),
  history: document.querySelector('#history-filter'),
  horizon: document.querySelector('#horizon-filter'),
  search: document.querySelector('#checkpoint-filter')
}};
function filterCards() {{
  document.querySelectorAll('.checkpoint-card').forEach(card => {{
    const matches = (!controls.dataset.value || card.dataset.dataset === controls.dataset.value)
      && (!controls.family.value || card.dataset.family.split(' ').includes(controls.family.value))
      && (!controls.model.value || card.dataset.model.split(' ').includes(controls.model.value))
      && (!controls.inputMode.value || card.dataset.inputMode === controls.inputMode.value)
      && (!controls.history.value || card.dataset.history === controls.history.value)
      && (!controls.horizon.value || card.dataset.horizon === controls.horizon.value)
      && (!controls.search.value || card.dataset.search.includes(controls.search.value.toLowerCase()));
    card.hidden = !matches;
  }});
}}
Object.values(controls).forEach(control => control.addEventListener('input', filterCards));
</script>
</body>
</html>
"""
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    destination = checkpoints_dir / "index.html"
    temporary = checkpoints_dir / f".index.html.tmp-{uuid4().hex}"
    try:
        temporary.write_text(dashboard, encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
