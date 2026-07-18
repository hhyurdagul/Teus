from __future__ import annotations

import importlib
import sys
from types import ModuleType

import pytest

import teus.experiments
import teus.forecasting


class EmptyDatasetRegistry:
    def __init__(self, root: str) -> None:
        self.root = root

    def list(self) -> tuple[str, ...]:
        return ()


@pytest.fixture
def main_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(teus.forecasting, "DatasetRegistry", EmptyDatasetRegistry)
    sys.modules.pop("main", None)
    return importlib.import_module("main")


def test_main_has_no_batch_configuration_machinery(main_module: ModuleType) -> None:
    removed_names = {
        "HORIZONS",
        "INPUT_CONFIGURATIONS",
        "ML_MODEL_FACTORIES",
        "TORCH_MODEL_NAMES",
        "ExperimentConfig",
        "BatchFailure",
        "BatchSummary",
        "iter_experiment_configs",
        "run_batch",
    }

    assert removed_names.isdisjoint(vars(main_module))


def test_main_runs_literal_matrix_and_continues_after_failure(
    main_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Registry:
        load_calls = 0

        def list(self) -> tuple[str, ...]:
            return ("station",)

        def load(self, name: str) -> str:
            self.load_calls += 1
            return f"data:{name}"

    datasets = Registry()
    monkeypatch.setattr(main_module, "DatasetRegistry", lambda root: datasets)
    ml_calls: list[dict[str, object]] = []
    torch_calls: list[dict[str, object]] = []

    def record_ml(**kwargs: object) -> None:
        ml_calls.append(kwargs)
        if len(ml_calls) == 1:
            raise RuntimeError("broken model")

    monkeypatch.setattr(main_module, "run_ml_experiment", record_ml)
    monkeypatch.setattr(
        main_module,
        "run_torch_experiment",
        lambda **kwargs: torch_calls.append(kwargs),
    )

    main_module.main()

    calls = ml_calls + torch_calls
    assert datasets.load_calls == 4
    assert len(ml_calls) == 12
    assert len(torch_calls) == 12
    assert {call["horizon"] for call in calls} == {72}
    assert {call["covariate_cols"] for call in calls} == {()}
    assert {type(call["model"]).__name__ for call in ml_calls} == {
        "LinearRegression",
        "XGBRegressor",
        "HistGradientBoostingRegressor",
    }
    assert len({id(call["model"]) for call in ml_calls}) == 12
    assert {call["model"].name for call in torch_calls} == {
        "mlp",
        "lstm",
        "attention_seq2seq",
    }
    assert {call["data"] for call in calls} == {
        "data:E13A031",
        "data:D22A082",
        "data:D22A114",
        "data:D13A074",
    }
    assert all(call["history"] == 168 for call in calls)
    assert all(call["backtest_count"] == 2 for call in calls)
    assert {call["artifacts"].dataset_label for call in calls} == {
        "E13A031",
        "D22A082",
        "D22A114",
        "D13A074",
    }
    assert all(
        call["training"].epochs
        == (20 if call["model"].name == "attention_seq2seq" else 100)
        for call in torch_calls
    )
    recurrent_models = [
        call["model"]
        for call in torch_calls
        if call["model"].name in {"lstm", "attention_seq2seq"}
    ]
    assert all(model.hidden_dim == 64 for model in recurrent_models)
    assert all(model.num_layers == 1 for model in recurrent_models)
    assert {
        call["model"].name: call["training"].batch_size for call in torch_calls
    } == {
        "mlp": 1024,
        "lstm": 512,
        "attention_seq2seq": 256,
    }
    assert "broken model" in capsys.readouterr().out
