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
            return ("E13A031", "D22A082", "D22A114", "D13A074", "D08A084")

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
    assert datasets.load_calls == 5
    assert len(ml_calls) == 12
    assert len(torch_calls) == 16
    assert {call["horizon"] for call in calls} == {72}
    assert {call["covariate_cols"] for call in calls} == {("Yagis",)}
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
        == (50 if call["model"].name == "attention_seq2seq" else 100)
        for call in torch_calls
    )
    pooled_calls = [call for call in torch_calls if call.get("pooling") is not None]
    per_station_calls = [call for call in torch_calls if call.get("pooling") is None]
    assert len(pooled_calls) == 4
    assert len(per_station_calls) == 12
    assert {call["model"].name for call in pooled_calls} == {
        "attention_seq2seq"
    }
    assert all(
        call["station_label"] == call["artifacts"].dataset_label
        for call in pooled_calls
    )
    assert {call["pooling"].train_stride for call in pooled_calls} == {2}
    assert {
        tuple(sorted(call["pooling"].frames)) for call in pooled_calls
    } == {("D08A084", "D13A074", "D22A082", "D22A114", "E13A031")}
    recurrent_models = [
        call["model"]
        for call in torch_calls
        if call["model"].name in {"lstm", "attention_seq2seq"}
    ]
    assert all(model.hidden_dim == 64 for model in recurrent_models)
    assert all(model.num_layers == 1 for model in recurrent_models)
    assert {
        call["training"].batch_size
        for call in torch_calls
        if call["model"].name == "mlp"
    } == {1024}
    assert {
        call["training"].batch_size
        for call in torch_calls
        if call["model"].name == "lstm"
    } == {512}
    assert {
        call["training"].batch_size
        for call in torch_calls
        if call["model"].name == "attention_seq2seq"
    } == {256}
    assert "broken model" in capsys.readouterr().out


def test_run_pooled_runs_only_the_pooled_torch_configuration(
    main_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Registry:
        def list(self) -> tuple[str, ...]:
            return ("E13A031", "D22A082", "D22A114", "D13A074", "D08A084")

        def load(self, name: str) -> str:
            return f"data:{name}"

    monkeypatch.setattr(main_module, "DatasetRegistry", lambda root: Registry())
    ml_calls: list[dict[str, object]] = []
    torch_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        main_module, "run_ml_experiment", lambda **kwargs: ml_calls.append(kwargs)
    )
    monkeypatch.setattr(
        main_module,
        "run_torch_experiment",
        lambda **kwargs: torch_calls.append(kwargs),
    )

    main_module.run_pooled(train_stride=4, epochs=9)

    assert not ml_calls
    assert len(torch_calls) == 4
    assert {call["model"].name for call in torch_calls} == {"attention_seq2seq"}
    assert {call["covariate_cols"] for call in torch_calls} == {("Yagis",)}
    assert all(call["pooling"].train_stride == 4 for call in torch_calls)
    assert all(call["training"].epochs == 9 for call in torch_calls)
    assert [call["station_label"] for call in torch_calls] == [
        "E13A031",
        "D22A082",
        "D22A114",
        "D13A074",
    ]
    assert all(
        call["station_label"] == call["artifacts"].dataset_label
        for call in torch_calls
    )
