import pytest
import torch
from torch import nn

from teus.forecasting import TorchModelRegistry
from teus.forecasting.torch_models import build_torch_model


MODEL_NAMES = ("attention_seq2seq", "gru", "lstm", "mlp", "seq2seq")


def model_spec(name: str):
    registry = TorchModelRegistry()
    overrides = {"hidden_dim": 4}
    if name != "mlp":
        overrides["num_layers"] = 1
    return registry.create(name, **overrides)


def test_torch_registry_lists_curated_models_and_creates_fresh_specs() -> None:
    registry = TorchModelRegistry()

    assert registry.list() == MODEL_NAMES
    first = registry.create("gru", hidden_dim=8, num_layers=1)
    second = registry.create("gru", hidden_dim=8, num_layers=1)
    assert first == second
    assert first is not second
    assert first.name == "gru"
    assert first.hidden_dim == 8
    assert first.num_layers == 1


def test_torch_registry_rejects_unknown_names_and_overrides() -> None:
    registry = TorchModelRegistry()

    with pytest.raises(KeyError, match="Available models: attention_seq2seq"):
        registry.create("transformer")
    with pytest.raises(TypeError, match="does not accept.*num_layers"):
        registry.create("mlp", num_layers=2)
    with pytest.raises(ValueError, match="hidden_dim must be at least 1"):
        registry.create("gru", hidden_dim=0)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_registered_models_return_a_direct_horizon(name: str) -> None:
    model = build_torch_model(
        model_spec(name),
        history=5,
        horizon=3,
        feature_count=2,
        covariate_count=1,
    )
    history_values = torch.randn(4, 5, 2)
    future_covariates = torch.randn(4, 3, 1)
    targets = torch.randn(4, 3)

    predicted = model(
        history_values,
        future_covariates,
        targets=targets,
        teacher_forcing_ratio=0.5,
    )

    assert predicted.shape == (4, 3)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_registered_models_support_target_only_forecasting(name: str) -> None:
    model = build_torch_model(
        model_spec(name),
        history=5,
        horizon=3,
        feature_count=1,
        covariate_count=0,
    )

    predicted = model(torch.randn(2, 5, 1), torch.empty(2, 3, 0))

    assert predicted.shape == (2, 3)


def test_lstm_registry_entry_builds_a_real_lstm() -> None:
    model = build_torch_model(
        model_spec("lstm"),
        history=5,
        horizon=3,
        feature_count=2,
        covariate_count=1,
    )

    assert any(isinstance(module, nn.LSTM) for module in model.modules())
