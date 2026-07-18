import pytest
import torch
from torch import nn

from teus.forecasting import TorchModelRegistry, TorchModelSpec
from teus.forecasting.torch_models import _teacher_forcing_mask, build_torch_model


MODEL_NAMES = ("attention_seq2seq", "gru", "lstm", "mlp", "seq2seq")


def model_spec(name: str):
    registry = TorchModelRegistry()
    overrides = {"hidden_dim": 4}
    if name != "mlp":
        overrides["num_layers"] = 1
    return registry.create(name, **overrides)


def test_teacher_forcing_mask_is_created_once_for_every_sample_and_lead() -> None:
    targets = torch.zeros((32, 72))
    torch.manual_seed(7)

    mask = _teacher_forcing_mask(
        batch_size=32,
        horizon=72,
        ratio=0.4,
        targets=targets,
        device=torch.device("cpu"),
    )

    assert mask is not None
    assert mask.shape == (32, 72)
    assert mask.dtype == torch.bool
    assert mask.any()
    assert (~mask).any()
    assert torch.unique(mask, dim=0).shape[0] > 1


def test_teacher_forcing_mask_handles_inference_and_ratio_endpoints() -> None:
    targets = torch.zeros((2, 3))

    assert (
        _teacher_forcing_mask(
            batch_size=2,
            horizon=3,
            ratio=0.5,
            targets=None,
            device=torch.device("cpu"),
        )
        is None
    )
    assert not _teacher_forcing_mask(
        batch_size=2,
        horizon=3,
        ratio=0.0,
        targets=targets,
        device=torch.device("cpu"),
    ).any()
    assert _teacher_forcing_mask(
        batch_size=2,
        horizon=3,
        ratio=1.0,
        targets=targets,
        device=torch.device("cpu"),
    ).all()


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


def test_torch_registry_uses_small_recurrent_defaults_for_laptop_gpus() -> None:
    registry = TorchModelRegistry()

    lstm = registry.create("lstm")
    attention = registry.create("attention_seq2seq")
    gru = registry.create("gru")
    mlp = registry.create("mlp")
    overridden = registry.create("lstm", hidden_dim=96, num_layers=2)

    assert (lstm.hidden_dim, lstm.num_layers) == (64, 1)
    assert (attention.hidden_dim, attention.num_layers) == (64, 1)
    assert (gru.hidden_dim, gru.num_layers) == (128, 2)
    assert mlp.hidden_dim == 128
    assert (overridden.hidden_dim, overridden.num_layers) == (96, 2)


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


def test_registered_attention_uses_versioned_bidirectional_topology() -> None:
    spec = model_spec("attention_seq2seq")
    model = build_torch_model(
        spec,
        history=5,
        horizon=3,
        feature_count=2,
        covariate_count=1,
    )

    assert spec.architecture_version == 2
    assert model.encoder.bidirectional is True
    assert model.decoder.hidden_size == 8
    assert model.head.in_features == 16


def test_legacy_attention_spec_keeps_unidirectional_topology() -> None:
    spec = TorchModelSpec(
        name="attention_seq2seq",
        hidden_dim=4,
        num_layers=1,
    )
    model = build_torch_model(
        spec,
        history=5,
        horizon=3,
        feature_count=2,
        covariate_count=1,
    )

    assert spec.architecture_version == 1
    assert model.encoder.bidirectional is False
    assert model.decoder.hidden_size == 4
    assert model.head.in_features == 4


def test_non_attention_models_reject_unknown_architecture_versions() -> None:
    with pytest.raises(ValueError, match="mlp architecture_version"):
        build_torch_model(
            TorchModelSpec(
                name="mlp",
                hidden_dim=4,
                architecture_version=2,
            ),
            history=5,
            horizon=3,
            feature_count=2,
            covariate_count=1,
        )
