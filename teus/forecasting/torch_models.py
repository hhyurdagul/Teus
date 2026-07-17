from __future__ import annotations

import torch
from torch import nn

from .model_registry import TorchModelSpec


class MLPForecaster(nn.Module):
    def __init__(
        self,
        *,
        history: int,
        horizon: int,
        feature_count: int,
        covariate_count: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        input_dim = history * feature_count + horizon * covariate_count
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, horizon),
        )

    def forward(
        self,
        history_values: torch.Tensor,
        future_covariates: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        del targets, teacher_forcing_ratio
        combined = torch.cat(
            (
                history_values.flatten(start_dim=1),
                future_covariates.flatten(start_dim=1),
            ),
            dim=1,
        )
        return self.net(combined)


class RecurrentForecaster(nn.Module):
    def __init__(
        self,
        *,
        cell: type[nn.GRU] | type[nn.LSTM],
        horizon: int,
        feature_count: int,
        covariate_count: int,
        hidden_dim: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        self.encoder = cell(
            input_size=feature_count,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim + horizon * covariate_count, horizon)

    def forward(
        self,
        history_values: torch.Tensor,
        future_covariates: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        del targets, teacher_forcing_ratio
        encoded, _ = self.encoder(history_values)
        combined = torch.cat(
            (encoded[:, -1, :], future_covariates.flatten(start_dim=1)), dim=1
        )
        return self.head(combined)


class Seq2SeqForecaster(nn.Module):
    def __init__(
        self,
        *,
        horizon: int,
        feature_count: int,
        covariate_count: int,
        hidden_dim: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.encoder = nn.GRU(
            input_size=feature_count,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.decoder = nn.GRU(
            input_size=1 + covariate_count,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        history_values: torch.Tensor,
        future_covariates: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        _, hidden = self.encoder(history_values)
        previous = history_values[:, -1, :1]
        outputs: list[torch.Tensor] = []
        for step in range(self.horizon):
            decoder_input = torch.cat(
                (previous, future_covariates[:, step, :]), dim=1
            ).unsqueeze(1)
            decoder_output, hidden = self.decoder(decoder_input, hidden)
            prediction = self.head(decoder_output[:, -1, :])
            outputs.append(prediction)
            use_teacher = (
                targets is not None
                and teacher_forcing_ratio > 0
                and torch.rand((), device=history_values.device).item()
                < teacher_forcing_ratio
            )
            previous = targets[:, step : step + 1] if use_teacher else prediction
        return torch.cat(outputs, dim=1)


class AdditiveAttention(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.energy = nn.Linear(hidden_dim * 2, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self, decoder_hidden: torch.Tensor, encoder_outputs: torch.Tensor
    ) -> torch.Tensor:
        sequence_length = encoder_outputs.size(1)
        repeated_hidden = decoder_hidden.unsqueeze(1).repeat(1, sequence_length, 1)
        energy = torch.tanh(
            self.energy(torch.cat((repeated_hidden, encoder_outputs), dim=2))
        )
        weights = torch.softmax(self.score(energy).squeeze(2), dim=1)
        return torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)


class AttentionSeq2SeqForecaster(nn.Module):
    def __init__(
        self,
        *,
        horizon: int,
        feature_count: int,
        covariate_count: int,
        hidden_dim: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.encoder = nn.GRU(
            input_size=feature_count,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.attention = AdditiveAttention(hidden_dim)
        self.decoder = nn.GRU(
            input_size=1 + covariate_count + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        history_values: torch.Tensor,
        future_covariates: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        encoder_outputs, hidden = self.encoder(history_values)
        previous = history_values[:, -1, :1]
        outputs: list[torch.Tensor] = []
        for step in range(self.horizon):
            context = self.attention(hidden[-1], encoder_outputs)
            decoder_input = torch.cat(
                (previous, future_covariates[:, step, :], context), dim=1
            ).unsqueeze(1)
            decoder_output, hidden = self.decoder(decoder_input, hidden)
            prediction = self.head(decoder_output[:, -1, :])
            outputs.append(prediction)
            use_teacher = (
                targets is not None
                and teacher_forcing_ratio > 0
                and torch.rand((), device=history_values.device).item()
                < teacher_forcing_ratio
            )
            previous = targets[:, step : step + 1] if use_teacher else prediction
        return torch.cat(outputs, dim=1)


def build_torch_model(
    spec: TorchModelSpec,
    *,
    history: int,
    horizon: int,
    feature_count: int,
    covariate_count: int,
) -> nn.Module:
    """Build a fresh model after run-time tensor dimensions are known."""

    if history < 1 or horizon < 1 or feature_count < 1 or covariate_count < 0:
        raise ValueError(
            "Model dimensions must be positive and covariates non-negative."
        )

    common = {
        "horizon": horizon,
        "feature_count": feature_count,
        "covariate_count": covariate_count,
        "hidden_dim": spec.hidden_dim,
    }
    if spec.name == "mlp":
        return MLPForecaster(history=history, **common)
    if spec.name == "gru":
        return RecurrentForecaster(
            cell=nn.GRU, num_layers=spec.num_layers or 1, **common
        )
    if spec.name == "lstm":
        return RecurrentForecaster(
            cell=nn.LSTM, num_layers=spec.num_layers or 1, **common
        )
    if spec.name == "seq2seq":
        return Seq2SeqForecaster(num_layers=spec.num_layers or 1, **common)
    if spec.name == "attention_seq2seq":
        return AttentionSeq2SeqForecaster(num_layers=spec.num_layers or 1, **common)
    raise KeyError(f"Unsupported Torch model specification: {spec.name!r}.")
