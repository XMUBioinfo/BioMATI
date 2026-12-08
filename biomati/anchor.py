"""Frozen dual-encoder reference model used as BioMATI's baseline scorer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


SOURCE_DIM = 768
TARGET_DIM = 1280
HIDDEN_DIM = 512
EMBED_DIM = 256
TAU = 0.07


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int = EMBED_DIM,
        layer_norm: bool = False,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(input_dim, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, output_dim),
        ]
        if layer_norm:
            layers.append(nn.LayerNorm(output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class SequenceOnlyDEXML(nn.Module):
    """Dual-encoder reference fitted per estimator prior to address training."""

    def __init__(self) -> None:
        super().__init__()
        self.query = MLP(SOURCE_DIM, layer_norm=False)
        self.protein = MLP(TARGET_DIM, layer_norm=True)
        self.sequence_out = nn.Linear(EMBED_DIM, EMBED_DIM)

    def query_vector(self, source_features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.query(source_features), dim=-1)

    def target_vector(self, target_features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.sequence_out(self.protein(target_features)), dim=-1)

    def scores(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor,
    ) -> torch.Tensor:
        q = self.query_vector(source_features)
        k = self.target_vector(target_features)
        return q @ k.T / TAU
