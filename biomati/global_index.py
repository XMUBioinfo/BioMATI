"""Differentiable full-catalog content address used by BioMATI."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


SOURCE_DIM = 768
TARGET_DIM = 1280
HIDDEN_DIM = 512
LEAF_DIM = 256
N_POSITIONS = 4
N_CODES = 32
SINKHORN_ITERATIONS = 8
SINKHORN_TEMPERATURE = 0.7
INITIAL_RESIDUAL_SCALE = 0.25
MAXIMUM_RESIDUAL_SCALE = 1.0
INITIAL_GUMBEL_SCALE = 0.5
GUMBEL_DECAY_FRACTION = 0.7


def inverse_sigmoid(value: float) -> float:
    value = min(max(float(value), 1e-6), 1.0 - 1e-6)
    return math.log(value / (1.0 - value))


def sourcewise_zscore(values: torch.Tensor) -> torch.Tensor:
    centered = values.float() - values.float().mean(dim=1, keepdim=True)
    scale = centered.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
    return centered / scale


def gumbel_scale(step: int, total_steps: int) -> float:
    stop = max(int(round(float(total_steps) * GUMBEL_DECAY_FRACTION)), 1)
    progress = min(max((int(step) - 1) / float(stop), 0.0), 1.0)
    return INITIAL_GUMBEL_SCALE * 0.5 * (1.0 + math.cos(math.pi * progress))


def sample_gumbel(
    shape: torch.Size,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> torch.Tensor:
    uniform = torch.rand(shape, device=device, dtype=dtype, generator=generator)
    uniform = uniform.clamp_(1e-6, 1.0 - 1e-6)
    return -torch.log(-torch.log(uniform))


def balanced_transport(
    logits: torch.Tensor,
    *,
    iterations: int = SINKHORN_ITERATIONS,
    temperature: float = SINKHORN_TEMPERATURE,
) -> torch.Tensor:
    """Differentiable row-stochastic assignments with uniform code marginals."""

    if logits.ndim != 2:
        raise ValueError("Transport logits must be target by code")
    n_targets, n_codes = logits.shape
    log_q = logits.float() / float(temperature)
    log_q = log_q - log_q.max()
    target_column_mass = math.log(float(n_targets) / float(n_codes))
    for _ in range(int(iterations)):
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
        log_q = (
            log_q
            - torch.logsumexp(log_q, dim=0, keepdim=True)
            + target_column_mass
        )
    log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
    result = log_q.exp()
    if not torch.isfinite(result).all():
        raise RuntimeError("Non-finite differentiable target transport")
    return result


def straight_through_one_hot(probability: torch.Tensor) -> torch.Tensor:
    index = probability.argmax(dim=-1, keepdim=True)
    hard = torch.zeros_like(probability).scatter_(-1, index, 1.0)
    return hard - probability.detach() + probability


def cross_position_independence(assignments: torch.Tensor) -> torch.Tensor:
    """Penalize duplicate information between balanced prefix positions."""

    if assignments.ndim != 3:
        raise ValueError("Assignments must be target by position by code")
    n_targets, n_positions, n_codes = assignments.shape
    losses = []
    expected = 1.0 / float(n_codes * n_codes)
    for left in range(n_positions):
        for right in range(left + 1, n_positions):
            joint = assignments[:, left].T @ assignments[:, right]
            joint = joint / float(n_targets)
            losses.append((joint - expected).square().mean() * n_codes * n_codes)
    if not losses:
        return assignments.new_zeros(())
    return torch.stack(losses).mean()


class CatalogAlignedTargetIndex(nn.Module):
    """Content-insertable discrete prefix plus exact continuous target leaf."""

    def __init__(self) -> None:
        super().__init__()
        self.source_trunk = nn.Sequential(
            nn.LayerNorm(SOURCE_DIM),
            nn.Linear(SOURCE_DIM, HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.query_prefix = nn.Linear(HIDDEN_DIM, N_POSITIONS * N_CODES)
        self.query_leaf = nn.Linear(HIDDEN_DIM, LEAF_DIM)

        self.target_norm = nn.LayerNorm(TARGET_DIM)
        self.target_prefix = nn.ModuleList(
            [nn.Linear(TARGET_DIM, N_CODES) for _ in range(N_POSITIONS)]
        )
        self.target_leaf = nn.Sequential(
            nn.Linear(TARGET_DIM, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, LEAF_DIM),
        )
        self.reconstruction_codebook = nn.Parameter(
            torch.empty(N_POSITIONS, N_CODES, TARGET_DIM)
        )
        nn.init.normal_(self.reconstruction_codebook, mean=0.0, std=0.02)
        self.residual_scale_raw = nn.Parameter(
            torch.tensor(
                inverse_sigmoid(INITIAL_RESIDUAL_SCALE / MAXIMUM_RESIDUAL_SCALE),
                dtype=torch.float32,
            )
        )

    def residual_scale(self) -> torch.Tensor:
        return MAXIMUM_RESIDUAL_SCALE * torch.sigmoid(self.residual_scale_raw)

    def target_assignments(
        self,
        target_features: torch.Tensor,
        *,
        step: int,
        total_steps: int,
        training_noise: bool,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target = self.target_norm(target_features.float())
        soft_rows = []
        hard_rows = []
        noise_scale = (
            gumbel_scale(step, total_steps) if training_noise else 0.0
        )
        for projection in self.target_prefix:
            logits = projection(target)
            if noise_scale > 0.0:
                logits = logits + float(noise_scale) * sample_gumbel(
                    logits.shape,
                    device=logits.device,
                    dtype=logits.dtype,
                    generator=generator,
                )
            probability = balanced_transport(logits)
            soft_rows.append(probability)
            hard_rows.append(straight_through_one_hot(probability))
        soft = torch.stack(soft_rows, dim=1)
        hard = torch.stack(hard_rows, dim=1)
        return soft, hard, target

    def address_scores(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor,
        *,
        step: int,
        total_steps: int,
        training_noise: bool,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        source = self.source_trunk(source_features.float())
        query_prefix = self.query_prefix(source).view(
            -1, N_POSITIONS, N_CODES
        )
        query_log_probability = F.log_softmax(query_prefix.float(), dim=-1)
        query_leaf = F.normalize(self.query_leaf(source).float(), dim=-1)

        soft, hard, normalized_target = self.target_assignments(
            target_features,
            step=step,
            total_steps=total_steps,
            training_noise=training_noise,
            generator=generator,
        )
        prefix = torch.einsum(
            "bpc,tpc->bt", query_log_probability, hard
        ) / math.sqrt(float(N_POSITIONS))
        leaf = F.normalize(self.target_leaf(normalized_target).float(), dim=-1)
        leaf_score = query_leaf @ leaf.T / 0.07
        index = 0.5 * sourcewise_zscore(prefix) + 0.5 * sourcewise_zscore(
            leaf_score
        )
        reconstruction = torch.einsum(
            "tpc,pcd->td", hard, self.reconstruction_codebook.float()
        ) / float(N_POSITIONS)
        return {
            "prefix": prefix,
            "leaf": leaf_score,
            "index": index,
            "soft_assignments": soft,
            "hard_assignments": hard,
            "reconstruction": reconstruction,
            "normalized_target": normalized_target,
        }

    def forward(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor,
        frozen_reference_scores: torch.Tensor,
        *,
        step: int,
        total_steps: int,
        training_noise: bool,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        address = self.address_scores(
            source_features,
            target_features,
            step=step,
            total_steps=total_steps,
            training_noise=training_noise,
            generator=generator,
        )
        reference = sourcewise_zscore(frozen_reference_scores.detach())
        semantic = reference + self.residual_scale() * address["index"]
        return {
            **address,
            "reference": reference,
            "semantic": semantic,
            "residual_scale": self.residual_scale(),
        }


def reconstruction_loss(
    reconstruction: torch.Tensor, normalized_target: torch.Tensor
) -> torch.Tensor:
    predicted = F.normalize(reconstruction.float(), dim=-1)
    target = F.normalize(normalized_target.float().detach(), dim=-1)
    return (1.0 - (predicted * target).sum(dim=-1)).mean()
