"""BioMATI global and local multi-address model.

The global address is a differentiable full-catalog content index.  A second
address is learned from attachment-closed BRICS fragments encoded by
frozen MolFormer and from frozen coarse/fine ESM2 sequence regions.  Every
protein contributes equal total transport mass at each scale, so protein
length cannot create additional address capacity.  All targets are scored
softly; the local address is never used as a candidate filter.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .global_index import (
    CatalogAlignedTargetIndex,
    cross_position_independence,
    gumbel_scale,
    reconstruction_loss,
    sample_gumbel,
    sourcewise_zscore,
    straight_through_one_hot,
)


# Frozen MolFormer vectors represent the molecule and each BRICS fragment.
SOURCE_TOKEN_DIM = 768
SOURCE_PHYS_DIM = 10
TARGET_REGION_DIM = 128
TARGET_PHYS_DIM = 11
TARGET_COARSE_REGIONS = 8
TARGET_REGIONS = 32
LOCAL_HIDDEN = 256
LOCAL_DIM = 128
LOCAL_SCALES = 2
LOCAL_POSITIONS = 2
LOCAL_CODES = 32
LOCAL_SINKHORN_ITERATIONS = 8
LOCAL_SINKHORN_TEMPERATURE = 0.7
LOCAL_AGGREGATION_TEMPERATURE = 0.25
LOCAL_TARGET_CHUNK = 96
MAXIMUM_LOCAL_SCALE = 1.0
INITIAL_LOCAL_SCALE = 0.25


def inverse_sigmoid(value: float) -> float:
    value = min(max(float(value), 1e-6), 1.0 - 1e-6)
    return math.log(value / (1.0 - value))


def target_equal_transport(
    logits: torch.Tensor,
    row_mass: torch.Tensor,
    *,
    iterations: int = LOCAL_SINKHORN_ITERATIONS,
    temperature: float = LOCAL_SINKHORN_TEMPERATURE,
) -> torch.Tensor:
    """Row-stochastic assignments with target-equal, uniform code marginals.

    ``row_mass`` is one divided by the number of valid regions of that protein.
    It therefore sums to one within every protein before the valid rows from
    all proteins are concatenated.
    """

    if logits.ndim != 2 or row_mass.shape != (logits.shape[0],):
        raise ValueError("Local transport logit/mass mismatch")
    if not bool((row_mass > 0).all()):
        raise ValueError("Local transport requires positive row mass")
    n_codes = logits.shape[1]
    log_q = logits.float() / float(temperature)
    log_q = log_q - log_q.max()
    log_row_mass = row_mass.float().log()
    total_mass = row_mass.float().sum()
    log_column_mass = (total_mass / float(n_codes)).log()
    for _ in range(int(iterations)):
        log_q = (
            log_q
            - torch.logsumexp(log_q, dim=1, keepdim=True)
            + log_row_mass[:, None]
        )
        log_q = (
            log_q
            - torch.logsumexp(log_q, dim=0, keepdim=True)
            + log_column_mass
        )
    # Finish with an exact row normalization because the forward object is a
    # categorical address distribution.
    log_probability = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
    probability = log_probability.exp()
    if not torch.isfinite(probability).all():
        raise RuntimeError("Non-finite target-equal local transport")
    return probability


def target_equal_position_independence(
    assignments: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    """Penalize duplicate local positions without overweighting long proteins."""

    if assignments.ndim != 4:
        raise ValueError("Expected target by region by position by code")
    if target_mask.shape != assignments.shape[:2]:
        raise ValueError("Local independence mask mismatch")
    valid = target_mask.bool()
    counts = valid.sum(dim=1).clamp_min(1).float()
    weights = (valid.float() / counts[:, None])[valid]
    rows = assignments[valid]
    expected = 1.0 / float(assignments.shape[-1] ** 2)
    losses = []
    for left in range(assignments.shape[2]):
        for right in range(left + 1, assignments.shape[2]):
            joint = torch.einsum(
                "n,nc,nd->cd", weights, rows[:, left], rows[:, right]
            ) / weights.sum()
            losses.append(
                (joint - expected).square().mean()
                * assignments.shape[-1]
                * assignments.shape[-1]
            )
    if not losses:
        return assignments.sum() * 0.0
    return torch.stack(losses).mean()


class BiologicalMultiAddressTargetIndex(CatalogAlignedTargetIndex):
    """Global exact target address plus fragment-to-region biological address."""

    def __init__(self) -> None:
        super().__init__()
        self.source_whole = nn.Sequential(
            nn.LayerNorm(SOURCE_TOKEN_DIM),
            nn.Linear(SOURCE_TOKEN_DIM, LOCAL_HIDDEN),
            nn.GELU(),
            nn.Linear(LOCAL_HIDDEN, LOCAL_DIM),
        )
        self.source_fragment = nn.Sequential(
            nn.LayerNorm(SOURCE_TOKEN_DIM),
            nn.Linear(SOURCE_TOKEN_DIM, LOCAL_HIDDEN),
            nn.GELU(),
            nn.Linear(LOCAL_HIDDEN, LOCAL_DIM),
        )
        self.source_phys = nn.Sequential(
            nn.LayerNorm(SOURCE_PHYS_DIM),
            nn.Linear(SOURCE_PHYS_DIM, LOCAL_DIM),
        )
        self.fragment_context_gate = nn.Linear(3 * LOCAL_DIM, LOCAL_DIM)
        self.fragment_query = nn.ModuleList(
            [
                nn.Linear(LOCAL_DIM, LOCAL_POSITIONS * LOCAL_CODES)
                for _ in range(LOCAL_SCALES)
            ]
        )

        self.target_region = nn.Sequential(
            nn.LayerNorm(TARGET_REGION_DIM),
            nn.Linear(TARGET_REGION_DIM, LOCAL_HIDDEN),
            nn.GELU(),
            nn.Linear(LOCAL_HIDDEN, LOCAL_DIM),
        )
        self.target_region_phys = nn.Sequential(
            nn.LayerNorm(TARGET_PHYS_DIM),
            nn.Linear(TARGET_PHYS_DIM, LOCAL_DIM),
        )
        self.target_local_prefix = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Linear(LOCAL_DIM, LOCAL_CODES)
                        for _ in range(LOCAL_POSITIONS)
                    ]
                )
                for _ in range(LOCAL_SCALES)
            ]
        )
        self.local_semantic_codebook = nn.Parameter(
            torch.empty(
                LOCAL_SCALES,
                LOCAL_POSITIONS,
                LOCAL_CODES,
                TARGET_REGION_DIM,
            )
        )
        self.local_phys_codebook = nn.Parameter(
            torch.empty(
                LOCAL_SCALES,
                LOCAL_POSITIONS,
                LOCAL_CODES,
                TARGET_PHYS_DIM,
            )
        )
        nn.init.normal_(self.local_semantic_codebook, mean=0.0, std=0.02)
        nn.init.normal_(self.local_phys_codebook, mean=0.0, std=0.02)
        self.local_scale_raw = nn.Parameter(
            torch.tensor(
                inverse_sigmoid(INITIAL_LOCAL_SCALE / MAXIMUM_LOCAL_SCALE),
                dtype=torch.float32,
            )
        )

    def local_scale(self) -> torch.Tensor:
        return MAXIMUM_LOCAL_SCALE * torch.sigmoid(self.local_scale_raw)

    def encode_fragment_queries(
        self,
        source_tokens: torch.Tensor,
        source_mask: torch.Tensor,
        source_physchem: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if source_tokens.shape[:2] != source_mask.shape:
            raise ValueError("Source token/mask mismatch")
        if source_physchem.shape[:2] != source_mask.shape:
            raise ValueError("Source physicochemical/mask mismatch")
        if source_tokens.shape[1] < 2 or not bool(source_mask[:, 0].all()):
            raise ValueError("Whole molecule plus BRICS fragments are required")
        fragment_mask = source_mask[:, 1:].bool()
        if not bool(fragment_mask.any(dim=1).all()):
            raise ValueError("Every source requires a BRICS fragment")
        whole = self.source_whole(source_tokens[:, 0].float())
        whole = whole + self.source_phys(source_physchem[:, 0].float())
        fragment = self.source_fragment(source_tokens[:, 1:].float())
        fragment = fragment + self.source_phys(source_physchem[:, 1:].float())
        expanded = whole[:, None, :].expand_as(fragment)
        gate = torch.sigmoid(
            self.fragment_context_gate(
                torch.cat((fragment, expanded, fragment * expanded), dim=-1)
            )
        )
        contextual = F.layer_norm(fragment + gate * expanded, (LOCAL_DIM,))
        contextual = contextual * fragment_mask[..., None].to(contextual.dtype)
        rows = []
        for projection in self.fragment_query:
            logits = projection(contextual).view(
                contextual.shape[0],
                contextual.shape[1],
                LOCAL_POSITIONS,
                LOCAL_CODES,
            )
            rows.append(F.log_softmax(logits.float(), dim=-1))
        return torch.stack(rows, dim=2), fragment_mask, gate

    def local_target_assignments(
        self,
        target_tokens: torch.Tensor,
        target_mask: torch.Tensor,
        target_physchem: torch.Tensor,
        *,
        step: int,
        total_steps: int,
        training_noise: bool,
        generator: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        if target_tokens.shape[:2] != target_mask.shape:
            raise ValueError("Target token/mask mismatch")
        if target_physchem.shape[:2] != target_mask.shape:
            raise ValueError("Target physicochemical/mask mismatch")
        encoded = self.target_region(target_tokens.float())
        encoded = encoded + self.target_region_phys(target_physchem.float())
        encoded = F.layer_norm(encoded, (LOCAL_DIM,))
        soft_scales = []
        hard_scales = []
        semantic_reconstruction = []
        phys_reconstruction = []
        noise_scale = gumbel_scale(step, total_steps) if training_noise else 0.0
        scale_bounds = (
            (0, TARGET_COARSE_REGIONS),
            (TARGET_COARSE_REGIONS, TARGET_REGIONS),
        )
        for scale, (start, stop) in enumerate(scale_bounds):
            local_mask = target_mask[:, start:stop].bool()
            if not bool(local_mask.any(dim=1).all()):
                raise RuntimeError("Every target needs a region at each scale")
            local = encoded[:, start:stop]
            counts = local_mask.sum(dim=1).clamp_min(1).float()
            row_mass_full = local_mask.float() / counts[:, None]
            soft_positions = []
            hard_positions = []
            for projection in self.target_local_prefix[scale]:
                logits = projection(local)
                valid_logits = logits[local_mask]
                if noise_scale > 0.0:
                    valid_logits = valid_logits + float(noise_scale) * sample_gumbel(
                        valid_logits.shape,
                        device=valid_logits.device,
                        dtype=valid_logits.dtype,
                        generator=generator,
                    )
                probability = target_equal_transport(
                    valid_logits, row_mass_full[local_mask]
                )
                soft = logits.new_zeros(
                    logits.shape[0], logits.shape[1], LOCAL_CODES
                )
                soft[local_mask] = probability
                hard = logits.new_zeros(
                    logits.shape[0], logits.shape[1], LOCAL_CODES
                )
                hard[local_mask] = straight_through_one_hot(probability)
                soft_positions.append(soft)
                hard_positions.append(hard)
            soft_scale = torch.stack(soft_positions, dim=2)
            hard_scale = torch.stack(hard_positions, dim=2)
            soft_scales.append(soft_scale)
            hard_scales.append(hard_scale)
            semantic_reconstruction.append(
                torch.einsum(
                    "trpc,pcd->trd",
                    hard_scale,
                    self.local_semantic_codebook[scale].float(),
                )
                / float(LOCAL_POSITIONS)
            )
            phys_reconstruction.append(
                torch.einsum(
                    "trpc,pcd->trd",
                    hard_scale,
                    self.local_phys_codebook[scale].float(),
                )
                / float(LOCAL_POSITIONS)
            )
        return {
            "encoded": encoded,
            "soft_coarse": soft_scales[0],
            "soft_fine": soft_scales[1],
            "hard_coarse": hard_scales[0],
            "hard_fine": hard_scales[1],
            "semantic_reconstruction_coarse": semantic_reconstruction[0],
            "semantic_reconstruction_fine": semantic_reconstruction[1],
            "phys_reconstruction_coarse": phys_reconstruction[0],
            "phys_reconstruction_fine": phys_reconstruction[1],
        }

    @staticmethod
    def _masked_logmeanexp(
        values: torch.Tensor,
        mask: torch.Tensor,
        *,
        dim: int,
    ) -> torch.Tensor:
        expanded = mask
        while expanded.ndim < values.ndim:
            expanded = expanded.unsqueeze(0)
        expanded = expanded.expand_as(values)
        scaled = (
            values / float(LOCAL_AGGREGATION_TEMPERATURE)
        ).masked_fill(~expanded, torch.finfo(values.dtype).min)
        count = mask.sum(dim=dim).clamp_min(1).to(values.dtype)
        while count.ndim < values.ndim - 1:
            count = count.unsqueeze(0)
        return float(LOCAL_AGGREGATION_TEMPERATURE) * (
            torch.logsumexp(scaled, dim=dim) - torch.log(count)
        )

    def local_address_scores(
        self,
        query_log_probability: torch.Tensor,
        fragment_mask: torch.Tensor,
        assignments: dict[str, torch.Tensor],
        target_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score all targets; no local address is used as a hard filter."""

        scale_rows = []
        bounds = (
            (0, TARGET_COARSE_REGIONS, "hard_coarse"),
            (TARGET_COARSE_REGIONS, TARGET_REGIONS, "hard_fine"),
        )
        for scale, (region_start, region_stop, assignment_key) in enumerate(bounds):
            assignment = assignments[assignment_key]
            local_mask = target_mask[:, region_start:region_stop].bool()
            target_rows = []
            for left in range(0, len(assignment), LOCAL_TARGET_CHUNK):
                right = min(left + LOCAL_TARGET_CHUNK, len(assignment))
                # batch x target x fragment x region x position
                matched = torch.einsum(
                    "bfpc,trpc->btfrp",
                    query_log_probability[:, :, scale],
                    assignment[left:right],
                )
                matched = matched.sum(dim=-1) / math.sqrt(
                    float(LOCAL_POSITIONS)
                )
                region_valid = (
                    fragment_mask[:, None, :, None]
                    & local_mask[left:right][None, :, None, :]
                )
                region_scaled = (
                    matched / float(LOCAL_AGGREGATION_TEMPERATURE)
                ).masked_fill(~region_valid, torch.finfo(matched.dtype).min)
                region_count = (
                    local_mask[left:right].sum(dim=1).clamp_min(1).float()
                )
                fragment_score = float(LOCAL_AGGREGATION_TEMPERATURE) * (
                    torch.logsumexp(region_scaled, dim=-1)
                    - torch.log(region_count)[None, :, None]
                )
                fragment_scaled = (
                    fragment_score / float(LOCAL_AGGREGATION_TEMPERATURE)
                ).masked_fill(
                    ~fragment_mask[:, None, :],
                    torch.finfo(fragment_score.dtype).min,
                )
                fragment_count = fragment_mask.sum(dim=1).clamp_min(1).float()
                target_rows.append(
                    float(LOCAL_AGGREGATION_TEMPERATURE)
                    * (
                        torch.logsumexp(fragment_scaled, dim=-1)
                        - torch.log(fragment_count)[:, None]
                    )
                )
            scale_rows.append(torch.cat(target_rows, dim=1))
        coarse, fine = scale_rows
        return 0.5 * (coarse + fine), coarse, fine

    def address_scores(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor,
        source_tokens: torch.Tensor,
        source_mask: torch.Tensor,
        source_physchem: torch.Tensor,
        target_tokens: torch.Tensor,
        target_mask: torch.Tensor,
        target_physchem: torch.Tensor,
        *,
        step: int,
        total_steps: int,
        training_noise: bool,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        global_address = super().address_scores(
            source_features,
            target_features,
            step=step,
            total_steps=total_steps,
            training_noise=training_noise,
            generator=generator,
        )
        query, fragment_mask, fragment_gate = self.encode_fragment_queries(
            source_tokens, source_mask, source_physchem
        )
        local_assignment = self.local_target_assignments(
            target_tokens,
            target_mask,
            target_physchem,
            step=step,
            total_steps=total_steps,
            training_noise=training_noise,
            generator=generator,
        )
        local, local_coarse, local_fine = self.local_address_scores(
            query, fragment_mask, local_assignment, target_mask
        )
        local_z = sourcewise_zscore(local)
        scale = self.local_scale()
        combined = (
            global_address["index"] + scale * local_z
        ) / torch.sqrt(1.0 + scale.square())
        return {
            "prefix": global_address["prefix"],
            "leaf": global_address["leaf"],
            "global_index": global_address["index"],
            "soft_assignments": global_address["soft_assignments"],
            "hard_assignments": global_address["hard_assignments"],
            "reconstruction": global_address["reconstruction"],
            "normalized_target": global_address["normalized_target"],
            "local": local,
            "local_coarse": local_coarse,
            "local_fine": local_fine,
            "local_z": local_z,
            "index": combined,
            "query_log_probability": query,
            "fragment_mask": fragment_mask,
            "fragment_gate": fragment_gate,
            **local_assignment,
            "local_scale": scale,
        }

    def forward(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor,
        source_tokens: torch.Tensor,
        source_mask: torch.Tensor,
        source_physchem: torch.Tensor,
        target_tokens: torch.Tensor,
        target_mask: torch.Tensor,
        target_physchem: torch.Tensor,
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
            source_tokens,
            source_mask,
            source_physchem,
            target_tokens,
            target_mask,
            target_physchem,
            step=step,
            total_steps=total_steps,
            training_noise=training_noise,
            generator=generator,
        )
        reference = sourcewise_zscore(frozen_reference_scores.detach())
        scale = self.residual_scale()
        semantic = reference + scale * address["index"]
        semantic_global_only = reference + scale * address["global_index"]
        return {
            **address,
            "reference": reference,
            "semantic": semantic,
            "semantic_global_only": semantic_global_only,
            "residual_scale": scale,
        }


BioMATI = BiologicalMultiAddressTargetIndex


def local_reconstruction_losses(
    payload: dict[str, torch.Tensor],
    target_tokens: torch.Tensor,
    target_physchem: torch.Tensor,
    target_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    semantic_losses = []
    phys_losses = []
    bounds = (
        (
            0,
            TARGET_COARSE_REGIONS,
            "semantic_reconstruction_coarse",
            "phys_reconstruction_coarse",
        ),
        (
            TARGET_COARSE_REGIONS,
            TARGET_REGIONS,
            "semantic_reconstruction_fine",
            "phys_reconstruction_fine",
        ),
    )
    for start, stop, semantic_key, phys_key in bounds:
        mask = target_mask[:, start:stop].bool()
        predicted = F.normalize(payload[semantic_key][mask].float(), dim=-1)
        observed = F.normalize(
            target_tokens[:, start:stop][mask].float().detach(), dim=-1
        )
        semantic_losses.append(
            (1.0 - (predicted * observed).sum(dim=-1)).mean()
        )
        phys_losses.append(
            F.mse_loss(
                payload[phys_key][mask].float(),
                target_physchem[:, start:stop][mask].float().detach(),
            )
        )
    return torch.stack(semantic_losses).mean(), torch.stack(phys_losses).mean()


def local_independence_loss(
    payload: dict[str, torch.Tensor], target_mask: torch.Tensor
) -> torch.Tensor:
    coarse = target_equal_position_independence(
        payload["soft_coarse"], target_mask[:, :TARGET_COARSE_REGIONS]
    )
    fine = target_equal_position_independence(
        payload["soft_fine"], target_mask[:, TARGET_COARSE_REGIONS:]
    )
    return 0.5 * (coarse + fine)


def global_auxiliary_losses(
    payload: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        reconstruction_loss(
            payload["reconstruction"], payload["normalized_target"]
        ),
        cross_position_independence(payload["soft_assignments"]),
    )
