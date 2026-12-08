"""Training schedules, query-balanced losses, score assembly, and ranking."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import numpy as np
import torch


STEPS = 6000
WARMUP_STEPS = 300
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
RELATION_WEIGHT = 0.125


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate(step: int, total_steps: int = STEPS) -> float:
    if step < 1 or step > total_steps:
        raise ValueError("Step outside training schedule")
    if step <= WARMUP_STEPS:
        factor = step / float(WARMUP_STEPS)
    else:
        progress = (step - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1)
        factor = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return LEARNING_RATE * factor


def multiplicity_weighted_catalog_loss(
    scores: torch.Tensor,
    positives: Sequence[Sequence[int]],
) -> torch.Tensor:
    """Query-balanced decoupled softmax with positive-multiplicity weighting."""
    if scores.ndim != 2 or len(positives) != scores.shape[0]:
        raise ValueError("Score/positive batch mismatch")
    losses = []
    for row, values in enumerate(positives):
        raw = np.asarray([int(value) for value in values], dtype=np.int64)
        if raw.size == 0:
            raise ValueError("Every query must have at least one positive target")
        unique, counts = np.unique(raw, return_counts=True)
        positive = torch.as_tensor(unique, dtype=torch.long, device=scores.device)
        weight = torch.as_tensor(counts, dtype=torch.float32, device=scores.device)
        nonpositive = torch.ones(scores.shape[1], dtype=torch.bool, device=scores.device)
        nonpositive[positive] = False
        nonpositive_lse = torch.logsumexp(scores[row, nonpositive].float(), dim=0)
        positive_score = scores[row].index_select(0, positive).float()
        terms = -positive_score + torch.logaddexp(positive_score, nonpositive_lse)
        losses.append((terms * weight).sum() / weight.sum())
    return torch.stack(losses).mean()


def zscore_rows(values: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    centered = values - values.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.square(centered).mean(axis=1, keepdims=True))
    return centered / np.maximum(scale, float(epsilon))


def assemble_component(
    semantic: np.ndarray,
    relation: np.ndarray,
    relation_weight: float = RELATION_WEIGHT,
) -> np.ndarray:
    """Combine row-standardized neural and neighbour scores with fixed weights."""
    alpha = float(relation_weight)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("relation_weight must lie in [0, 1]")
    return (
        (1.0 - alpha) * zscore_rows(semantic)
        + alpha * zscore_rows(relation)
    ).astype(np.float32)


def catalog_order(
    scores: np.ndarray,
    target_ids: Sequence[str] | None = None,
) -> np.ndarray:
    """Sort target indices by descending score, breaking ties by ascending target ID."""
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected finite one-dimensional catalog scores")
    if target_ids is None:
        tie_order = np.arange(len(scores))
    else:
        ids = np.asarray(target_ids, dtype=str)
        if ids.shape != scores.shape or len(np.unique(ids)) != len(ids):
            raise ValueError("Target IDs must be unique and match score columns")
        tie_order = np.argsort(ids, kind="stable")
    return tie_order[np.argsort(-scores[tie_order].astype(np.float64), kind="stable")]
