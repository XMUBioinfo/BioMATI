"""Vectorized two-sided nearest-neighbour interaction recovery (WkNNIR-v2 rule)."""

from __future__ import annotations

import numpy as np


def _normalized_imbalance(knns: np.ndarray, interaction: np.ndarray) -> np.ndarray:
    """Average neighbours' local label imbalance over observed positives."""
    y = np.asarray(interaction, dtype=np.float64)
    neighbour_y = y[knns]
    imbalance = (knns.shape[1] - neighbour_y.sum(axis=1)) / float(knns.shape[1])
    imbalance[y == 0] = 0.0
    denominator = neighbour_y.sum(axis=1)
    denominator[denominator == 0] = 1.0
    return imbalance[knns].sum(axis=1) / denominator


def _transfer(
    similarity: np.ndarray,
    knns: np.ndarray,
    values: np.ndarray,
    eta: float,
) -> np.ndarray:
    """Transfer neighbour profiles with rank-decay numerator weighting."""
    selected = np.take_along_axis(np.asarray(similarity, dtype=np.float64), knns, axis=1)
    decay = float(eta) ** np.arange(knns.shape[1], dtype=np.float64)
    scores = np.einsum(
        "ik,ikj->ij",
        selected * decay[None, :],
        np.asarray(values, dtype=np.float64)[knns],
        optimize=True,
    )
    denominator = selected.sum(axis=1)
    nonzero = denominator > 0
    scores[nonzero] /= denominator[nonzero, None]
    scores[~nonzero] = 0.0
    return scores


def recover(
    labels: np.ndarray,
    compound_similarity: np.ndarray,
    protein_similarity: np.ndarray,
) -> np.ndarray:
    """Recover training profiles while preserving observed positives."""
    from .support import RANK_DECAY, topk

    y = np.asarray(labels, dtype=np.float64)
    if y.ndim != 2 or not np.isin(y, [0, 1]).all() or not y.any():
        raise ValueError("Expected a nonempty binary training matrix")
    if (
        np.shape(compound_similarity) != (y.shape[0], y.shape[0])
        or np.shape(protein_similarity) != (y.shape[1], y.shape[1])
    ):
        raise ValueError("Similarity/label shape mismatch")
    drug_knns = topk(compound_similarity, exclude_self=True)
    target_knns = topk(protein_similarity, exclude_self=True)
    drug_weights = np.exp(-_normalized_imbalance(drug_knns, y))
    drug = _transfer(compound_similarity, drug_knns, y, RANK_DECAY) * drug_weights
    target_weights = np.exp(-_normalized_imbalance(target_knns, y.T))
    target = (_transfer(protein_similarity, target_knns, y.T, RANK_DECAY) * target_weights).T
    result = np.maximum((drug + target) / 2.0, y).astype(np.float32)
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite recovered profiles")
    return result


def predict(similarity: np.ndarray, recovered: np.ndarray) -> np.ndarray:
    """Score query compounds from recovered training profiles."""
    from .support import RANK_DECAY, topk

    sim = np.asarray(similarity, dtype=np.float64)
    values = np.asarray(recovered, dtype=np.float32)
    if (
        sim.ndim != 2
        or values.ndim != 2
        or sim.shape[1] != len(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Profile score shape/value mismatch")
    result = _transfer(sim, topk(sim), values, RANK_DECAY).astype(np.float32)
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite neighbour predictions")
    return result
