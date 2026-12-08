"""Query-wise catalog ranking metrics and paired bootstrap tests."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .utility import catalog_order


METRICS = ("AP", "NDCG@10", "Recall@100", "MRR", "Hit@10")


def query_metrics(
    scores: np.ndarray,
    positives: Sequence[Sequence[int]],
    source_ids: Sequence[str] | None = None,
    *,
    target_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute per-query catalog ranking metrics with deterministic tie breaking."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or len(positives) != len(scores):
        raise ValueError("Score matrix rows must match query count")
    if source_ids is not None:
        ids = [str(x) for x in source_ids]
    else:
        ids = [str(i) for i in range(len(scores))]
    if len(ids) != len(scores) or len(set(ids)) != len(ids):
        raise ValueError("Query IDs must be unique and match score rows")
    rows = []
    for row, positive_values in enumerate(positives):
        positive = np.unique(np.asarray(positive_values, dtype=np.int64))
        if not len(positive) or np.any((positive < 0) | (positive >= scores.shape[1])):
            raise ValueError("Each query requires valid catalog positive indices")
        order = catalog_order(scores[row], target_ids)
        hits = np.isin(order, positive)
        ranks = np.flatnonzero(hits) + 1
        discounts = 1.0 / np.log2(ranks + 1.0)
        ideal = np.sum(1.0 / np.log2(np.arange(1, min(10, len(positive)) + 1) + 1.0))
        dcg10 = float(discounts[ranks <= 10].sum())
        rows.append(
            {
                "source_id": ids[row],
                "n_positive": int(len(positive)),
                "AP": float(np.mean(np.arange(1, len(ranks) + 1) / ranks)),
                "NDCG@10": float(dcg10 / ideal) if ideal else np.nan,
                "Recall@100": float(np.mean(ranks <= 100)),
                "MRR": float(1.0 / ranks[0]),
                "Hit@10": float(ranks[0] <= 10),
                "first_positive_rank": int(ranks[0]),
            }
        )
    return pd.DataFrame(rows)


def paired_bootstrap(
    candidate: np.ndarray,
    baseline: np.ndarray,
    *,
    seed: int = 42,
    n_resamples: int = 10_000,
) -> dict:
    """Paired query-level percentile bootstrap confidence interval."""
    difference = np.asarray(candidate, float) - np.asarray(baseline, float)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, 250):
        stop = min(start + 250, n_resamples)
        index = rng.integers(0, len(difference), size=(stop - start, len(difference)))
        boot[start:stop] = difference[index].mean(axis=1)
    lower, upper = np.quantile(boot, [0.025, 0.975])
    return {
        "n_sources": int(len(difference)),
        "mean_difference": float(difference.mean()),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "positive_fraction": float(np.mean(difference > 0)),
        "n_resamples": int(n_resamples),
    }
