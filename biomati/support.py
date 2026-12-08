"""Reference training, similarity matrices, and nearest-neighbour helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from .anchor import SequenceOnlyDEXML, TAU
from .utility import LEARNING_RATE, STEPS, WEIGHT_DECAY, learning_rate, set_seed


REFERENCE_SEED = 43
BATCH_SIZE = 32
NEIGHBORS = 5
RANK_DECAY = 0.7


def training_partition(folds: np.ndarray, excluded: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return training and held-out indices when excluding two of five compound folds."""
    folds = np.asarray(folds)
    pair = tuple(sorted(map(int, excluded)))
    if folds.ndim != 1 or set(np.unique(folds)) != set(range(5)):
        raise ValueError("Expected five nonempty compound folds numbered 0 through 4")
    if len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= set(range(5)):
        raise ValueError("Must exclude exactly two distinct fold indices")
    held = np.flatnonzero(np.isin(folds, pair))
    train = np.flatnonzero(~np.isin(folds, pair))
    return train, held


def reference_loss(scores: torch.Tensor, positives: Sequence[Sequence[int]]) -> torch.Tensor:
    """Query-balanced unique-positive decoupled softmax objective."""
    if scores.ndim != 2 or len(positives) != len(scores) or len(scores) == 0:
        raise ValueError("Invalid reference score/positive batch")
    losses = []
    for row, values in enumerate(positives):
        positive = torch.tensor(
            sorted(set(map(int, values))),
            dtype=torch.long,
            device=scores.device,
        )
        if not len(positive) or bool(((positive < 0) | (positive >= scores.shape[1])).any()):
            raise ValueError("Every reference query needs valid positive target indices")
        mask = torch.ones(scores.shape[1], dtype=torch.bool, device=scores.device)
        mask[positive] = False
        nonpositive_lse = torch.logsumexp(scores[row, mask].float(), dim=0)
        positive_scores = scores[row].index_select(0, positive).float()
        losses.append((-positive_scores + torch.logaddexp(positive_scores, nonpositive_lse)).mean())
    return torch.stack(losses).mean()


def train_reference(
    source_features: np.ndarray,
    target_features: np.ndarray,
    training_positives: Sequence[Sequence[int]],
    *,
    device: str = "cpu",
    steps: int = STEPS,
    seed: int = REFERENCE_SEED,
    progress=None,
):
    """Train the dual-encoder reference model on a training split."""
    source = np.asarray(source_features, dtype=np.float32)
    target = np.asarray(target_features, dtype=np.float32)
    if (
        source.ndim != 2
        or source.shape[1] != 768
        or target.ndim != 2
        or target.shape[1] != 1280
    ):
        raise ValueError("Expected frozen 768-D compound and 1280-D target features")
    if len(source) != len(training_positives) or not len(source) or not len(target):
        raise ValueError("Training compound and positive list lengths disagree")
    if not np.isfinite(source).all() or not np.isfinite(target).all() or steps < 1:
        raise ValueError("Invalid reference input or step count")
    for values in training_positives:
        if not values or any(int(j) < 0 or int(j) >= len(target) for j in values):
            raise ValueError("Invalid training positive target index")

    set_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = torch.device(device)
    src = torch.from_numpy(source).to(dev)
    tgt = torch.from_numpy(target).to(dev)
    model = SequenceOnlyDEXML().to(dev)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    rng = np.random.default_rng(seed)
    positions = np.arange(len(source), dtype=np.int64)
    order, cursor = rng.permutation(positions), 0
    trace = []
    for step in range(1, steps + 1):
        if cursor + BATCH_SIZE > len(order):
            order, cursor = rng.permutation(positions), 0
        batch = order[cursor : cursor + BATCH_SIZE]
        cursor += BATCH_SIZE
        index = torch.from_numpy(batch).long().to(dev)
        optimizer.zero_grad(set_to_none=True)
        scores = model.scores(src.index_select(0, index), tgt)
        loss = reference_loss(scores, [training_positives[int(i)] for i in batch])
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite reference loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).detach().cpu())
        if not math.isfinite(norm):
            raise RuntimeError("Non-finite reference gradient")
        rate = learning_rate(step, steps)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.step()
        if step == 1 or step == steps or step % 100 == 0:
            row = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "grad_norm_pre_clip": norm,
                "learning_rate": rate,
            }
            trace.append(row)
            if progress is not None:
                progress(row)
    return model, trace


def score_reference(
    model: SequenceOnlyDEXML,
    source_features: np.ndarray,
    target_features: np.ndarray,
    *,
    device: str = "cpu",
    batch_size: int = 256,
) -> np.ndarray:
    """Compute reference catalog scores for all source queries."""
    model.eval()
    dev = torch.device(device)
    rows = []
    if batch_size < 1 or len(source_features) == 0:
        raise ValueError("Expected nonempty queries and a positive scoring batch size")
    with torch.no_grad():
        target = torch.from_numpy(np.asarray(target_features, dtype=np.float32)).to(dev)
        target_vectors = model.target_vector(target)
        for start in range(0, len(source_features), batch_size):
            batch_np = np.asarray(source_features[start : start + batch_size], dtype=np.float32)
            source = torch.from_numpy(batch_np).to(dev)
            rows.append((model.query_vector(source) @ target_vectors.T / TAU).float().cpu().numpy())
    result = np.concatenate(rows).astype(np.float32)
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite reference scores")
    return result


def fingerprints(smiles: Sequence[str]) -> list:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=2048,
        includeChirality=False,
    )
    result = []
    for text in smiles:
        molecule = Chem.MolFromSmiles(str(text))
        if molecule is None:
            raise ValueError(f"Invalid molecular SMILES: {text!r}")
        result.append(generator.GetFingerprint(molecule))
    return result


def tanimoto_matrix(queries: Sequence, references: Sequence) -> np.ndarray:
    from rdkit import DataStructs

    result = np.empty((len(queries), len(references)), dtype=np.float64)
    for i, fp in enumerate(queries):
        result[i] = DataStructs.BulkTanimotoSimilarity(fp, references)
    return result


def target_similarity(target_features: np.ndarray) -> np.ndarray:
    values = np.array(target_features, dtype=np.float64, copy=True)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid target features")
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("Zero target feature norm")
    values /= norm
    return np.clip(values @ values.T, 0.0, 1.0)


def topk(
    similarity: np.ndarray,
    k: int = NEIGHBORS,
    *,
    exclude_self: bool = False,
) -> np.ndarray:
    values = np.asarray(similarity, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite similarity matrix")
    if k < 1 or k > values.shape[1] - int(exclude_self):
        raise ValueError(f"Requested top-{k} exceeds available candidates")
    if exclude_self and values.shape[0] != values.shape[1]:
        raise ValueError("Self exclusion requires a square similarity matrix")
    result = np.empty((len(values), k), dtype=np.int64)
    columns = np.arange(values.shape[1], dtype=np.int64)
    for i, row in enumerate(values):
        row = row.copy()
        if exclude_self:
            row[i] = -np.inf
        result[i] = np.lexsort((columns, -row))[:k]
    return result


def recover_training_interactions(
    training_labels: np.ndarray,
    compound_similarity: np.ndarray,
    protein_similarity: np.ndarray,
) -> np.ndarray:
    from .neighbors import recover

    return recover(training_labels, compound_similarity, protein_similarity)


def predict_profile(
    query_to_training_similarity: np.ndarray,
    recovered_values: np.ndarray,
) -> np.ndarray:
    from .neighbors import predict

    return predict(query_to_training_similarity, recovered_values)
