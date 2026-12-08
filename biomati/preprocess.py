"""Label-free input transformations used by native BioMATI.

This module contains no encoder weights and never reads interaction outcomes.
Callers supply frozen MolFormer embeddings for the returned whole/fragment
SMILES and frozen per-residue ESM2 states for sequence-region pooling.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import BRICS, ChemicalFeatures


MAX_FRAGMENTS = 16
COARSE_REGIONS = 8
FINE_REGIONS = 24
ESM2_RESIDUE_DIM = 1280
TARGET_REGION_DIM = 128


def brics_partition(
    molecule: Chem.Mol, maximum: int = MAX_FRAGMENTS
) -> tuple[list[list[int]], int]:
    """Deterministic atom-covering BRICS partition with bounded merging."""

    cut_bonds = []
    for (left, right), _ in BRICS.FindBRICSBonds(molecule):
        bond = molecule.GetBondBetweenAtoms(int(left), int(right))
        if bond is None:
            raise RuntimeError("BRICS returned a missing bond")
        cut_bonds.append(int(bond.GetIdx()))
    if cut_bonds:
        fragmented = Chem.FragmentOnBonds(
            molecule, sorted(set(cut_bonds)), addDummies=False
        )
        fragments = [
            set(map(int, values))
            for values in Chem.GetMolFrags(
                fragmented, asMols=False, sanitizeFrags=False
            )
        ]
    else:
        fragments = [set(range(molecule.GetNumAtoms()))]
    original = len(fragments)
    if not fragments or set().union(*fragments) != set(
        range(molecule.GetNumAtoms())
    ):
        raise RuntimeError("BRICS partition does not cover every atom")
    while len(fragments) > int(maximum):
        membership = {
            atom: index
            for index, fragment in enumerate(fragments)
            for atom in fragment
        }
        adjacency = [set() for _ in fragments]
        for bond in molecule.GetBonds():
            left = membership[int(bond.GetBeginAtomIdx())]
            right = membership[int(bond.GetEndAtomIdx())]
            if left != right:
                adjacency[left].add(right)
                adjacency[right].add(left)
        chosen = min(
            range(len(fragments)),
            key=lambda index: (len(fragments[index]), min(fragments[index])),
        )
        candidates = adjacency[chosen] or (
            set(range(len(fragments))) - {chosen}
        )
        partner = min(
            candidates,
            key=lambda index: (len(fragments[index]), min(fragments[index])),
        )
        keep, remove = sorted((chosen, partner))
        fragments[keep] |= fragments[remove]
        del fragments[remove]
    result = sorted(
        (sorted(fragment) for fragment in fragments),
        key=lambda values: values[0],
    )
    if sorted(atom for group in result for atom in group) != list(
        range(molecule.GetNumAtoms())
    ):
        raise RuntimeError("Merged BRICS partition changed atom coverage")
    return result, original


def attachment_closed_fragment_smiles(
    molecule: Chem.Mol, atom_indices: list[int]
) -> str:
    """Represent every severed BRICS bond by an attachment dummy atom."""

    retained = set(map(int, atom_indices))
    editable = Chem.RWMol()
    mapping = {
        index: editable.AddAtom(Chem.Atom(molecule.GetAtomWithIdx(index)))
        for index in sorted(retained)
    }
    for bond in molecule.GetBonds():
        left = int(bond.GetBeginAtomIdx())
        right = int(bond.GetEndAtomIdx())
        if left in retained and right in retained:
            editable.AddBond(mapping[left], mapping[right], bond.GetBondType())
        elif (left in retained) != (right in retained):
            inside = left if left in retained else right
            dummy = editable.AddAtom(Chem.Atom(0))
            editable.AddBond(mapping[inside], dummy, bond.GetBondType())
    fragment = editable.GetMol()
    Chem.SanitizeMol(fragment)
    text = Chem.MolToSmiles(
        fragment, canonical=True, isomericSmiles=True
    )
    if not text or Chem.MolFromSmiles(text) is None:
        raise RuntimeError("Invalid attachment-closed BRICS fragment")
    return text


def molecule_views(smiles: str) -> list[str]:
    """Return canonical whole-molecule SMILES followed by <=16 fragments."""

    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError("Invalid SMILES")
    whole = Chem.MolToSmiles(
        molecule, canonical=True, isomericSmiles=True
    )
    fragments, _ = brics_partition(molecule)
    return [whole] + [
        attachment_closed_fragment_smiles(molecule, atoms)
        for atoms in fragments
    ]


def semantic_boundaries(hidden: np.ndarray, segments: int) -> list[int]:
    """Content-change boundaries used for coarse/fine ESM2 pooling."""

    length = len(hidden)
    k = min(max(int(segments), 1), length)
    if k == 1:
        return []
    normalized = np.asarray(hidden, dtype=np.float32).copy()
    normalized /= np.maximum(
        np.linalg.norm(normalized, axis=1, keepdims=True), 1e-12
    )
    change = 1.0 - np.sum(normalized[:-1] * normalized[1:], axis=1)
    if len(change) >= 5:
        change = np.convolve(
            change, np.ones(5, dtype=np.float32) / 5.0, mode="same"
        )
    minimum_gap = max(2, min(8, length // max(2 * k, 1)))
    selected: list[int] = []
    for position in np.argsort(-change, kind="stable") + 1:
        value = int(position)
        if value < minimum_gap or length - value < minimum_gap:
            continue
        if all(abs(value - existing) >= minimum_gap for existing in selected):
            selected.append(value)
            if len(selected) == k - 1:
                break
    if len(selected) < k - 1:
        candidates = np.unique(
            np.rint(np.linspace(0, length, k + 1)[1:-1]).astype(np.int64)
        )
        for value in candidates.tolist():
            if value <= 0 or value >= length or value in selected:
                continue
            selected.append(int(value))
            if len(selected) == k - 1:
                break
    if len(selected) < k - 1:
        for value in range(1, length):
            if value not in selected:
                selected.append(value)
                if len(selected) == k - 1:
                    break
    result = sorted(selected[: k - 1])
    if len(result) != k - 1 or len(set(result)) != len(result):
        raise RuntimeError("Semantic change-point partition is incomplete")
    return result


def region_tokens(
    hidden: np.ndarray, regions: int
) -> tuple[np.ndarray, np.ndarray]:
    boundaries = semantic_boundaries(hidden, regions)
    endpoints = [0, *boundaries, len(hidden)]
    values = []
    bounds = []
    for left, right in zip(endpoints[:-1], endpoints[1:]):
        if right <= left:
            raise RuntimeError("Empty semantic region")
        values.append(hidden[left:right].mean(axis=0, dtype=np.float32))
        bounds.append((left, right))
    return np.asarray(values, dtype=np.float32), np.asarray(bounds, dtype=np.int32)


def multiscale_target_regions(
    residue_states: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool 1,280-D residue states BEFORE catalog-level PCA.

    Returns float16 pooled states, a validity mask and half-open residue
    bounds. These are the raw region assets, not the 128-D model inputs.
    Use ``compress_target_regions`` after pooling the complete fixed catalog.
    Segmentation in a residue-level PCA space is not equivalent.
    """

    hidden = np.asarray(residue_states, dtype=np.float32)
    if hidden.ndim != 2 or hidden.shape[1] != ESM2_RESIDUE_DIM or not len(hidden):
        raise ValueError("Expected a nonempty residue by 1280 ESM2 array")
    if not np.isfinite(hidden).all():
        raise ValueError("Non-finite ESM2 residue states")
    fine_k = min(FINE_REGIONS, max(4, int(np.ceil(len(hidden) / 32.0))))
    coarse_k = min(COARSE_REGIONS, max(2, int(np.ceil(fine_k / 3.0))))
    coarse, coarse_bounds = region_tokens(hidden, coarse_k)
    fine, fine_bounds = region_tokens(hidden, fine_k)
    coarse_k, fine_k = len(coarse), len(fine)
    values = np.zeros((COARSE_REGIONS + FINE_REGIONS, ESM2_RESIDUE_DIM), dtype=np.float16)
    mask = np.zeros(COARSE_REGIONS + FINE_REGIONS, dtype=bool)
    bounds = np.full((COARSE_REGIONS + FINE_REGIONS, 2), -1, dtype=np.int32)
    values[:coarse_k] = coarse
    mask[:coarse_k] = True
    bounds[:coarse_k] = coarse_bounds
    values[COARSE_REGIONS : COARSE_REGIONS + fine_k] = fine
    mask[COARSE_REGIONS : COARSE_REGIONS + fine_k] = True
    bounds[COARSE_REGIONS : COARSE_REGIONS + fine_k] = fine_bounds
    return values, mask, bounds


def compress_target_regions(
    raw: np.ndarray,
    mask: np.ndarray,
    *,
    mean: np.ndarray | None = None,
    components: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the canonical label-free PCA to POOLED catalog regions.

    Supply both frozen PCA arrays to reproduce an existing feature catalog.
    With neither supplied, fit on at most 10,000 valid regions per scale,
    using randomized PCA (seed 49651, four power iterations). The float16
    pooled cache is intentional: it matches the published asset pipeline.
    Padding is transformed too and remains excluded by ``mask`` downstream.
    No interaction labels are accepted by this function.
    """
    from sklearn.decomposition import PCA

    raw = np.asarray(raw)
    mask = np.asarray(mask, dtype=bool)
    if raw.ndim != 3 or raw.shape[1:] != (32, ESM2_RESIDUE_DIM):
        raise ValueError("Expected target by 32 by 1280 pooled states")
    if mask.shape != raw.shape[:2] or not mask.any():
        raise ValueError("Region mask does not match pooled states")
    if (mean is None) != (components is None):
        raise ValueError("Supply both PCA mean and components, or neither")
    flat = np.asarray(raw, dtype=np.float16).reshape(-1, ESM2_RESIDUE_DIM)
    pca = PCA(n_components=TARGET_REGION_DIM, svd_solver="randomized",
              iterated_power=4, random_state=49651)
    if mean is None:
        positions = np.arange(mask.size).reshape(mask.shape)
        coarse = positions[:, :COARSE_REGIONS][mask[:, :COARSE_REGIONS]]
        fine = positions[:, COARSE_REGIONS:][mask[:, COARSE_REGIONS:]]
        rng = np.random.default_rng(49651)
        sample = np.concatenate([
            rng.choice(coarse, min(10000, len(coarse)), replace=False),
            rng.choice(fine, min(10000, len(fine)), replace=False),
        ])
        if len(sample) < TARGET_REGION_DIM:
            raise ValueError("At least 128 valid regions are required to fit PCA")
        pca.fit(np.asarray(flat[np.sort(sample)], dtype=np.float32))
    else:
        pca.mean_ = np.asarray(mean, dtype=np.float32)
        pca.components_ = np.asarray(components, dtype=np.float32)
        pca.n_features_in_ = ESM2_RESIDUE_DIM
        if pca.mean_.shape != (1280,) or pca.components_.shape != (128, 1280):
            raise ValueError("Invalid frozen region PCA dimensions")
    output = np.empty((len(flat), TARGET_REGION_DIM), dtype=np.float16)
    for left in range(0, len(flat), 4096):
        batch = np.asarray(flat[left:left + 4096], dtype=np.float32)
        if not np.isfinite(batch).all():
            raise ValueError("Non-finite pooled region states")
        # Unwhitened sklearn PCA transform: project, then subtract the
        # projected mean. Keep this arithmetic order for cache equivalence.
        projected = batch @ pca.components_.T
        projected -= pca.mean_.reshape(1, -1) @ pca.components_.T
        output[left:left + 4096] = projected.astype(np.float16)
    return (output.reshape(len(raw), 32, TARGET_REGION_DIM),
            pca.mean_.copy(), pca.components_.copy())


def _feature_sets(molecule: Chem.Mol) -> dict[str, set[int]]:
    factory = ChemicalFeatures.BuildFeatureFactory(
        str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
    )
    families = {
        name: set()
        for name in ("hydrophobe", "aromatic", "positive", "negative", "donor", "acceptor")
    }
    mapping = {
        "Hydrophobe": "hydrophobe",
        "LumpedHydrophobe": "hydrophobe",
        "Aromatic": "aromatic",
        "PosIonizable": "positive",
        "NegIonizable": "negative",
        "Donor": "donor",
        "Acceptor": "acceptor",
    }
    for feature in factory.GetFeaturesForMol(molecule):
        output = mapping.get(feature.GetFamily())
        if output is not None:
            families[output].update(map(int, feature.GetAtomIds()))
    for atom in molecule.GetAtoms():
        index = int(atom.GetIdx())
        if atom.GetFormalCharge() > 0:
            families["positive"].add(index)
        elif atom.GetFormalCharge() < 0:
            families["negative"].add(index)
        if atom.GetIsAromatic():
            families["aromatic"].add(index)
    return families


def source_physchem(smiles: str) -> np.ndarray:
    """Ten same-input descriptors aligned to whole+fragment MolFormer views."""

    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError("Invalid SMILES")
    fragments, _ = brics_partition(molecule)
    groups = [list(range(molecule.GetNumAtoms())), *fragments]
    families = _feature_sets(molecule)
    output = np.zeros((1 + MAX_FRAGMENTS, 10), dtype=np.float32)
    for row, atoms in enumerate(groups):
        selected = set(map(int, atoms))
        count = max(len(selected), 1)
        objects = [molecule.GetAtomWithIdx(index) for index in sorted(selected)]
        output[row] = np.asarray(
            [
                len(selected & families["hydrophobe"]) / count,
                len(selected & families["aromatic"]) / count,
                len(selected & families["positive"]) / count,
                len(selected & families["negative"]) / count,
                len(selected & families["donor"]) / count,
                len(selected & families["acceptor"]) / count,
                sum(atom.GetAtomicNum() in {7, 8, 15, 16} for atom in objects) / count,
                sum(atom.GetAtomicNum() in {9, 17, 35, 53} for atom in objects) / count,
                sum(atom.IsInRing() for atom in objects) / count,
                count / max(molecule.GetNumAtoms(), 1),
            ],
            dtype=np.float32,
        )
    return output


def target_physchem(
    sequence: str, bounds: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Eleven sequence-only descriptors aligned to padded ESM2 regions."""

    sequence = str(sequence)
    bounds = np.asarray(bounds, dtype=np.int64)
    mask = np.asarray(mask, dtype=bool)
    output = np.zeros((COARSE_REGIONS + FINE_REGIONS, 11), dtype=np.float32)
    residue_groups = (
        "AILMFWVYC",
        "FWYH",
        "KRH",
        "DE",
        "KRHNQSTYW",
        "DENQSTYH",
        "DENQKRHSTYC",
        "CM",
    )
    for index in np.flatnonzero(mask):
        left, right = map(int, bounds[index])
        region = sequence[left:right]
        if not region:
            raise RuntimeError("Empty target semantic region")
        output[index] = np.asarray(
            [
                *(
                    sum(character in set(group) for character in region) / len(region)
                    for group in residue_groups
                ),
                len(region) / max(len(sequence), 1),
                (left + right) / (2.0 * max(len(sequence), 1)),
                float(index >= COARSE_REGIONS),
            ],
            dtype=np.float32,
        )
    return output
