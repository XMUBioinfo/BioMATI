#!/usr/bin/env python3
"""Train all ten leave-two-fold-out reference and BioMATI estimators."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from biomati.anchor import SequenceOnlyDEXML
from biomati.data import (
    PAIRS,
    Bundle,
    component_name,
    save_checkpoint,
    write_json,
)
from biomati.support import (
    REFERENCE_SEED,
    fingerprints,
    predict_profile,
    recover_training_interactions,
    score_reference,
    tanimoto_matrix,
    target_similarity,
    train_reference,
    training_partition,
)
from biomati.trainer import train_estimator
from biomati.utility import RELATION_WEIGHT, STEPS, zscore_rows


def read_smiles(path: Path, expected_ids: np.ndarray, *, allow_outcomes: bool) -> list[str]:
    """Load canonical SMILES aligned by compound identifier."""
    path = Path(path)
    columns = set(pd.read_csv(path, nrows=0).columns)
    if not allow_outcomes and ({"label", "activity", "affinity", "outcome"} & columns):
        raise ValueError(f"Query SMILES file must not contain outcome columns: {path}")

    table = pd.read_csv(path, usecols=["source_id", "canonical_smiles"], dtype=str)
    if table.isna().any().any():
        raise ValueError(f"Missing compound ID or SMILES in {path}")

    pairs = table.drop_duplicates()
    if pairs.source_id.duplicated().any():
        raise ValueError(f"Compound ID maps to multiple SMILES in {path}")

    lookup = pairs.set_index("source_id").canonical_smiles
    if set(lookup.index) != set(expected_ids):
        raise ValueError(f"SMILES IDs in {path} do not match the bundle roster")
    return lookup.loc[list(expected_ids)].tolist()


def validate_rosters(
    train_smiles: list[str],
    query_smiles: list[str],
    train_ids: np.ndarray,
    query_ids: np.ndarray,
    folds: np.ndarray,
) -> None:
    """Verify zero compound overlap between training folds and queries."""
    from rdkit import Chem

    if len(set(train_ids)) != len(train_ids) or len(set(query_ids)) != len(query_ids):
        raise ValueError("Compound identifiers must be unique")
    if set(train_ids) & set(query_ids):
        raise ValueError("Training and query compound identifiers overlap")

    def canonical(smiles_list: list[str]) -> list[str]:
        out = []
        for value in smiles_list:
            mol = Chem.MolFromSmiles(value)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {value!r}")
            out.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
        return out

    train_keys = canonical(train_smiles)
    query_keys = canonical(query_smiles)
    if set(train_keys) & set(query_keys):
        raise ValueError("Canonical structures overlap between training and query sets")

    fold_by_key: dict[str, int] = {}
    for key, fold in zip(train_keys, folds):
        if key in fold_by_key and fold_by_key[key] != int(fold):
            raise ValueError("Same canonical structure appears in multiple training folds")
        fold_by_key[key] = int(fold)


def run_reference_pair(
    bundle: Bundle,
    train_smiles: list[str],
    query_smiles: list[str],
    pair: tuple[int, int],
    support_dir: Path,
    *,
    device: str,
    seed: int,
    steps: int,
) -> dict:
    """Train one dual-encoder reference and recover its training neighbour bank."""
    left, right = sorted(map(int, pair))
    pair_name = component_name(left, right)
    pair_dir = support_dir / pair_name
    if (pair_dir / "PROFILE_BANK.npz").is_file() and (pair_dir / "reference.safetensors").is_file():
        return {"pair": [left, right], "status": "existing"}

    folds = bundle.folds()
    training, held = training_partition(folds, (left, right))
    train_ids = bundle.source_ids()
    target_ids = bundle.target_ids()
    positives_all = bundle.positives()
    positives = [sorted(set(positives_all[int(idx)])) for idx in training]

    labels = np.zeros((len(training), len(target_ids)), dtype=np.float64)
    for row_idx, values in enumerate(positives):
        labels[row_idx, values] = 1.0

    source_features = bundle.array("source_features", mmap=False)
    query_features = bundle.array("test_source_features", mmap=False)
    target_features = bundle.array("target_features", mmap=False)

    model: SequenceOnlyDEXML
    model, trace = train_reference(
        source_features[training],
        target_features,
        positives,
        device=device,
        steps=steps,
        seed=seed,
        progress=lambda row: print(
            f"[ref {pair_name}] step={row['step']}/{steps} loss={row['loss']:.4f}",
            flush=True,
        ),
    )

    ref_train = score_reference(model, source_features, target_features, device=device)
    ref_query = score_reference(model, query_features, target_features, device=device)

    train_fp = fingerprints(train_smiles)
    query_fp = fingerprints(query_smiles)
    sim_drug = tanimoto_matrix(train_fp, train_fp)
    sim_query = tanimoto_matrix(query_fp, train_fp)
    sim_target = target_similarity(target_features)

    recovered = recover_training_interactions(
        labels, sim_drug[np.ix_(training, training)], sim_target
    )
    relation_oof = predict_profile(sim_drug[np.ix_(held, training)], recovered)
    relation_test = predict_profile(sim_query[:, training], recovered)

    pair_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in {
        "anchor_train": ref_train,
        "anchor_test": ref_query,
        "excluded_source_indices": held.astype(np.int64),
        "relation_oof": relation_oof,
        "relation_test": relation_test,
    }.items():
        np.save(pair_dir / f"{name}.npy", arr, allow_pickle=False)

    np.savez_compressed(
        pair_dir / "PROFILE_BANK.npz",
        training_source_indices=training.astype(np.int64),
        recovered_values=recovered,
    )
    save_checkpoint(
        {
            "excluded_folds": [left, right],
            "seed": int(seed),
            "steps": int(steps),
            "training_source_ids": train_ids[training].tolist(),
            "target_ids": target_ids.tolist(),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        pair_dir / "reference.safetensors",
    )
    if trace:
        with (pair_dir / "REFERENCE_TRACE.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(trace[0]))
            writer.writeheader()
            writer.writerows(trace)

    return {"pair": [left, right], "status": "completed", "device": device}


def assemble_scores(
    bundle: Bundle,
    support_dir: Path,
    est_dir: Path,
    output_dir: Path,
    relation_weight: float,
) -> Path:
    """Assemble cross-fitted OOF and ten-estimator test catalog scores."""
    folds = bundle.folds()
    train_ids = bundle.source_ids()
    test_ids = bundle.test_source_ids()
    target_ids = bundle.target_ids()
    n_train, n_test, n_targets = len(train_ids), len(test_ids), len(target_ids)

    oof_complete: list[list[np.ndarray]] = [[] for _ in range(n_train)]
    oof_global: list[list[np.ndarray]] = [[] for _ in range(n_train)]
    test_complete: list[np.ndarray] = []
    test_global: list[np.ndarray] = []
    test_neural: list[np.ndarray] = []
    test_neighbor: list[np.ndarray] = []
    test_ref_only: list[np.ndarray] = []

    alpha = float(relation_weight)
    for left, right in PAIRS:
        pair_name = component_name(left, right)
        supp_pair = support_dir / pair_name
        est_pair = est_dir / pair_name

        with np.load(est_pair / "OOF_SCORES.npz", allow_pickle=False) as handle:
            excluded = handle["excluded_source_indices"].astype(np.int64)
            oof_sem = handle["semantic"].astype(np.float32)
            oof_glob = handle["global_only"].astype(np.float32)

        expected = np.flatnonzero((folds == left) | (folds == right))
        if not np.array_equal(excluded, expected):
            raise RuntimeError(f"OOF index mismatch for {pair_name}")

        rel_oof = np.load(supp_pair / "relation_oof.npy", allow_pickle=False)
        rel_oof_z = zscore_rows(rel_oof)
        comp_oof = (1.0 - alpha) * zscore_rows(oof_sem) + alpha * rel_oof_z
        comp_oof_g = (1.0 - alpha) * zscore_rows(oof_glob) + alpha * rel_oof_z
        for pos, src_idx in enumerate(excluded):
            oof_complete[int(src_idx)].append(comp_oof[pos])
            oof_global[int(src_idx)].append(comp_oof_g[pos])

        with np.load(est_pair / "TEST_SCORES.npz", allow_pickle=False) as handle:
            t_sem = handle["semantic"].astype(np.float32)
            t_glob = handle["global_only"].astype(np.float32)
        rel_test = np.load(supp_pair / "relation_test.npy", allow_pickle=False)
        anc_test = np.load(supp_pair / "anchor_test.npy", allow_pickle=False)

        t_sem_z = zscore_rows(t_sem)
        t_glob_z = zscore_rows(t_glob)
        t_rel_z = zscore_rows(rel_test)
        t_anc_z = zscore_rows(anc_test)

        test_complete.append((1.0 - alpha) * t_sem_z + alpha * t_rel_z)
        test_global.append((1.0 - alpha) * t_glob_z + alpha * t_rel_z)
        test_neural.append(t_sem_z)
        test_neighbor.append(t_rel_z)
        test_ref_only.append((1.0 - alpha) * t_anc_z + alpha * t_rel_z)

    if any(len(vals) != 4 for vals in oof_complete):
        raise RuntimeError("Each training compound must have four out-of-fold estimates")

    oof_scores = np.stack([np.mean(v, axis=0) for v in oof_complete]).astype(np.float32)
    oof_global_scores = np.stack([np.mean(v, axis=0) for v in oof_global]).astype(np.float32)
    test_scores = np.mean(np.stack(test_complete), axis=0).astype(np.float32)
    test_global_scores = np.mean(np.stack(test_global), axis=0).astype(np.float32)
    test_neural_scores = np.mean(np.stack(test_neural), axis=0).astype(np.float32)
    test_neighbor_scores = np.mean(np.stack(test_neighbor), axis=0).astype(np.float32)
    test_ref_scores = np.mean(np.stack(test_ref_only), axis=0).astype(np.float32)

    if oof_scores.shape != (n_train, n_targets) or test_scores.shape != (n_test, n_targets):
        raise RuntimeError("Assembled catalog score shape mismatch")

    score_path = output_dir / "SCORES.npz"
    np.savez_compressed(
        score_path,
        test_scores=test_scores,
        test_neural=test_neural_scores,
        test_global_only=test_global_scores,
        test_neighbor=test_neighbor_scores,
        test_reference=test_ref_scores,
        oof_scores=oof_scores,
        oof_global_only=oof_global_scores,
        source_ids=train_ids,
        test_source_ids=test_ids,
        target_ids=target_ids,
    )
    return score_path


def _launch_worker(
    stage: str,
    pair: tuple[int, int],
    device: str,
    args: argparse.Namespace,
    log_path: Path,
) -> dict:
    left, right = pair
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--bundle",
        str(args.bundle.resolve()),
        "--output",
        str(args.output.resolve()),
        "--stage",
        stage,
        "--exclude-folds",
        str(left),
        str(right),
        "--devices",
        device,
        "--seed",
        str(args.seed),
        "--reference-seed",
        str(args.reference_seed),
        "--steps",
        str(args.steps),
        "--batch-size",
        str(args.batch_size),
        "--score-batch-size",
        str(args.score_batch_size),
        "--cpu-threads",
        str(args.cpu_threads),
    ]
    if args.reference_steps is not None:
        cmd.extend(["--reference-steps", str(args.reference_steps)])
    if args.support_dir is not None:
        cmd.extend(["--support-dir", str(args.support_dir.resolve())])
    if args.train_smiles is not None:
        cmd.extend(["--train-smiles", str(args.train_smiles.resolve())])
    if args.query_smiles is not None:
        cmd.extend(["--query-smiles", str(args.query_smiles.resolve())])

    env = os.environ.copy()
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["OMP_NUM_THREADS"] = str(args.cpu_threads)
    env["MKL_NUM_THREADS"] = str(args.cpu_threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.cpu_threads)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd,
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"Stage {stage} pair {pair} failed; see {log_path}")
    return {"pair": [left, right], "device": device, "log": str(log_path)}


def main() -> int:
    default_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-smiles", type=Path)
    parser.add_argument("--query-smiles", type=Path)
    parser.add_argument("--support-dir", type=Path, help="Optional existing Stage-1 support dir")
    parser.add_argument("--stage", choices=["all", "reference", "biomati"], default="all")
    parser.add_argument("--exclude-folds", nargs=2, type=int, help="Run a single fold pair")
    parser.add_argument("--devices", nargs="+", default=[default_dev])
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--reference-seed", type=int, default=REFERENCE_SEED)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--reference-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--score-batch-size", type=int, default=32)
    parser.add_argument("--relation-weight", type=float, default=RELATION_WEIGHT)
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()

    bundle = Bundle(args.bundle)
    output_dir = args.output.resolve()
    support_dir = (args.support_dir.resolve() if args.support_dir else output_dir / "support")
    est_dir = output_dir / "estimators"
    ref_steps = args.reference_steps if args.reference_steps is not None else args.steps

    if args.exclude_folds is not None:
        left, right = sorted(args.exclude_folds)
        pair_name = component_name(left, right)
        torch.set_num_threads(args.cpu_threads)
        device = args.devices[0]
        if args.stage == "reference":
            if not args.train_smiles or not args.query_smiles:
                parser.error("--train-smiles and --query-smiles are required for Stage 1")
            train_smiles = read_smiles(
                args.train_smiles, bundle.source_ids(), allow_outcomes=True
            )
            query_smiles = read_smiles(
                args.query_smiles, bundle.test_source_ids(), allow_outcomes=False
            )
            run_reference_pair(
                bundle,
                train_smiles,
                query_smiles,
                (left, right),
                support_dir,
                device=device,
                seed=args.reference_seed,
                steps=ref_steps,
            )
        elif args.stage == "biomati":
            train_estimator(
                bundle,
                support_dir,
                (left, right),
                est_dir / pair_name,
                device=device,
                seed=args.seed,
                steps=args.steps,
                batch_size=args.batch_size,
                score_batch_size=args.score_batch_size,
            )
        else:
            parser.error("--exclude-folds requires --stage reference or --stage biomati")
        return 0

    if args.stage in ("all", "reference"):
        if not args.train_smiles or not args.query_smiles:
            parser.error("--train-smiles and --query-smiles are required for Stage 1")
        train_smiles = read_smiles(args.train_smiles, bundle.source_ids(), allow_outcomes=True)
        query_smiles = read_smiles(
            args.query_smiles, bundle.test_source_ids(), allow_outcomes=False
        )
        validate_rosters(
            train_smiles,
            query_smiles,
            bundle.source_ids(),
            bundle.test_source_ids(),
            bundle.folds(),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    workers = args.workers or min(len(args.devices), len(PAIRS))
    assignments = [(pair, args.devices[idx % len(args.devices)]) for idx, pair in enumerate(PAIRS)]

    if args.stage in ("all", "reference"):
        print(
            f"Stage 1: training 10 reference estimators across {workers} worker(s)...",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    _launch_worker,
                    "reference",
                    pair,
                    dev,
                    args,
                    output_dir / "logs" / f"ref_{component_name(*pair)}.log",
                )
                for pair, dev in assignments
            ]
            for fut in futs:
                fut.result()

    if args.stage in ("all", "biomati"):
        print(f"Stage 2: training 10 BioMATI estimators across {workers} worker(s)...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    _launch_worker,
                    "biomati",
                    pair,
                    dev,
                    args,
                    output_dir / "logs" / f"biomati_{component_name(*pair)}.log",
                )
                for pair, dev in assignments
            ]
            for fut in futs:
                fut.result()

        score_path = assemble_scores(bundle, support_dir, est_dir, output_dir, args.relation_weight)
        write_json(
            output_dir / "RUN_SUMMARY.json",
            {
                "seed": int(args.seed),
                "reference_seed": int(args.reference_seed),
                "steps": int(args.steps),
                "reference_steps": int(ref_steps),
                "relation_weight": float(args.relation_weight),
                "scores_file": str(score_path),
            },
        )
        print(f"Saved assembled scores to {score_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
