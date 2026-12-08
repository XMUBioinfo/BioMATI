#!/usr/bin/env python3
"""Score new prepared query compounds using ten trained BioMATI estimators."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from biomati.anchor import SequenceOnlyDEXML
from biomati.data import (
    PAIRS,
    Bundle,
    component_name,
    load_checkpoint,
    write_json,
)
from biomati.model import BioMATI
from biomati.support import (
    fingerprints,
    predict_profile,
    score_reference,
    tanimoto_matrix,
    training_partition,
)
from biomati.trainer import score_arrays
from biomati.utility import RELATION_WEIGHT, STEPS, assemble_component, catalog_order
from scripts.train import read_smiles, validate_rosters


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path, help="Training bundle")
    parser.add_argument(
        "--queries",
        type=Path,
        default=None,
        help="Query bundle built with --fixed-target-bundle (defaults to --bundle)",
    )
    parser.add_argument("--run-dir", required=True, type=Path, help="Trained output directory")
    parser.add_argument("--train-smiles", required=True, type=Path)
    parser.add_argument("--query-smiles", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--relation-weight", type=float, default=RELATION_WEIGHT)
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    torch.set_num_threads(args.cpu_threads)

    support_bundle = Bundle(args.bundle)
    query_bundle = Bundle(args.queries) if args.queries else support_bundle
    arrays = query_bundle.test_arrays()

    for key in ("target_ids", "target_features", "target_tokens", "target_mask", "target_physchem"):
        if not np.array_equal(support_bundle.array(key), query_bundle.array(key)):
            raise ValueError(f"Query bundle target asset mismatch on {key}")

    train_ids = support_bundle.source_ids()
    query_ids = query_bundle.test_source_ids()
    target_ids = support_bundle.target_ids()
    folds = support_bundle.folds()

    train_smiles = read_smiles(args.train_smiles, train_ids, allow_outcomes=True)
    query_smiles = read_smiles(args.query_smiles, query_ids, allow_outcomes=False)
    validate_rosters(train_smiles, query_smiles, train_ids, query_ids, folds)

    similarities = tanimoto_matrix(fingerprints(query_smiles), fingerprints(train_smiles))
    dev = torch.device(args.device)
    members: list[np.ndarray] = []

    for left, right in PAIRS:
        pair_name = component_name(left, right)
        supp_pair = args.run_dir / "support" / pair_name
        est_pair = args.run_dir / "estimators" / pair_name

        ref_ckpt = load_checkpoint(supp_pair / "reference.safetensors")
        est_ckpt = load_checkpoint(est_pair / f"biomati_step{args.steps}.safetensors")

        ref_model = SequenceOnlyDEXML().to(dev).eval()
        ref_model.load_state_dict(ref_ckpt["state_dict"], strict=True)
        ref_scores = score_reference(
            ref_model,
            arrays["source_features"],
            arrays["target_features"],
            device=args.device,
        )

        model = BioMATI().to(dev).eval()
        model.load_state_dict(est_ckpt["state_dict"], strict=True)
        semantic, _ = score_arrays(
            model,
            arrays,
            ref_scores,
            dev,
            batch_size=32,
            total_steps=args.steps,
        )

        with np.load(supp_pair / "PROFILE_BANK.npz", allow_pickle=False) as bank:
            train_idx = bank["training_source_indices"].astype(np.int64)
            expected, _ = training_partition(folds, (left, right))
            if not np.array_equal(train_idx, expected):
                raise ValueError(f"Training indices mismatch for {pair_name}")
            profile = predict_profile(similarities[:, train_idx], bank["recovered_values"])

        members.append(assemble_component(semantic, profile, args.relation_weight))

    scores = np.mean(np.stack(members), axis=0).astype(np.float32)
    args.output.mkdir(parents=True)
    np.savez_compressed(
        args.output / "SCORES.npz",
        scores=scores,
        query_ids=query_ids,
        target_ids=target_ids,
    )

    with (args.output / "rankings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", "target_id", "rank", "score"])
        for qid, row in zip(query_ids, scores):
            for rank, col in enumerate(catalog_order(row, target_ids), 1):
                writer.writerow([qid, target_ids[col], rank, f"{float(row[col]):.9g}"])

    write_json(
        args.output / "PREDICT_SUMMARY.json",
        {
            "queries": int(len(query_ids)),
            "targets": int(len(target_ids)),
            "estimators": len(PAIRS),
            "steps": int(args.steps),
        },
    )
    print((args.output / "rankings.csv").resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
