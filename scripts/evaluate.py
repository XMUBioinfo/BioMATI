#!/usr/bin/env python3
"""Evaluate assembled full-catalog scores against held-out test labels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from biomati.data import write_json
from biomati.metrics import METRICS, query_metrics


def load_test_positives(
    test_labels: Path,
    test_pairs: Path | None,
    source_ids: np.ndarray,
    target_ids: np.ndarray,
) -> list[list[int]]:
    """Build positive target index lists per test compound without touching training."""
    src_lookup = {sid: idx for idx, sid in enumerate(source_ids)}
    tgt_lookup = {tid: idx for idx, tid in enumerate(target_ids)}
    if len(src_lookup) != len(source_ids) or len(tgt_lookup) != len(target_ids):
        raise ValueError("Frozen test query and target IDs must be unique")

    labels_df = pd.read_csv(test_labels, dtype=str)
    if test_pairs is not None:
        pairs_df = pd.read_csv(
            test_pairs,
            dtype={"row_id": str, "source_id": str, "target_id": str},
        )
        if set(pairs_df.row_id) != set(labels_df.row_id):
            raise ValueError("row_id mismatch between test-pairs and test-labels")
        observed = pairs_df.merge(
            labels_df[["row_id", "label"]], on="row_id", how="inner", validate="one_to_one"
        )
    else:
        required = {"source_id", "target_id", "label"}
        if not required <= set(labels_df.columns):
            raise ValueError("Provide --test-pairs or a labels file with source_id,target_id,label")
        observed = labels_df[list(required)].copy()

    observed["label"] = pd.to_numeric(observed["label"], errors="raise").astype(int)
    if not observed["label"].isin([0, 1]).all():
        raise ValueError("Test labels must be binary 0/1")

    positives: list[list[int]] = [[] for _ in source_ids]
    pos_rows = observed.loc[observed["label"] == 1, ["source_id", "target_id"]].drop_duplicates()
    for sid, tid in pos_rows.itertuples(index=False, name=None):
        if sid in src_lookup and tid in tgt_lookup:
            positives[src_lookup[sid]].append(tgt_lookup[tid])

    if any(not row for row in positives):
        raise RuntimeError("Every evaluation compound must have at least one catalog positive")
    return positives


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--test-labels", required=True, type=Path)
    parser.add_argument("--test-pairs", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    score_path = run_dir / "SCORES.npz"
    out_dir = args.output.resolve() if args.output else run_dir / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(score_path, allow_pickle=False) as handle:
        test_ids = handle["test_source_ids"].astype(str)
        target_ids = handle["target_ids"].astype(str)
        arms = {
            name: handle[key].astype(np.float32)
            for name, key in (
                ("BioMATI", "test_scores"),
                ("Neural_only_U", "test_neural"),
                ("wo_Local_inference", "test_global_only"),
                ("Reference_kNN", "test_reference"),
                ("Neighbor_only", "test_neighbor"),
            )
            if key in handle.files
        }

    positives = load_test_positives(args.test_labels, args.test_pairs, test_ids, target_ids)

    summary_rows = []
    metric_frames = []
    for arm_name, scores in arms.items():
        df = query_metrics(scores, positives, test_ids, target_ids=target_ids)
        df.insert(0, "method", arm_name)
        metric_frames.append(df)
        means = {m: float(df[m].mean()) for m in METRICS}
        summary_rows.append({"method": arm_name, "queries": len(df), **means})

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "MAIN_TABLE.csv", index=False)
    pd.concat(metric_frames, ignore_index=True).to_csv(
        out_dir / "QUERY_METRICS.csv.gz", index=False, compression="gzip"
    )
    write_json(out_dir / "SUMMARY.json", {"results": summary_rows})

    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
