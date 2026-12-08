#!/usr/bin/env python3
"""Minimal synthetic CPU example testing end-to-end training and saved inference."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from biomati.data import SHAPES, write_json


def _make_synthetic_bundle(bundle_dir: Path, smiles_dir: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(17)
    n_train, n_targets, n_queries = 15, 13, 2

    target_ids = np.array([f"toy-{i:02d}" for i in rng.permutation(n_targets)])
    train_ids = np.array([f"train-{i:02d}" for i in range(n_train)])
    query_ids = np.array(["query-A", "query-B"])
    folds = np.arange(n_train, dtype=np.int8) % 5
    positives = [[i % n_targets, (i + 4) % n_targets] for i in range(n_train)]

    arrays: dict[str, np.ndarray] = {}
    for name, shape in SHAPES.items():
        if name.startswith("source"):
            pairs = [("", n_train), ("test_", n_queries)]
        else:
            pairs = [("", n_targets)]
        for prefix, count in pairs:
            dims = (count, *shape[1:])
            if name.endswith("mask"):
                val = np.zeros(dims, dtype=bool)
                if name.startswith("source"):
                    val[:, :4] = True
                else:
                    val[:, :3] = True
                    val[:, 8:14] = True
            else:
                dtype = "float16" if name.endswith("tokens") else "float32"
                val = rng.normal(0.0, 0.2, size=dims).astype(dtype)
            arrays[prefix + name] = val

    for prefix in ("", "test_"):
        arrays[f"{prefix}source_tokens"][:, 0, :] = arrays[f"{prefix}source_features"]
        mask = arrays[f"{prefix}source_mask"]
        arrays[f"{prefix}source_tokens"][~mask] = 0
        arrays[f"{prefix}source_physchem"][~mask] = 0

    tmask = arrays["target_mask"]
    arrays["target_tokens"][~tmask] = 0
    arrays["target_physchem"][~tmask] = 0
    arrays["source_ids"] = train_ids
    arrays["test_source_ids"] = query_ids
    arrays["target_ids"] = target_ids
    arrays["folds"] = folds

    arrays_dir = bundle_dir / "arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    for name, val in arrays.items():
        np.save(arrays_dir / f"{name}.npy", val, allow_pickle=False)
    write_json(bundle_dir / "metadata" / "positives.json", positives)

    train_smiles = ["C" * (i + 1) for i in range(n_train)]
    query_smiles = ["CCO", "CCCCO"]
    train_csv = smiles_dir / "train_smiles.csv"
    query_csv = smiles_dir / "query_smiles.csv"
    for path, ids, smis in (
        (train_csv, train_ids, train_smiles),
        (query_csv, query_ids, query_smiles),
    ):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["source_id", "canonical_smiles"])
            writer.writerows(zip(ids, smis))

    return train_csv, query_csv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    repo_root = Path(__file__).resolve().parents[1]
    train_script = repo_root / "scripts" / "train.py"
    predict_script = repo_root / "scripts" / "predict.py"

    with tempfile.TemporaryDirectory(prefix="biomati-demo-") as tmp:
        tmp_dir = Path(tmp)
        bundle_dir = tmp_dir / "bundle"
        smiles_dir = tmp_dir / "smiles"
        smiles_dir.mkdir()
        train_csv, query_csv = _make_synthetic_bundle(bundle_dir, smiles_dir)

        run_dir = tmp_dir / "run"
        subprocess.run(
            [
                sys.executable,
                str(train_script),
                "--bundle",
                str(bundle_dir),
                "--train-smiles",
                str(train_csv),
                "--query-smiles",
                str(query_csv),
                "--output",
                str(run_dir),
                "--devices",
                "cpu",
                "--workers",
                "1",
                "--steps",
                "2",
                "--batch-size",
                "6",
                "--seed",
                "43",
            ],
            check=True,
        )

        subprocess.run(
            [
                sys.executable,
                str(predict_script),
                "--bundle",
                str(bundle_dir),
                "--run-dir",
                str(run_dir),
                "--train-smiles",
                str(train_csv),
                "--query-smiles",
                str(query_csv),
                "--output",
                str(args.output),
                "--device",
                "cpu",
                "--steps",
                "2",
            ],
            check=True,
        )

        with np.load(run_dir / "SCORES.npz", allow_pickle=False) as tr_s:
            with np.load(args.output / "SCORES.npz", allow_pickle=False) as pr_s:
                np.testing.assert_allclose(tr_s["test_scores"], pr_s["scores"], rtol=0, atol=1e-6)

    print(f"Demo passed cleanly: {(args.output / 'rankings.csv').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
