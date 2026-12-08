#!/usr/bin/env python3
"""Recover published cold-start splits from locally obtained raw datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from biomati.data import write_json


BINDINGDB_VALUE = re.compile(
    r"^\s*([<>]=?)?\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*$"
)
BINDINGDB_COLS = [
    "Ligand SMILES",
    "Kd (nM)",
    "Date in BindingDB",
    "Number of Protein Chains in Target (>1 implies a multichain complex)",
    "BindingDB Target Chain Sequence 1",
]


def _sha(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _row_digest(frame: pd.DataFrame) -> str:
    rows = sorted(
        f"{s}\t{t}\t{int(y)}"
        for s, t, y in frame[["source_id", "target_id", "label"]].itertuples(
            index=False, name=None
        )
    )
    return _sha("\n".join(rows) + "\n")


def _classify_kd(text: str) -> int | None:
    match = BINDINGDB_VALUE.match(str(text))
    if match is None:
        return None
    op, value = match.group(1) or "=", float(match.group(2))
    if not np.isfinite(value) or value < 0:
        return None
    if op in ("=", "<", "<=") and value <= 100.0:
        return 1
    if op in ("=", ">", ">=") and value >= 1000.0:
        return 0
    return None


def _parse_bindingdb_tsv(input_path: Path, protocol: dict) -> pd.DataFrame:
    split = {
        source_id: name
        for name, ids in protocol["split_source_ids"].items()
        for source_id in ids
    }
    catalog = set(protocol["target_ids"])
    keys: dict[str, str | None] = {}
    parts: list[pd.DataFrame] = []

    reader = pd.read_csv(
        input_path,
        sep="\t",
        dtype=str,
        usecols=BINDINGDB_COLS,
        chunksize=100_000,
        on_bad_lines="skip",
    )
    for chunk in reader:
        chunk = chunk.dropna(subset=BINDINGDB_COLS).copy()
        chunk = chunk[pd.to_numeric(chunk[BINDINGDB_COLS[3]], errors="coerce").eq(1)].copy()
        chunk["fasta"] = chunk[BINDINGDB_COLS[4]].str.strip().str.upper()
        chunk = chunk[chunk.fasta.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+")].copy()
        chunk["date"] = pd.to_datetime(chunk[BINDINGDB_COLS[2]], errors="coerce")
        chunk["target_id"] = chunk.fasta.map(lambda s: _sha(s))
        chunk = chunk[chunk.target_id.isin(catalog)].copy()

        for smi in chunk[BINDINGDB_COLS[0]].unique():
            if smi not in keys:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    keys[smi] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                else:
                    keys[smi] = None

        chunk["canonical_smiles"] = chunk[BINDINGDB_COLS[0]].map(keys)
        chunk = chunk[chunk.canonical_smiles.notna()].copy()
        chunk["source_id"] = chunk.canonical_smiles.map(lambda s: _sha(s))
        chunk["split"] = chunk.source_id.map(split)
        chunk["label"] = chunk[BINDINGDB_COLS[1]].map(_classify_kd)
        visible = (
            ((chunk.split == "train") & (chunk.date <= "2018-12-31"))
            | ((chunk.split == "valid") & (chunk.date <= "2020-12-31"))
            | ((chunk.split == "test") & (chunk.date <= "2026-03-12"))
        )
        chunk = chunk[visible & chunk.date.notna() & chunk.label.notna()].copy()
        parts.append(chunk[["canonical_smiles", "fasta", "label"]])

    rows = pd.concat(parts, ignore_index=True)
    grouped = (
        rows.groupby(["canonical_smiles", "fasta"], sort=False)
        .agg(label=("label", "min"), states=("label", "nunique"))
        .reset_index()
    )
    grouped = grouped[grouped.states == 1].drop(columns="states")
    grouped["label"] = grouped.label.astype(int)
    return grouped


def _source_roster(rows: pd.DataFrame, protocol: dict) -> pd.DataFrame:
    policy = protocol["global_molformer_smiles"]
    table = rows[["source_id", "canonical_smiles", "smiles"]].drop_duplicates().copy()
    if policy == "raw":
        table["encoder_smiles"] = table.smiles
    elif policy in ("canonical_identity", "canonical_roundtrip"):
        table["encoder_smiles"] = table.canonical_smiles
    else:
        raise ValueError(f"Unsupported encoder SMILES policy: {policy}")
    table["encoder_smiles_policy"] = policy
    cols = ["source_id", "canonical_smiles", "encoder_smiles", "encoder_smiles_policy"]
    table = table[cols].drop_duplicates()
    if table.source_id.duplicated().any():
        raise ValueError("Ambiguous compound identity or encoder SMILES mapping")
    return table.set_index("source_id")


def _normalize_rows(raw: pd.DataFrame, protocol: dict, fmt: str) -> pd.DataFrame:
    mapping = {
        "biosnap": {"SMILES": "smiles", "Protein": "fasta", "Y": "label"},
        "kiba": {"smiles": "smiles", "seq": "fasta", "label": "label"},
        "prepared": {"canonical_smiles": "smiles", "fasta": "fasta", "label": "label"},
    }[fmt]
    rows = raw.rename(columns=mapping)[["smiles", "fasta", "label"]].copy()
    rows["label"] = pd.to_numeric(rows.label, errors="raise")
    if rows.isna().any().any() or not rows.label.isin([0, 1]).all():
        raise ValueError("Expected complete binary-labelled input rows")

    keys: dict[str, str] = {}
    for smi in rows.smiles.unique():
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Invalid molecular SMILES: {smi!r}")
        if fmt == "prepared":
            keys[smi] = str(smi)
        else:
            keys[smi] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

    rows["canonical_smiles"] = rows.smiles.map(keys)
    if protocol["identity_scheme"] == "biosnap_sha256_prefix":
        rows["source_id"] = rows.canonical_smiles.map(lambda x: _sha("source\0" + x)[:16])
        rows["target_id"] = rows.fasta.map(lambda x: _sha("target\0" + str(x))[:16])
    else:
        rows["source_id"] = rows.canonical_smiles.map(_sha)
        rows["target_id"] = rows.fasta.map(_sha)

    lookup = {
        source_id: split
        for split, sources in protocol["split_source_ids"].items()
        for source_id in sources
    }
    if sum(map(len, protocol["split_source_ids"].values())) != len(lookup):
        raise ValueError("Protocol contains overlapping compound splits")

    rows["split"] = rows.source_id.map(lookup)
    rows = rows[rows.split.notna() & rows.target_id.isin(protocol["target_ids"])].copy()

    if fmt == "kiba":
        rows = rows.groupby(["source_id", "target_id"], sort=False, as_index=False).agg(
            canonical_smiles=("canonical_smiles", "first"),
            fasta=("fasta", "first"),
            smiles=("smiles", "first"),
            split=("split", "first"),
            label=("label", "max"),
        )
    elif protocol["duplicates"] == "last_pair":
        rows = rows.drop_duplicates(["source_id", "target_id"], keep="last")

    if protocol["dataset"] == "biosnap":
        pos = rows[(rows.split == "train") & (rows.label == 1)]
        drop = (
            (rows.split == "train")
            & (rows.label == 0)
            & (~rows.smiles.isin(pos.smiles) | ~rows.target_id.isin(pos.target_id))
        )
        rows = rows[~drop].copy()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument(
        "--format",
        choices=["biosnap", "kiba", "bindingdb", "prepared"],
        required=True,
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if args.format == "bindingdb":
        raw_df = _parse_bindingdb_tsv(args.input, protocol)
        fmt = "prepared"
    else:
        raw_df = pd.read_csv(args.input)
        fmt = args.format

    rows = _normalize_rows(raw_df, protocol, fmt)
    for split, expected in protocol["expected_rows"].items():
        selected = rows[rows.split == split]
        digest_ok = _row_digest(selected) == expected["sha256_sorted_source_target_label_rows"]
        if len(selected) != expected["count"] or not digest_ok:
            raise ValueError(
                f"{split}: recovered rows do not match the protocol hash "
                f"(RDKit {rdkit.__version__}; split manifests expect rdkit==2026.03.2)"
            )

    train = rows[rows.split == "train"]
    rosters = _source_roster(rows, protocol)
    catalog = rows[["target_id", "fasta"]].drop_duplicates().set_index("target_id")
    if rosters.index.duplicated().any() or catalog.index.duplicated().any():
        raise ValueError("Ambiguous compound or target identifiers")

    inputs = args.output / "inputs"
    evaluation = args.output / "evaluation"
    inputs.mkdir(parents=True)
    evaluation.mkdir()

    train_roster = rosters.loc[protocol["train_source_ids"]].reset_index()
    train_roster["fold"] = protocol["train_groups"]
    train_roster.to_csv(inputs / "train.csv", index=False)
    train_roster[["source_id", "canonical_smiles"]].to_csv(
        inputs / "train_smiles.csv", index=False
    )

    query_split = protocol["query_split"]
    query_roster = rosters.loc[protocol["split_source_ids"][query_split]].reset_index()
    query_roster.to_csv(inputs / "queries.csv", index=False)
    query_roster[["source_id", "canonical_smiles"]].to_csv(
        inputs / "query_smiles.csv", index=False
    )

    catalog.loc[protocol["target_ids"]].reset_index().to_csv(inputs / "targets.csv", index=False)
    train.loc[train.label == 1, ["source_id", "target_id"]].to_csv(
        inputs / "positives.csv", index=False
    )

    for split in protocol["split_source_ids"]:
        part = rows[rows.split == split].copy()
        part["row_id"] = [f"{split}-{i:09d}" for i in range(len(part))]
        part[["row_id", "source_id", "target_id"]].to_csv(
            evaluation / f"{split}_pairs.csv", index=False
        )
        part[["row_id", "label"]].to_csv(
            evaluation / f"{split}_labels.csv", index=False
        )

    write_json(
        args.output / "SPLIT_SUMMARY.json",
        {
            "dataset": protocol["dataset"],
            "query_split": query_split,
            "train_compounds": len(train_roster),
            "query_compounds": len(query_roster),
            "catalog_targets": len(catalog),
        },
    )
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
