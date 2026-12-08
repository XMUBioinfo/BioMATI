#!/usr/bin/env python3
"""Prepare multi-modal MolFormer and ESM2 feature bundles from split CSV files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from biomati.data import Bundle, write_json
from biomati.preprocess import (
    compress_target_regions,
    molecule_views,
    multiscale_target_regions,
    source_physchem,
    target_physchem,
)

HF_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
DEFAULT_ENCODERS = {
    "molformer": (
        "ibm/MoLFormer-XL-both-10pct",
        "7b12d946c181a37f6012b9dc3b002275de070314",
    ),
    "esm2": (
        "facebook/esm2_t33_650M_UR50D",
        "08e4846e537177426273712802403f7ba8261b6c",
    ),
}


def read_inputs(
    train_path: Path,
    query_path: Path,
    target_path: Path,
    positive_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[list[int]]]:
    from rdkit import Chem

    train = pd.read_csv(train_path, dtype={"source_id": str, "canonical_smiles": str})
    query = pd.read_csv(query_path, dtype=str)
    targets = pd.read_csv(target_path, dtype=str)

    train_required = {"source_id", "canonical_smiles", "fold"}
    query_required = {"source_id", "canonical_smiles"}
    optional = {"encoder_smiles", "encoder_smiles_policy"}

    if not train_required <= set(train.columns) or set(train.columns) - train_required - optional:
        raise ValueError("train.csv must have source_id, canonical_smiles, fold")
    if not query_required <= set(query.columns) or set(query.columns) - query_required - optional:
        raise ValueError("queries.csv must have source_id, canonical_smiles (no labels)")
    if set(targets.columns) != {"target_id", "fasta"}:
        raise ValueError("targets.csv must have columns target_id, fasta")

    for frame, key in ((train, "source_id"), (query, "source_id"), (targets, "target_id")):
        if frame.empty or frame.isna().any().any() or frame[key].duplicated().any():
            raise ValueError(f"Invalid or duplicate entries in {key} table")

    canonical_sets = []
    valid_policies = ("raw", "canonical_identity", "canonical_roundtrip", "verbatim")
    for frame in (train, query):
        canonical = []
        for text in frame.canonical_smiles:
            mol = Chem.MolFromSmiles(text)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {text!r}")
            canonical.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
        if len(set(canonical)) != len(canonical):
            raise ValueError("Duplicate canonical SMILES under different identifiers")

        if "encoder_smiles" not in frame:
            frame["encoder_smiles"] = frame.canonical_smiles
        if "encoder_smiles_policy" not in frame:
            frame["encoder_smiles_policy"] = "verbatim"
        if not frame.encoder_smiles_policy.isin(valid_policies).all():
            raise ValueError("Unsupported encoder_smiles_policy value")

        encoded = []
        zipped = zip(canonical, frame.encoder_smiles, frame.encoder_smiles_policy)
        for identity, text, policy in zipped:
            mol = Chem.MolFromSmiles(str(text))
            if mol is None:
                raise ValueError(f"Invalid encoder SMILES: {text!r}")
            roundtrip = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            if roundtrip != identity:
                raise ValueError("encoder_smiles disagrees with canonical_smiles")
            encoded.append(roundtrip if policy == "canonical_roundtrip" else str(text))
        frame["encoder_smiles"] = encoded
        canonical_sets.append(set(canonical))

    if canonical_sets[0] & canonical_sets[1] or set(train.source_id) & set(query.source_id):
        raise ValueError("Training and query compound sets overlap")
    if not train.fold.isin(range(5)).all() or set(train.fold) != set(range(5)):
        raise ValueError("Training folds must span integers 0..4")
    if (targets.fasta.str.len() == 0).any() or targets.fasta.str.contains(r"\s").any():
        raise ValueError("FASTA column must contain unwrapped nonempty protein sequences")

    pos = pd.read_csv(positive_path, dtype=str)
    if set(pos.columns) != {"source_id", "target_id"} or pos.isna().any().any():
        raise ValueError("positives.csv must have columns source_id, target_id")
    if not set(pos.source_id) <= set(train.source_id):
        raise ValueError("Positive records reference unknown training compounds")
    if not set(pos.target_id) <= set(targets.target_id):
        raise ValueError("Positive records reference unknown catalog targets")

    target_index = {tid: idx for idx, tid in enumerate(targets.target_id)}
    lookup: dict[str, list[int]] = {sid: [] for sid in train.source_id}
    for sid, tid in pos.itertuples(index=False, name=None):
        lookup[sid].append(target_index[tid])
    positives = [lookup[sid] for sid in train.source_id]
    if any(not row for row in positives):
        raise ValueError("Every training query must have at least one positive target")
    return train, query, targets, positives


def local_smiles(frame: pd.DataFrame) -> list[str]:
    from rdkit import Chem

    return [
        Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=True)
        for s in frame.canonical_smiles
    ]


def load_encoder(
    source: str | Path,
    kind: str,
    device: torch.device,
    revision: str | None = None,
):
    from transformers import AutoModel, AutoTokenizer

    text = str(source)
    candidate = Path(text)
    extra = {"deterministic_eval": True} if kind == "molformer" else {}
    if candidate.exists():
        resolved = candidate.resolve()
        if not (resolved / "config.json").is_file():
            raise ValueError(f"Expected local HuggingFace snapshot at {resolved}")
        kwargs = dict(local_files_only=True, trust_remote_code=(kind == "molformer"))
        tokenizer = AutoTokenizer.from_pretrained(str(resolved), **kwargs)
        model = AutoModel.from_pretrained(str(resolved), **kwargs, **extra).to(device)
    elif HF_REPO_ID.fullmatch(text):
        default_repo, default_rev = DEFAULT_ENCODERS[kind]
        if revision is not None:
            rev = revision
        elif text == default_repo:
            rev = default_rev
        else:
            rev = None
        kwargs = dict(local_files_only=False, trust_remote_code=(kind == "molformer"))
        if rev is not None:
            kwargs["revision"] = rev
        tokenizer = AutoTokenizer.from_pretrained(text, **kwargs)
        model = AutoModel.from_pretrained(text, **kwargs, **extra).to(device)
    else:
        raise ValueError(f"Encoder path not found and not a Hugging Face repo ID: {text!r}")

    if kind == "molformer":
        if not hasattr(model, "get_head_mask"):

            def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
                return [None] * num_hidden_layers if head_mask is None else head_mask

            model.get_head_mask = MethodType(get_head_mask, model)

        for module in model.modules():
            rotary = getattr(module, "rotary_embeddings", None)
            if rotary is not None:
                dim = int(rotary.dim)
                idx = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
                inv = 1.0 / (float(rotary.base) ** (idx / dim))
                rotary.inv_freq = inv
                rotary._buffers["inv_freq"] = inv
                rotary._set_cos_sin_cache(
                    seq_len=int(rotary.max_position_embeddings),
                    device=device,
                    dtype=torch.float32,
                )

    model.eval().requires_grad_(False)
    return model, tokenizer


@torch.inference_mode()
def encode_global(
    texts: list[str],
    model,
    tokenizer,
    device: torch.device,
    kind: str,
    batch_size: int,
) -> np.ndarray:
    rows = []
    padding = "max_length" if kind == "molformer" else True
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start : start + batch_size],
            max_length=256,
            padding=padding,
            truncation=True,
            return_tensors="pt",
        )
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        if kind == "molformer" and getattr(out, "pooler_output", None) is not None:
            values = out.pooler_output
        else:
            mask = batch["attention_mask"].unsqueeze(-1).float()
            values = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1)
        rows.append(values.float().cpu().numpy())
    result = np.concatenate(rows).astype(np.float32)
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite encoder output")
    return result


@torch.inference_mode()
def encode_regions(
    sequence: str,
    model,
    tokenizer,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    for start in range(0, len(sequence), 1000):
        chunk = sequence[start : start + 1000]
        tokens = tokenizer(chunk, return_tensors="pt", add_special_tokens=True)
        tokens = {k: v.to(device) for k, v in tokens.items()}
        use_amp = device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            hidden = model(**tokens).last_hidden_state
        if hidden.shape[1] != len(chunk) + 2:
            raise ValueError("ESM2 token count disagrees with sequence chunk length")
        rows.append(hidden[0, 1 : 1 + len(chunk)].float().cpu().numpy())
    return multiscale_target_regions(np.concatenate(rows))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "queries", "targets", "positives", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument(
        "--molformer",
        default=DEFAULT_ENCODERS["molformer"][0],
        help="Hugging Face repo ID or local snapshot directory for MolFormer",
    )
    parser.add_argument(
        "--esm2",
        default=DEFAULT_ENCODERS["esm2"][0],
        help="Hugging Face repo ID or local snapshot directory for ESM2",
    )
    parser.add_argument(
        "--molformer-revision",
        default=None,
        help="Optional Hugging Face revision/commit for MolFormer",
    )
    parser.add_argument(
        "--esm2-revision",
        default=None,
        help="Optional Hugging Face revision/commit for ESM2",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--fixed-target-bundle",
        type=Path,
        help="Reuse frozen catalog features and PCA basis for new query compounds",
    )
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Provide a new output directory and positive batch size")

    train, query, targets, positives = read_inputs(
        args.train, args.queries, args.targets, args.positives
    )
    device = torch.device(args.device)
    torch.manual_seed(49650)
    np.random.seed(49650)

    output = args.output.resolve()
    (output / "arrays").mkdir(parents=True)
    arrays: dict[str, np.ndarray] = {}

    molformer, mol_tok = load_encoder(args.molformer, "molformer", device, args.molformer_revision)
    for prefix, frame in (("", train), ("test_", query)):
        texts = local_smiles(frame)
        views = [molecule_views(s) for s in texts]
        features = encode_global(
            frame.encoder_smiles.tolist(),
            molformer,
            mol_tok,
            device,
            "molformer",
            args.batch_size,
        )
        fragments = encode_global(
            [s for row in views for s in row[1:]],
            molformer,
            mol_tok,
            device,
            "molformer",
            args.batch_size,
        )
        tokens = np.zeros((len(texts), 17, 768), dtype=np.float16)
        mask = np.zeros((len(texts), 17), dtype=bool)
        tokens[:, 0] = features
        cursor = 0
        for idx, row in enumerate(views):
            count = len(row) - 1
            tokens[idx, 1 : count + 1] = fragments[cursor : cursor + count]
            mask[idx, : count + 1] = True
            cursor += count
        arrays[prefix + "source_features"] = features
        arrays[prefix + "source_tokens"] = tokens
        arrays[prefix + "source_mask"] = mask
        arrays[prefix + "source_physchem"] = np.stack([source_physchem(s) for s in texts])
        arrays[prefix + "source_ids"] = frame.source_id.to_numpy(dtype=str)

    del molformer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sequences = targets.fasta.tolist()
    seq_hashes = {
        tid: hashlib.sha256(seq.encode("utf-8")).hexdigest()
        for tid, seq in zip(targets.target_id, sequences)
    }

    if args.fixed_target_bundle:
        fixed = Bundle(args.fixed_target_bundle)
        expected = json.loads(
            (fixed.root / "metadata" / "target_sequence_sha256.json").read_text(encoding="utf-8")
        )
        if seq_hashes != expected or not np.array_equal(
            targets.target_id.to_numpy(dtype=str), fixed.target_ids()
        ):
            raise ValueError("Target catalog differs from fixed target bundle")
        for name in ("target_features", "target_tokens", "target_mask", "target_physchem"):
            arrays[name] = fixed.array(name, mmap=False)
        with np.load(fixed.root / "metadata" / "region_pca.npz", allow_pickle=False) as basis:
            mean, components = basis["mean"], basis["components"]
        bounds = np.load(fixed.root / "metadata" / "region_bounds.npy", allow_pickle=False)
    else:
        esm2, esm_tok = load_encoder(args.esm2, "esm2", device, args.esm2_revision)
        arrays["target_features"] = encode_global(
            sequences, esm2, esm_tok, device, "esm2", args.batch_size
        )
        raw = np.empty((len(sequences), 32, 1280), dtype=np.float16)
        mask = np.empty((len(sequences), 32), dtype=bool)
        bounds = np.empty((len(sequences), 32, 2), dtype=np.int32)
        for i, seq in enumerate(sequences):
            raw[i], mask[i], bounds[i] = encode_regions(seq, esm2, esm_tok, device)
            if (i + 1) % 200 == 0 or i + 1 == len(sequences):
                print(f"Encoded targets: {i + 1}/{len(sequences)}", flush=True)
        arrays["target_tokens"], mean, components = compress_target_regions(raw, mask)
        arrays["target_mask"] = mask
        arrays["target_physchem"] = np.stack(
            [target_physchem(s, b, m) for s, b, m in zip(sequences, bounds, mask)]
        )

    arrays["target_ids"] = targets.target_id.to_numpy(dtype=str)
    arrays["folds"] = train.fold.to_numpy(dtype=np.int8)

    for name, value in arrays.items():
        np.save(output / "arrays" / f"{name}.npy", value, allow_pickle=False)

    write_json(output / "metadata" / "positives.json", positives)
    write_json(output / "metadata" / "target_sequence_sha256.json", seq_hashes)
    np.savez(output / "metadata" / "region_pca.npz", mean=mean, components=components)
    np.save(output / "metadata" / "region_bounds.npy", bounds, allow_pickle=False)
    write_json(
        output / "BUNDLE_MANIFEST.json",
        {
            "counts": {
                "train_sources": len(train),
                "test_sources": len(query),
                "targets": len(targets),
            },
            "regional_pca_dim": 128,
            "region_precision": "fp16" if device.type == "cuda" else "fp32_cpu",
        },
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
