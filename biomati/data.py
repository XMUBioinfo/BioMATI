"""Bundle I/O and tensor checkpoint utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


PAIRS: list[tuple[int, int]] = [(i, j) for i in range(5) for j in range(i + 1, 5)]

SHAPES = {
    "source_features": (None, 768),
    "source_tokens": (None, 17, 768),
    "source_mask": (None, 17),
    "source_physchem": (None, 17, 10),
    "target_features": (None, 1280),
    "target_tokens": (None, 32, 128),
    "target_mask": (None, 32),
    "target_physchem": (None, 32, 11),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def component_name(left: int, right: int) -> str:
    left, right = sorted((int(left), int(right)))
    if left < 0 or right > 4 or left == right:
        raise ValueError("Expected two distinct fold indices in [0, 4]")
    return f"pair_{left}_{right}"


def save_checkpoint(record: dict, path: str | Path) -> None:
    """Save model weights as .safetensors with JSON metadata."""
    out = Path(path)
    if out.suffix != ".safetensors" or out.exists():
        raise ValueError(f"Expected a new .safetensors checkpoint path, got {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata = {k: v for k, v in record.items() if k != "state_dict"}
    encoded = json.dumps(metadata, allow_nan=False, sort_keys=True)
    state = record["state_dict"]
    if not state or any(
        not isinstance(k, str) or not isinstance(v, torch.Tensor)
        for k, v in state.items()
    ):
        raise ValueError("state_dict must map tensor names to torch.Tensor values")
    tensors = {k: v.detach().cpu().contiguous().clone() for k, v in state.items()}
    save_file(tensors, str(out), metadata={"biomati_metadata": encoded})


def load_checkpoint(path: str | Path) -> dict:
    """Load a .safetensors checkpoint and its JSON metadata."""
    ckpt = Path(path)
    if ckpt.suffix != ".safetensors":
        raise ValueError(f"Expected a .safetensors checkpoint file, got {ckpt}")
    with safe_open(str(ckpt), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        record = json.loads(meta.get("biomati_metadata", "{}"))
        if not isinstance(record, dict) or "state_dict" in record:
            raise ValueError("Invalid checkpoint metadata")
        record["state_dict"] = {key: handle.get_tensor(key) for key in handle.keys()}
    return record


class Bundle:
    """Prepared multi-modal feature bundle for BioMATI training and inference."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        if not (self.root / "arrays").is_dir():
            raise FileNotFoundError(f"Missing arrays directory under {self.root}")
        manifest_path = self.root / "BUNDLE_MANIFEST.json"
        if manifest_path.is_file():
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            self.manifest = {}

    def array(self, name: str, *, mmap: bool = True) -> np.ndarray:
        path = self.root / "arrays" / f"{name}.npy"
        return np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)

    def train_arrays(self) -> dict[str, np.ndarray]:
        values = {name: self.array(name) for name in SHAPES}
        n_sources = len(values["source_features"])
        n_targets = len(values["target_features"])
        for name, shape in SHAPES.items():
            row_count = n_sources if name.startswith("source") else n_targets
            expected = (row_count, *shape[1:])
            if values[name].shape != expected:
                raise RuntimeError(f"{name}: {values[name].shape} != {expected}")
        return values

    def test_arrays(self) -> dict[str, np.ndarray]:
        targets = {
            name: self.array(name)
            for name in (
                "target_features",
                "target_tokens",
                "target_mask",
                "target_physchem",
            )
        }
        sources = {
            name: self.array(f"test_{name}")
            for name in (
                "source_features",
                "source_tokens",
                "source_mask",
                "source_physchem",
            )
        }
        return {**sources, **targets}

    def positives(self) -> list[list[int]]:
        path = self.root / "metadata" / "positives.json"
        values = json.loads(path.read_text(encoding="utf-8"))
        return [[int(x) for x in row] for row in values]

    def folds(self) -> np.ndarray:
        return self.array("folds", mmap=False).astype(np.int64)

    def source_ids(self) -> np.ndarray:
        return self.array("source_ids", mmap=False).astype(str)

    def test_source_ids(self) -> np.ndarray:
        return self.array("test_source_ids", mmap=False).astype(str)

    def target_ids(self) -> np.ndarray:
        return self.array("target_ids", mmap=False).astype(str)
