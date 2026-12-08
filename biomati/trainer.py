"""Estimator training and catalog scoring routines for BioMATI."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from .data import Bundle, component_name, save_checkpoint
from .model import (
    BioMATI,
    global_auxiliary_losses,
    local_independence_loss,
    local_reconstruction_losses,
)
from .utility import (
    LEARNING_RATE,
    STEPS,
    WEIGHT_DECAY,
    learning_rate,
    multiplicity_weighted_catalog_loss,
    set_seed,
)


def tensorize(
    arrays: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    dtypes = {
        "source_features": torch.float32,
        "source_tokens": torch.float16,
        "source_mask": torch.bool,
        "source_physchem": torch.float32,
        "target_features": torch.float32,
        "target_tokens": torch.float16,
        "target_mask": torch.bool,
        "target_physchem": torch.float32,
    }
    return {
        name: torch.as_tensor(np.asarray(value), dtype=dtypes[name], device=device)
        for name, value in arrays.items()
    }


def forward_batch(
    model: BioMATI,
    source_index: torch.Tensor,
    data: dict[str, torch.Tensor],
    anchor: torch.Tensor,
    *,
    step: int,
    total_steps: int,
    training_noise: bool,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    return model(
        data["source_features"].index_select(0, source_index),
        data["target_features"],
        data["source_tokens"].index_select(0, source_index),
        data["source_mask"].index_select(0, source_index),
        data["source_physchem"].index_select(0, source_index),
        data["target_tokens"],
        data["target_mask"],
        data["target_physchem"],
        anchor.index_select(0, source_index),
        step=step,
        total_steps=total_steps,
        training_noise=training_noise,
        generator=generator,
    )


def score_arrays(
    model: BioMATI,
    arrays: dict[str, np.ndarray],
    anchor_values: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 32,
    total_steps: int = STEPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute neural complete and global-only scores over a query set."""
    data = tensorize(arrays, device)
    anchor = torch.as_tensor(np.asarray(anchor_values), dtype=torch.float32, device=device)
    semantic: list[np.ndarray] = []
    global_only: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(anchor), batch_size):
            stop = min(start + batch_size, len(anchor))
            index = torch.arange(start, stop, dtype=torch.long, device=device)
            payload = forward_batch(
                model,
                index,
                data,
                anchor,
                step=total_steps,
                total_steps=total_steps,
                training_noise=False,
            )
            semantic.append(payload["semantic"].float().cpu().numpy())
            global_only.append(payload["semantic_global_only"].float().cpu().numpy())
    return (
        np.concatenate(semantic).astype(np.float32),
        np.concatenate(global_only).astype(np.float32),
    )


def train_estimator(
    bundle: Bundle,
    support_dir: Path,
    exclude_folds: tuple[int, int],
    output: Path,
    *,
    device: str = "cuda:0",
    seed: int = 43,
    steps: int = STEPS,
    batch_size: int = 32,
    score_batch_size: int = 32,
    log_every: int = 100,
) -> dict:
    """Train one leave-two-fold-out BioMATI estimator and save OOF/test scores."""
    left, right = sorted(map(int, exclude_folds))
    pair_name = component_name(left, right)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    started = time.perf_counter()
    folds = bundle.folds()
    training = np.flatnonzero((folds != left) & (folds != right))
    excluded = np.flatnonzero((folds == left) | (folds == right))
    if np.intersect1d(training, excluded).size or len(training) + len(excluded) != len(folds):
        raise RuntimeError("Invalid leave-two-fold partition")

    positives_all = bundle.positives()
    positives = [positives_all[int(idx)] for idx in training]
    arrays_np = bundle.train_arrays()
    pair_support = Path(support_dir) / pair_name
    anchor_np = np.load(pair_support / "anchor_train.npy", mmap_mode="r", allow_pickle=False)
    anchor_test = np.load(pair_support / "anchor_test.npy", mmap_mode="r", allow_pickle=False)
    if anchor_np.shape != (len(folds), len(arrays_np["target_features"])):
        raise RuntimeError("Reference score matrix shape mismatch")

    dev = torch.device(device)
    set_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=(dev.type == "cpu"))

    data = tensorize(arrays_np, dev)
    anchor = torch.as_tensor(np.asarray(anchor_np), dtype=torch.float32, device=dev)
    model = BioMATI().to(dev)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=dev)
    generator.manual_seed(seed + 975)

    positions = np.arange(len(training), dtype=np.int64)
    order = rng.permutation(positions)
    cursor = 0
    trace: list[dict] = []

    model.train()
    for step in range(1, steps + 1):
        if cursor + batch_size > len(order):
            order = rng.permutation(positions)
            cursor = 0
        local = order[cursor : cursor + batch_size]
        cursor += batch_size

        abs_idx = torch.as_tensor(training[local], dtype=torch.long, device=dev)
        batch_pos = [positives[int(idx)] for idx in local]
        optimizer.zero_grad(set_to_none=True)

        payload = forward_batch(
            model,
            abs_idx,
            data,
            anchor,
            step=step,
            total_steps=steps,
            training_noise=True,
            generator=generator,
        )
        complete = multiplicity_weighted_catalog_loss(payload["semantic"].float(), batch_pos)
        prefix = multiplicity_weighted_catalog_loss(payload["prefix"].float(), batch_pos)
        leaf = multiplicity_weighted_catalog_loss(payload["leaf"].float(), batch_pos)
        local_loss = multiplicity_weighted_catalog_loss(payload["local"].float(), batch_pos)
        g_rec, g_ind = global_auxiliary_losses(payload)
        l_rec, l_phys = local_reconstruction_losses(
            payload,
            data["target_tokens"],
            data["target_physchem"],
            data["target_mask"],
        )
        l_ind = local_independence_loss(payload, data["target_mask"])
        loss = (
            complete
            + 0.25 * prefix
            + 0.25 * leaf
            + 0.25 * local_loss
            + 0.1 * g_rec
            + 0.1 * g_ind
            + 0.1 * l_rec
            + 0.05 * l_phys
            + 0.1 * l_ind
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).detach().cpu())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm at step {step}")

        rate = learning_rate(step, steps)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.step()

        if step == 1 or step == steps or step % log_every == 0:
            record = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "complete_loss": float(complete.detach().cpu()),
                "global_prefix_loss": float(prefix.detach().cpu()),
                "global_leaf_loss": float(leaf.detach().cpu()),
                "local_catalog_loss": float(local_loss.detach().cpu()),
                "learning_rate": rate,
                "grad_norm_pre_clip": grad_norm,
                "residual_scale": float(payload["residual_scale"].detach().cpu()),
                "local_scale": float(payload["local_scale"].detach().cpu()),
            }
            trace.append(record)
            print(
                f"[{pair_name}] step={step}/{steps} loss={record['loss']:.4f} "
                f"complete={record['complete_loss']:.4f} "
                f"res={record['residual_scale']:.3f} loc={record['local_scale']:.3f}",
                flush=True,
            )

    output.mkdir(parents=True, exist_ok=False)
    ckpt_path = output / f"biomati_step{steps}.safetensors"
    save_checkpoint(
        {
            "excluded_folds": [left, right],
            "seed": int(seed),
            "steps": int(steps),
            "target_ids": bundle.target_ids().tolist(),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    trace_path = output / "TRAIN_TRACE.csv"
    with trace_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)

    excluded_arrays = {
        name: value[excluded] if name.startswith("source") else value
        for name, value in arrays_np.items()
    }
    oof_sem, oof_global = score_arrays(
        model,
        excluded_arrays,
        np.asarray(anchor_np[excluded]),
        dev,
        batch_size=score_batch_size,
        total_steps=steps,
    )
    np.savez_compressed(
        output / "OOF_SCORES.npz",
        excluded_source_indices=excluded.astype(np.int64),
        semantic=oof_sem,
        global_only=oof_global,
    )

    test_sem, test_global = score_arrays(
        model,
        bundle.test_arrays(),
        np.asarray(anchor_test),
        dev,
        batch_size=score_batch_size,
        total_steps=steps,
    )
    np.savez_compressed(
        output / "TEST_SCORES.npz",
        semantic=test_sem,
        global_only=test_global,
    )

    return {
        "component": pair_name,
        "steps": int(steps),
        "seed": int(seed),
        "runtime_seconds": float(time.perf_counter() - started),
    }
