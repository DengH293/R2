"""Weights and training checkpoints for indoor and outdoor registration."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import torch


def checkpoint_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_model_weights(path: str | Path) -> tuple[dict, dict | None, int | None]:
    """Load a plain state dict or extract model weights from a training checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected a state dict or checkpoint: {path}")

    config = epoch = None
    raw_state = checkpoint
    if "model_state" in checkpoint or "model" in checkpoint:
        raw_state = checkpoint.get("model_state", checkpoint.get("model"))
        config = checkpoint.get("config")
        if config is not None and (
            not isinstance(config, dict) or not isinstance(config.get("model"), dict)
        ):
            raise ValueError(f"Invalid model configuration in {path}")
        if checkpoint.get("epoch") is not None:
            epoch = int(checkpoint["epoch"])

    if not isinstance(raw_state, dict) or not raw_state or not all(
        isinstance(k, str) and torch.is_tensor(v) for k, v in raw_state.items()
    ):
        raise ValueError(f"Invalid model state dict: {path}")
    state = {key.removeprefix("module."): value for key, value in raw_state.items()}
    if len(state) != len(raw_state):
        raise ValueError(f"Duplicate model keys after removing module prefix: {path}")
    return state, config, epoch


def save_checkpoints(
    directory: str | Path, state: dict, val_rr: float, best_val: float, best_epoch: int
) -> tuple[float, int]:
    """Save the latest state and update the best checkpoint on a strict RR gain."""
    directory = Path(directory)
    improved = 0.0 <= val_rr <= 1.0 and val_rr > best_val
    if improved:
        best_val, best_epoch = val_rr, state["epoch"]
    state.update(val_rr=val_rr, best_val=best_val, best_val_epoch=best_epoch)

    latest = directory / "latest.tmp"
    torch.save(state, latest)
    if improved:
        best = directory / "best_val.tmp"
        shutil.copyfile(latest, best)
        best.replace(directory / "best_val.pth")
    latest.replace(directory / "latest.pth")
    return best_val, best_epoch
