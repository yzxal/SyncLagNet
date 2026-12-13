"""Paper cohorts, input representations and frozen S1 partition indices."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .models import VARIANTS, build_model

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DATASETS = json.loads((CONFIGS / "datasets.json").read_text(encoding="utf-8"))
SETTINGS = json.loads((CONFIGS / "training.json").read_text(encoding="utf-8"))


def model_spec(name):
    if name in VARIANTS:
        return "synclagnet", "multiband"
    from .baselines import BASELINES, input_view
    if name not in BASELINES:
        raise ValueError(f"Unknown model {name!r}. Choices: {', '.join([*VARIANTS, *BASELINES])}")
    view = input_view(name)
    return "baseline", "ifnet2band" if view == "ifnet" else view


def make_model(name, dataset):
    info = DATASETS[dataset]
    arguments = (name, info["channels"], 4 * info["sampling_rate"],
                 info["classes"], info["sampling_rate"])
    if name in VARIANTS:
        return build_model(*arguments)
    from .baselines import build_baseline
    return build_baseline(*arguments)


def load_session(directory, dataset, session, view):
    """Open one prepared session without loading the full EEG array into memory."""
    directory = Path(directory)
    info = DATASETS[dataset]
    expected = info["sessions"][session]
    stem = "train" if session == "s1" else f"test_{session}"
    if session == "s2" and not (directory / f"X_{stem}.npy").is_file():
        stem = "test"  # Original single-query caches use this name.
    x = np.load(directory / f"X_{stem}.npy", mmap_mode="c", allow_pickle=False)
    y = np.load(directory / f"y_{stem}_identity.npy", allow_pickle=False)
    tasks = np.load(directory / f"y_{stem}_task.npy", allow_pickle=False)
    bands = {"single": (), "ifnet2band": (2,), "multiband": (4,)}[view]
    shape = (expected["segments"], *bands, info["channels"], info["sampling_rate"] * 4)
    if x.shape != shape or x.dtype != np.float32:
        raise ValueError(f"{dataset}/{session}/{view}: expected float32 {shape}, got {x.dtype} {x.shape}")
    for array, key in ((y, "identity_sha256"), (tasks, "task_sha256")):
        digest = hashlib.sha256(np.ascontiguousarray(array, dtype="<i8").tobytes()).hexdigest()
        if array.shape != (len(x),) or digest != expected[key]:
            raise ValueError(f"{dataset}/{session}: {key} differs from the paper cohort or row order")
    return x, y.astype(np.int64, copy=False)


def split_indices(dataset, seed):
    with np.load(CONFIGS / "splits" / f"{dataset}.npz", allow_pickle=False) as indices:
        return indices[f"train_{seed}"].astype(np.int64), indices[f"val_{seed}"].astype(np.int64)


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch installation.")
    return torch.device(name)
