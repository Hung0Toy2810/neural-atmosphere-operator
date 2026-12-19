from __future__ import annotations
import hashlib
import json
import os
import random
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, ContextManager
import numpy as np
import torch
from torch import Tensor
from configs.model_config import AtmosphereModelConfig
from neural_atmosphere_operator.data.loader import (
    AtmosphereDatasetConfig,
    AtmosphereZarrDataset,
    create_data_loader,
)
from neural_atmosphere_operator.models.model import AtmosphereNeuralOperator


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    if device.type == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps" and (not torch.backends.mps.is_available()):
        raise RuntimeError("MPS was requested but is unavailable")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device type: {device.type}")
    return device


def amp_context(
    device: torch.device, enabled: bool, dtype_name: str
) -> ContextManager[Any]:
    if not enabled or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def move_batch(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        for key, value in batch.items()
    }


def build_loader(
    paths,
    split,
    *,
    batch_size,
    num_workers,
    means_path,
    stds_path,
    generator=None,
    pin_memory=True,
):
    start, end = paths.split_time_range(split)
    config = AtmosphereDatasetConfig(
        data_path=paths.dataset_paths(split),
        means_path=means_path,
        stds_path=stds_path,
        start_time=start,
        end_time=end,
    )
    dataset = AtmosphereZarrDataset(config)
    if (
        str(dataset.times[0].astype("datetime64[D]")) != start
        or str(dataset.times[-1].astype("datetime64[D]")) != end
    ):
        dataset.close()
        raise ValueError(f"Incomplete {split} interval: {start}..{end}")
    loader = create_data_loader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    return (loader, dataset)


def build_model(
    config: AtmosphereModelConfig, device: torch.device
) -> AtmosphereNeuralOperator:
    return AtmosphereNeuralOperator(config).to(device)


def model_config_from_dict(values: dict[str, Any]) -> AtmosphereModelConfig:
    copied = dict(values)
    disabled = {
        "forcing_mode": "none",
        "corrector_hidden_channels": 0,
        "corrector_depth": 2,
        "initialization": "torch_harmonics_native",
    }
    for key, expected in disabled.items():
        value = copied.pop(key, expected)
        if value != expected:
            raise ValueError(f"Unsupported Stage 1 checkpoint setting: {key}={value}")
    if "img_size" in copied:
        copied["img_size"] = tuple(copied["img_size"])
    if copied.get("tendency_scale") is not None:
        copied["tendency_scale"] = tuple(copied["tendency_scale"])
    return AtmosphereModelConfig(**copied)


def config_dict(config: AtmosphereModelConfig) -> dict[str, Any]:
    return asdict(config)


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def dataset_signature(dataset: AtmosphereZarrDataset) -> dict[str, Any]:
    inventory = hashlib.sha256()
    metadata_stats: list[dict[str, int | str]] = []
    for path in dataset.data_paths:
        metadata_candidates = (
            path / "zarr.json",
            path / ".zmetadata",
            path / ".zgroup",
        )
        metadata = next((item for item in metadata_candidates if item.exists()), None)
        stat = metadata.stat() if metadata is not None else path.stat()
        metadata_stats.append(
            {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        )
        inventory.update(f"store:{path}\n".encode())
        for item in sorted(path.rglob("*")):
            if item.is_file():
                payload_stat = item.stat()
                inventory.update(
                    f"{item.relative_to(path)}:{payload_stat.st_size}:{payload_stat.st_mtime_ns}\n".encode()
                )
    return {
        "path": str(dataset.data_path) if len(dataset.data_paths) == 1 else None,
        "paths": [str(path) for path in dataset.data_paths],
        "metadata": metadata_stats,
        "payload_inventory_sha256": inventory.hexdigest(),
        "timesteps": dataset.total_timesteps,
        "first_time": dataset.first_time,
        "last_time": dataset.last_time,
        "cadence_hours": dataset.cadence_hours,
        "spatial_shape": dataset.spatial_shape,
        "channels": dataset.channel_names,
        "channel_units": dataset.channel_units,
        "samples": len(dataset),
        "sample_indices_sha256": hashlib.sha256(
            dataset.sample_indices.tobytes()
        ).hexdigest(),
        "latitude": dataset.latitudes.tolist(),
        "longitude": dataset.longitudes.tolist(),
    }


def statistics_signature(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            digest.update(block)
    stat = resolved.stat()
    return {"path": str(resolved), "size": stat.st_size, "sha256": digest.hexdigest()}
