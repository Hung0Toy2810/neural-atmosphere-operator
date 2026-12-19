from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .runtime import statistics_signature


def validate_global_grid(dataset) -> None:
    lat, lon = (dataset.latitudes, dataset.longitudes)
    if not np.allclose(lat, np.linspace(90, -90, len(lat)), atol=0.0001, rtol=0):
        raise ValueError(
            "SFNO requires a global north-to-south equiangular latitude grid"
        )
    if not np.isclose(float(lon[1] - lon[0]) * len(lon), 360, atol=0.0001):
        raise ValueError("SFNO longitude grid must cover exactly 360 degrees")
    if any((not unit.strip() for unit in dataset.channel_units)):
        raise ValueError("Missing physical channel units")


def validate_statistics_bundle(dataset, paths: dict[str, Path], time_step: int) -> dict:
    metadata_path = paths["means"].expanduser().resolve().parent / "stats.json"
    if not metadata_path.is_file():
        raise ValueError(
            "stats.json is required; recompute train-only statistics with preprocess.py"
        )
    metadata = json.loads(metadata_path.read_text())
    expected = {
        "first_time": dataset.first_time,
        "last_time": dataset.last_time,
        "channels": list(dataset.channel_names),
        "channel_units": list(dataset.channel_units),
        "cadence_hours": dataset.cadence_hours,
        "latitude": dataset.latitudes.tolist(),
        "longitude": dataset.longitudes.tolist(),
        "spatial_weighting": "spherical_latitude_cell_area",
        "time_difference_step": time_step,
    }
    if metadata.get("statistics_version") != 4:
        raise ValueError(
            "Statistics bundle requires version 4 with artifact hashes; recompute statistics"
        )
    mismatch = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatch:
        raise ValueError(
            "Normalization metadata does not match training: " + ", ".join(mismatch)
        )
    for name, path in paths.items():
        if statistics_signature(path)["sha256"] != metadata.get("artifacts", {}).get(
            name
        ):
            raise ValueError(f"Statistics bundle hash mismatch: {name}")
    return metadata
