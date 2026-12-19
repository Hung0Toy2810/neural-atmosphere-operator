from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np

SUBMISSION_ROOT = Path(__file__).resolve().parents[3]
G0 = 9.80665
DISPLAY_CHANNELS = {
    "Z500": ("geopotential@500hPa", 1.0 / G0, "gpm"),
    "T850": ("temperature@850hPa", 1.0, "K"),
    "T2M": ("2m_temperature", 1.0, "K"),
    "U10": ("10m_u_component_of_wind", 1.0, "m s^-1"),
    "V10": ("10m_v_component_of_wind", 1.0, "m s^-1"),
    "MSLP": ("mean_sea_level_pressure", 0.01, "hPa"),
    "Q850": ("specific_humidity@850hPa", 1000.0, "g kg^-1"),
    "U850": ("u_component_of_wind@850hPa", 1.0, "m s^-1"),
    "V850": ("v_component_of_wind@850hPa", 1.0, "m s^-1"),
}


def sha256(path: Path, block_size: int = 8388608) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choose_indices(length: int, maximum: int | None) -> list[int]:
    if maximum is None or maximum >= length:
        return list(range(length))
    if maximum < 1:
        raise ValueError("max-samples must be positive")
    return np.linspace(0, length - 1, maximum, dtype=int).tolist()


def combine_results(output):
    import math

    protocol = json.loads((output / "protocol.json").read_text())
    for name in ("metrics_priority", "metrics_all_channels", "metrics_aggregate"):
        rows = []
        for month in protocol["months"]:
            status = json.loads((output / month / "progress.json").read_text())
            if (
                not status["complete"]
                or status["completed"] != protocol["samples_per_month"]
            ):
                raise ValueError(f"Incomplete evaluation: {month}")
            with (output / month / (name + ".csv")).open(newline="") as handle:
                rows.extend(
                    (dict(month=month, **row) for row in csv.DictReader(handle))
                )
        write_csv(output / (name + "_all_months.csv"), rows)
    summary = []
    for method in ("model", "persistence", "training_climatology"):
        for hours in (6, 12, 24, 72, 120, 168):
            selected = [
                row
                for row in rows
                if row["method"] == method and float(row["lead_hours"]) == hours
            ]
            count = sum((int(row["samples"]) for row in selected))
            mse = (
                sum(
                    (
                        float(row["normalized_mse"]) * int(row["samples"])
                        for row in selected
                    )
                )
                / count
            )
            acc = (
                sum(
                    (
                        float(row["normalized_acc"]) * int(row["samples"])
                        for row in selected
                    )
                )
                / count
            )
            summary.append(
                dict(
                    method=method,
                    lead_hours=hours,
                    samples=count,
                    normalized_mse=mse,
                    normalized_rmse=math.sqrt(mse),
                    normalized_acc=acc,
                )
            )
    write_csv(output / "summary_by_lead.csv", summary)
