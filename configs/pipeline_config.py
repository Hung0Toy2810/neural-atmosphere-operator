from __future__ import annotations
from dataclasses import dataclass, field
import os
from pathlib import Path
from configs.download_data_config import (
    DEFAULT_DATASET_FILENAME,
    HISTORICAL_DATASET_FILENAME,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATA_ROOT = Path(
    os.environ.get("NAO_DATA_DIR", PROJECT_ROOT / "data" / "dataset")
).expanduser()


@dataclass(frozen=True, slots=True)
class DataPaths:
    root: Path = field(default_factory=lambda: LOCAL_DATA_ROOT)

    @property
    def dataset(self) -> Path:
        return self.root / DEFAULT_DATASET_FILENAME

    @property
    def historical_dataset(self) -> Path:
        return self.root / HISTORICAL_DATASET_FILENAME

    def dataset_paths(self, split: str) -> tuple[Path, ...]:
        if split == "train":
            return (self.historical_dataset, self.dataset)
        if split in {"valid", "test"}:
            return (self.dataset,)
        raise ValueError(f"Unknown split: {split}")

    def split_time_range(self, split: str) -> tuple[str, str]:
        ranges = {
            "train": ("1983-01-01", "2018-12-31"),
            "valid": ("2019-01-01", "2019-12-31"),
            "test": ("2020-01-01", "2020-12-31"),
        }
        try:
            return ranges[split]
        except KeyError as error:
            raise ValueError(f"Unknown split: {split}") from error

    @property
    def means(self) -> Path:
        return PROJECT_ROOT / "data/stats/means.npy"

    @property
    def stds(self) -> Path:
        return PROJECT_ROOT / "data/stats/stds.npy"
