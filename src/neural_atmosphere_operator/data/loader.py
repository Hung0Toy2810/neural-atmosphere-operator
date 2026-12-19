from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict
import numpy as np
import torch
import xarray as xr
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from .normalization import AtmosphereNormalizer
from configs.download_data_config import channel_names as configured_channel_names


class AtmosphereSample(TypedDict):
    input: Tensor
    target: Tensor


@dataclass(frozen=True, slots=True)
class AtmosphereDatasetConfig:
    data_path: str | Path | tuple[str | Path, ...]
    means_path: str | Path | np.ndarray | Tensor | None = None
    stds_path: str | Path | np.ndarray | Tensor | None = None
    start_time: str | None = None
    end_time: str | None = None
    drop_file_cache: bool = True

    def __post_init__(self) -> None:
        if self.start_time and self.end_time and (self.start_time > self.end_time):
            raise ValueError("start_time must not be later than end_time")

    @property
    def channel_count(self) -> int:
        return len(self.channel_names)

    @property
    def channel_names(self) -> tuple[str, ...]:
        return configured_channel_names()


class AtmosphereZarrDataset(Dataset[AtmosphereSample]):
    data_paths: tuple[Path, ...]
    data_path: Path

    def __init__(self, config: AtmosphereDatasetConfig) -> None:
        self.config = config
        configured_paths = (
            config.data_path
            if isinstance(config.data_path, tuple)
            else (config.data_path,)
        )
        if not configured_paths:
            raise ValueError("At least one dataset path is required")
        self.data_paths = tuple(
            (Path(path).expanduser().resolve() for path in configured_paths)
        )
        self.data_path = self.data_paths[0]
        missing = [path for path in self.data_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Dataset path not found: {missing[0]}")
        self.normalizer = AtmosphereNormalizer(
            means=config.means_path, stds=config.stds_path, normalize=True
        )
        assert self.normalizer.means is not None
        if self.normalizer.means.size != config.channel_count:
            raise ValueError(
                f"Normalization statistics must contain exactly {config.channel_count} channels"
            )
        self._inspect_dataset()
        self._worker_ds: xr.Dataset | None = None
        self._worker_sources: tuple[xr.Dataset, ...] = ()

    def _open_dataset(self) -> tuple[xr.Dataset, tuple[xr.Dataset, ...]]:
        sources = tuple(
            (xr.open_zarr(str(path), consolidated=True) for path in self.data_paths)
        )
        if len(sources) == 1:
            combined = sources[0]
        else:
            try:
                combined = xr.concat(
                    sources,
                    dim="time",
                    data_vars="minimal",
                    coords="minimal",
                    compat="equals",
                    join="exact",
                    combine_attrs="override",
                )
            except Exception:
                for source in sources:
                    source.close()
                raise
        return (self._select_time_range(combined), sources)

    @staticmethod
    def _close_dataset(dataset: xr.Dataset, sources: tuple[xr.Dataset, ...]) -> None:
        dataset.close()
        for source in sources:
            if source is not dataset:
                source.close()

    def _inspect_dataset(self) -> None:
        ds, sources = self._open_dataset()
        try:
            if "state" not in ds:
                raise ValueError(
                    "Dataset must contain the canonical flattened 71-channel state"
                )
            if set(ds.state.dims) != {"time", "channel", "latitude", "longitude"}:
                raise ValueError(
                    "state dimensions must be time/channel/latitude/longitude"
                )
            stored_channels = tuple((str(value) for value in ds.channel.values))
            if stored_channels != self.config.channel_names:
                raise ValueError(
                    "Stored state channels do not match the 71-channel contract"
                )
            self.channel_units = self._string_channel_coordinate(
                ds, "channel_units", stored_channels, fallback=""
            )
            self.channel_long_names = self._string_channel_coordinate(
                ds, "channel_long_name", stored_channels, fallback=""
            )
            self.channel_source_variables = self._string_channel_coordinate(
                ds, "channel_source_variable", stored_channels, fallback=""
            )
            if "channel_pressure_level_hpa" in ds.coords:
                pressure_levels = np.asarray(
                    ds["channel_pressure_level_hpa"].values, dtype=np.float32
                )
                if pressure_levels.shape != (len(stored_channels),):
                    raise ValueError(
                        "channel_pressure_level_hpa must align with channel"
                    )
                self.channel_pressure_levels_hpa = tuple(
                    (float(value) for value in pressure_levels)
                )
            else:
                self.channel_pressure_levels_hpa = (float("nan"),) * len(
                    stored_channels
                )
            source = str(ds.attrs.get("source", ""))
            if (
                source.startswith("gs://weatherbench2/")
                and int(ds.attrs.get("regridding_version", -1)) != 2
            ):
                raise ValueError(
                    "WeatherBench2 state store uses an unaudited regridding version; regenerate it with the current downloader"
                )
            for coordinate in ("time", "latitude", "longitude"):
                if coordinate not in ds.coords:
                    raise ValueError(
                        f"Dataset is missing required coordinate {coordinate!r}"
                    )
            self.total_timesteps = len(ds.time)
            time_values = np.asarray(ds.time.values)
            if self.total_timesteps < 2:
                raise ValueError("Dataset must contain at least two timesteps")
            all_latitudes = np.asarray(ds.latitude.values)
            all_longitudes = np.asarray(ds.longitude.values)
            self.first_time = str(time_values[0])
            self.last_time = str(time_values[-1])
            if not np.issubdtype(time_values.dtype, np.datetime64):
                raise ValueError("ERA5 time coordinate must use datetime64 values")
            time_nanoseconds = time_values.astype("datetime64[ns]").astype(np.int64)
            time_differences = np.diff(time_nanoseconds)
            if not np.all(time_differences > 0):
                raise ValueError("Time coordinates must be strictly increasing")
            if not np.all(time_differences == time_differences[0]):
                raise ValueError("Time coordinates must have a regular cadence")
            self.cadence_hours = float(time_differences[0] / 3600000000000)
            self.cadence_nanoseconds = int(time_differences[0])
            if not np.isfinite(self.cadence_hours) or self.cadence_hours <= 0:
                raise ValueError("Time cadence must be positive")
            self.times = time_values.astype("datetime64[ns]").copy()
            self._source_times = tuple(
                (
                    np.asarray(source.time.values).astype("datetime64[ns]")
                    for source in sources
                )
            )
            self._source_last_times = np.asarray(
                [values[-1] for values in self._source_times], dtype="datetime64[ns]"
            )
            if not np.all(np.isfinite(all_latitudes)) or not np.all(
                np.isfinite(all_longitudes)
            ):
                raise ValueError("Latitude and longitude coordinates must be finite")
            if len(all_latitudes) < 3 or len(all_longitudes) < 4:
                raise ValueError("Grid is too small for spherical forecasting")
            latitude_steps = np.diff(all_latitudes.astype(np.float64))
            longitude_steps = np.diff(all_longitudes.astype(np.float64))
            if not (np.all(latitude_steps > 0) or np.all(latitude_steps < 0)):
                raise ValueError("Latitude coordinates must be strictly monotonic")
            if not np.all(longitude_steps > 0):
                raise ValueError("Longitude coordinates must be strictly increasing")
            if not np.allclose(
                np.abs(latitude_steps),
                np.abs(latitude_steps[0]),
                rtol=1e-05,
                atol=1e-06,
            ):
                raise ValueError("SFNO requires regularly spaced latitudes")
            if not np.allclose(
                longitude_steps, longitude_steps[0], rtol=1e-05, atol=1e-06
            ):
                raise ValueError("SFNO requires regularly spaced longitudes")
        finally:
            self._close_dataset(ds, sources)
        full_h, full_w = (len(all_latitudes), len(all_longitudes))
        self.spatial_shape = (full_h, full_w)
        self.latitudes = np.asarray(all_latitudes, dtype=np.float32).copy()
        self.longitudes = np.asarray(all_longitudes, dtype=np.float32).copy()
        self.sample_count = self.total_timesteps - 1
        self.sample_indices = np.arange(self.sample_count, dtype=np.int64)

    @staticmethod
    def _string_channel_coordinate(
        ds: xr.Dataset, name: str, channels: tuple[str, ...], *, fallback: str
    ) -> tuple[str, ...]:
        if name not in ds.coords:
            return (fallback,) * len(channels)
        values = tuple((str(value) for value in ds[name].values))
        if len(values) != len(channels):
            raise ValueError(f"{name} must align with the channel dimension")
        return values

    def _get_dataset(self) -> xr.Dataset:
        if self._worker_ds is None:
            self._worker_ds, self._worker_sources = self._open_dataset()
        return self._worker_ds

    def _select_time_range(self, ds: xr.Dataset) -> xr.Dataset:
        if self.config.start_time is None and self.config.end_time is None:
            return ds
        return ds.sel(time=slice(self.config.start_time, self.config.end_time))

    @property
    def channel_names(self) -> tuple[str, ...]:
        return self.config.channel_names

    def close(self) -> None:
        worker_dataset = getattr(self, "_worker_ds", None)
        if worker_dataset is not None:
            self._close_dataset(worker_dataset, self._worker_sources)
            self._worker_ds = None
            self._worker_sources = ()

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return self.sample_count

    def _read_timestep_channels(self, ds: xr.Dataset, t_idx: int) -> np.ndarray:
        h, w = self.spatial_shape
        payload_ds = ds
        payload_index = t_idx
        source_index = 0
        if self._worker_sources:
            timestamp = self.times[t_idx]
            source_index = int(
                np.searchsorted(self._source_last_times, timestamp, side="left")
            )
            if source_index >= len(self._worker_sources):
                raise IndexError(f"Timestamp {timestamp} is outside the source shards")
            source_times = self._source_times[source_index]
            payload_index = int(np.searchsorted(source_times, timestamp, side="left"))
            if (
                payload_index >= len(source_times)
                or source_times[payload_index] != timestamp
            ):
                raise IndexError(
                    f"Timestamp {timestamp} is missing from its source shard"
                )
            payload_ds = self._worker_sources[source_index]
        values = np.asarray(
            payload_ds["state"]
            .transpose("time", "channel", "latitude", "longitude")
            .isel(time=payload_index, latitude=slice(0, h), longitude=slice(0, w)),
            dtype=np.float32,
        )
        if self.config.drop_file_cache:
            chunk_path = (
                self.data_paths[source_index] / "state" / f"{payload_index}.0.0.0"
            )
            if chunk_path.is_file():
                descriptor = os.open(chunk_path, os.O_RDONLY)
                try:
                    posix_fadvise = getattr(os, "posix_fadvise", None)
                    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
                    if posix_fadvise is not None and dontneed is not None:
                        posix_fadvise(descriptor, 0, 0, dontneed)
                finally:
                    os.close(descriptor)
        return values

    def __getitem__(self, index: int) -> AtmosphereSample:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(
                f"Index {index} out of bounds for dataset of length {len(self)}"
            )
        ds = self._get_dataset()
        state = self.normalizer.normalize(self._read_timestep_channels(ds, index))
        target = self.normalizer.normalize(self._read_timestep_channels(ds, index + 1))
        return {
            "input": torch.from_numpy(np.ascontiguousarray(state, dtype=np.float32)),
            "target": torch.from_numpy(
                np.ascontiguousarray(target[None], dtype=np.float32)
            ),
        }


def create_data_loader(
    dataset, *, batch_size, shuffle, num_workers, pin_memory, generator=None
):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        multiprocessing_context="spawn" if num_workers > 0 else None,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=False,
        prefetch_factor=1 if num_workers > 0 else None,
        persistent_workers=False,
        generator=generator,
    )
