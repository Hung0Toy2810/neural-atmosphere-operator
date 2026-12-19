from __future__ import annotations
from pathlib import Path
from typing import Sequence, overload
import numpy as np
import torch
from torch import Tensor


def _validate_latitudes_np(latitudes: np.ndarray) -> np.ndarray:
    values = np.asarray(latitudes, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("latitudes must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("latitudes must be finite")
    if np.any(np.abs(values) > 90.0):
        raise ValueError("latitudes must lie in [-90, 90] degrees")
    if values.size > 1:
        differences = np.diff(values)
        if not (np.all(differences > 0.0) or np.all(differences < 0.0)):
            raise ValueError("latitudes must be strictly monotonic")
    return values


def _latitude_cell_weights_np(latitudes: np.ndarray) -> np.ndarray:
    values = _validate_latitudes_np(latitudes)
    if values.size == 1:
        return np.ones(1, dtype=np.float64)
    edges = np.empty(values.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (values[:-1] + values[1:])
    edges[0] = values[0] + 0.5 * (values[0] - values[1])
    edges[-1] = values[-1] + 0.5 * (values[-1] - values[-2])
    edges = np.clip(edges, -90.0, 90.0)
    sin_edges = np.sin(np.deg2rad(edges))
    return np.abs(np.diff(sin_edges))


@overload
def latitude_cell_weights(latitudes: Tensor) -> Tensor: ...


@overload
def latitude_cell_weights(latitudes: np.ndarray | Sequence[float]) -> np.ndarray: ...


def latitude_cell_weights(
    latitudes: np.ndarray | Tensor | Sequence[float],
) -> np.ndarray | Tensor:
    if isinstance(latitudes, Tensor):
        output_dtype = (
            latitudes.dtype if latitudes.is_floating_point() else torch.float32
        )
        values_np = latitudes.detach().cpu().numpy()
        weights_np = _latitude_cell_weights_np(values_np)
        weights = torch.as_tensor(
            weights_np, device=latitudes.device, dtype=output_dtype
        )
        return weights / weights.mean()
    weights = _latitude_cell_weights_np(np.asarray(latitudes))
    weights = weights / weights.mean()
    return weights.astype(np.float32)


class AtmosphereNormalizer:

    def __init__(
        self,
        means: np.ndarray | Tensor | str | Path | None = None,
        stds: np.ndarray | Tensor | str | Path | None = None,
        normalize: bool = True,
    ) -> None:
        self.normalize_enabled = normalize
        self._means_np: np.ndarray | None = (
            self._to_numpy(means) if means is not None else None
        )
        self._stds_np: np.ndarray | None = (
            self._to_numpy(stds) if stds is not None else None
        )
        if normalize and (self._means_np is None or self._stds_np is None):
            raise ValueError("means and stds must be provided when normalize=True")
        if self._means_np is not None:
            self._means_np = self._as_channel_vector(self._means_np, "means")
        if self._stds_np is not None:
            self._stds_np = self._as_channel_vector(self._stds_np, "stds")
        if self._means_np is not None and (not np.all(np.isfinite(self._means_np))):
            raise ValueError("Means must be finite")
        if self._stds_np is not None:
            if not np.all(np.isfinite(self._stds_np)):
                raise ValueError("Standard deviations must be finite")
            if np.any(self._stds_np <= 0):
                raise ValueError("Standard deviations must be strictly positive")
        if (
            self._means_np is not None
            and self._stds_np is not None
            and (self._means_np.size != self._stds_np.size)
        ):
            raise ValueError("means and stds must contain the same number of channels")

    @staticmethod
    def _to_numpy(data: np.ndarray | Tensor | str | Path | None) -> np.ndarray | None:
        if data is None:
            return None
        if isinstance(data, (str, Path)):
            path = Path(data).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(f"Statistics file not found: {path}")
            return np.load(path, mmap_mode="r").astype(np.float32)
        if isinstance(data, Tensor):
            return data.detach().cpu().numpy().astype(np.float32)
        return np.asarray(data, dtype=np.float32)

    @staticmethod
    def _as_channel_vector(data: np.ndarray, name: str) -> np.ndarray:
        squeezed = np.squeeze(np.asarray(data, dtype=np.float32))
        if squeezed.ndim == 0:
            squeezed = squeezed.reshape(1)
        if squeezed.ndim != 1 or squeezed.size == 0:
            raise ValueError(
                f"{name} must be a channel vector or singleton-expanded vector, got shape {data.shape}"
            )
        return np.ascontiguousarray(squeezed)

    def _stats_for_channel_count(
        self, channel_count: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._means_np is None or self._stds_np is None:
            raise ValueError("Statistics are not initialized")
        if self._means_np.size != channel_count:
            raise ValueError(
                f"Expected {self._means_np.size} channels, received {channel_count}"
            )
        return (self._means_np, self._stds_np)

    @property
    def means(self) -> np.ndarray | None:
        return self._means_np

    @overload
    def normalize(self, values: Tensor) -> Tensor: ...

    @overload
    def normalize(self, values: np.ndarray) -> np.ndarray: ...

    def normalize(self, values: np.ndarray | Tensor) -> np.ndarray | Tensor:
        if (
            not self.normalize_enabled
            or self._means_np is None
            or self._stds_np is None
        ):
            return values
        if values.ndim < 3:
            raise ValueError("values must have shape [..., C, H, W]")
        means_np, stds_np = self._stats_for_channel_count(values.shape[-3])
        if isinstance(values, Tensor):
            broadcast_shape = (1,) * (values.ndim - 3) + (-1, 1, 1)
            means = torch.as_tensor(means_np, device=values.device, dtype=values.dtype)
            stds = torch.as_tensor(stds_np, device=values.device, dtype=values.dtype)
            means = means.view(broadcast_shape)
            stds = stds.view(broadcast_shape)
            return (values - means) / stds
        val_np = np.asarray(values, dtype=np.float32)
        means = means_np.reshape(-1, 1, 1)
        stds = stds_np.reshape(-1, 1, 1)
        return (val_np - means) / stds
