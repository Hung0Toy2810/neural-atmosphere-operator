from __future__ import annotations
from configs.download_data_config import PRESSURE_VARIABLES
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from typing import cast
import torch
from torch import Tensor, nn
from neural_atmosphere_operator.data.normalization import latitude_cell_weights

_GRAPHCAST_SURFACE_CHANNEL_WEIGHTS = {
    "10m_u_component_of_wind": 0.1,
    "10m_v_component_of_wind": 0.1,
    "2m_temperature": 1.0,
    "surface_pressure": 0.1,
    "mean_sea_level_pressure": 0.1,
    "total_column_water_vapour": 0.1,
}


def standardized_tendency_scale(
    normalization_stds: Tensor | Sequence[float],
    time_difference_stds: Tensor | Sequence[float],
) -> Tensor:
    global_stds = torch.as_tensor(normalization_stds, dtype=torch.float32).flatten()
    delta_stds = torch.as_tensor(time_difference_stds, dtype=torch.float32).flatten()
    if global_stds.shape != delta_stds.shape or global_stds.numel() == 0:
        raise ValueError("State and time-difference statistics must share a shape")
    if (
        not torch.isfinite(global_stds).all()
        or not torch.isfinite(delta_stds).all()
        or (global_stds <= 0).any()
        or (delta_stds <= 0).any()
    ):
        raise ValueError(
            "State and time-difference statistics must be finite and positive"
        )
    return delta_stds / global_stds


def graphcast_channel_weights(channel_names: Sequence[str]) -> Tensor:
    if not channel_names:
        raise ValueError("channel_names cannot be empty")
    pressure_groups: dict[str, list[tuple[int, float]]] = {}
    weights = torch.zeros(len(channel_names), dtype=torch.float32)
    for index, name in enumerate(channel_names):
        surface_weight = _GRAPHCAST_SURFACE_CHANNEL_WEIGHTS.get(name)
        if surface_weight is not None:
            weights[index] = surface_weight
            continue
        if "@" not in name:
            raise ValueError(f"No deterministic loss weight is defined for {name!r}")
        variable, level_label = name.rsplit("@", 1)
        if variable not in PRESSURE_VARIABLES or not level_label.endswith("hPa"):
            raise ValueError(f"Invalid pressure-level channel {name!r}")
        try:
            pressure = float(level_label[:-3])
        except ValueError as error:
            raise ValueError(f"Invalid pressure-level channel {name!r}") from error
        if pressure <= 0:
            raise ValueError(f"Pressure level must be positive in {name!r}")
        pressure_groups.setdefault(variable, []).append((index, pressure))
    for channels in pressure_groups.values():
        pressure_sum = sum((pressure for _, pressure in channels))
        for index, pressure in channels:
            weights[index] = pressure / pressure_sum
    if (weights <= 0).any():
        raise ValueError("Every channel must receive a positive loss weight")
    return weights / weights.sum()


def _uncached_latitude_weights(
    prediction: Tensor, latitudes: Tensor | Sequence[float] | None, eps: float
) -> Tensor:
    height = prediction.shape[-2]
    coordinate_dtype = (
        torch.float32 if prediction.device.type == "mps" else torch.float64
    )
    if latitudes is None:
        coordinate = torch.linspace(
            90.0, -90.0, height, device=prediction.device, dtype=coordinate_dtype
        )
    elif isinstance(latitudes, Tensor):
        coordinate = latitudes.to(device=prediction.device)
    else:
        coordinate = torch.as_tensor(
            latitudes, device=prediction.device, dtype=coordinate_dtype
        )
    if coordinate.ndim != 1 or coordinate.numel() != height:
        raise ValueError(f"latitudes must be one-dimensional with length {height}")
    weights = latitude_cell_weights(coordinate).to(
        device=prediction.device, dtype=prediction.dtype
    )
    return (weights / weights.mean().clamp_min(eps)).view(1, 1, height, 1)


_AREA_CACHE = OrderedDict()


def _normalized_latitude_weights(prediction, latitudes, eps):
    if isinstance(latitudes, Tensor) and latitudes.is_inference():
        return _uncached_latitude_weights(prediction, latitudes, eps)
    if isinstance(latitudes, Tensor):
        key = (
            id(latitudes),
            latitudes._version,
            prediction.shape[-2],
            str(prediction.device),
            prediction.dtype,
            eps,
        )
        owner = weakref.ref(latitudes)
    else:
        coordinates = (
            None if latitudes is None else tuple((float(v) for v in latitudes))
        )
        key = (
            coordinates,
            prediction.shape[-2],
            str(prediction.device),
            prediction.dtype,
            eps,
        )
        owner = None
    cached = _AREA_CACHE.get(key)
    if cached is not None and (owner is None or cached[0]() is latitudes):
        _AREA_CACHE.move_to_end(key)
        return cached[1]
    with torch.inference_mode(False):
        value = _uncached_latitude_weights(prediction, latitudes, eps)
    _AREA_CACHE[key] = (owner, value)
    if len(_AREA_CACHE) > 32:
        _AREA_CACHE.popitem(last=False)
    return value


def latitude_weighted_mse(
    prediction: Tensor,
    target: Tensor,
    latitudes: Tensor | Sequence[float] | None = None,
    *,
    channel_weights: Tensor | Sequence[float] | None = None,
    eps: float = 1e-08,
) -> Tensor:
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            f"prediction and target must share shape [B, C, H, W], got {prediction.shape} vs {target.shape}"
        )
    weights = _normalized_latitude_weights(prediction, latitudes, eps)
    squared_error = (prediction - target).square()
    per_channel = (squared_error * weights).mean(dim=(0, 2, 3))
    if channel_weights is None:
        return per_channel.mean()
    channel_weight_tensor = torch.as_tensor(
        channel_weights, device=prediction.device, dtype=prediction.dtype
    ).flatten()
    if channel_weight_tensor.numel() != prediction.shape[1]:
        raise ValueError(
            f"channel_weights must contain exactly {prediction.shape[1]} values"
        )
    if (
        not torch.isfinite(channel_weight_tensor).all()
        or (channel_weight_tensor < 0).any()
    ):
        raise ValueError("channel_weights must be finite and non-negative")
    if channel_weight_tensor.sum() <= 0:
        raise ValueError("channel_weights must contain a positive value")
    return torch.sum(per_channel * channel_weight_tensor)


class StandardizedTendencyLoss(nn.Module):

    def __init__(
        self,
        tendency_scale: Tensor | Sequence[float],
        channel_weights: Tensor | Sequence[float],
        latitudes: Tensor | Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        scale = torch.as_tensor(tendency_scale, dtype=torch.float32).flatten()
        weights = torch.as_tensor(channel_weights, dtype=torch.float32).flatten()
        if scale.numel() == 0 or scale.shape != weights.shape:
            raise ValueError("tendency_scale and channel_weights must share a shape")
        if (
            not torch.isfinite(scale).all()
            or not torch.isfinite(weights).all()
            or (scale <= 0).any()
            or (weights < 0).any()
            or (weights.sum() <= 0)
        ):
            raise ValueError("Loss scales and weights must be finite and valid")
        self.register_buffer("tendency_scale", scale.view(1, -1, 1, 1))
        self.register_buffer("channel_weights", weights)
        self.latitudes = latitudes

    def per_channel(self, prediction: Tensor, target: Tensor) -> Tensor:
        if prediction.shape != target.shape or prediction.ndim != 4:
            raise ValueError("prediction and target must share shape [B, C, H, W]")
        scale = cast(Tensor, self.tendency_scale).to(prediction)
        if scale.shape[1] != prediction.shape[1]:
            raise ValueError("tendency_scale must align with prediction channels")
        area = _normalized_latitude_weights(prediction, self.latitudes, 1e-08)
        standardized_error = (prediction - target) / scale
        return (standardized_error.square() * area).mean(dim=(0, 2, 3))

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        per_channel = self.per_channel(prediction, target)
        weights = cast(Tensor, self.channel_weights).to(prediction)
        return torch.sum(per_channel * weights)
