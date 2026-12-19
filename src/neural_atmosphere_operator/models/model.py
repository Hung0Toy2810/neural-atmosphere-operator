from __future__ import annotations
from typing import cast
from torch_harmonics.examples.models.sfno import SphericalFourierNeuralOperatorNet
import torch
from torch import Tensor, nn
from configs.model_config import AtmosphereModelConfig
from .transforms import stabilize_sht_constants


def _build_sfno(config: AtmosphereModelConfig) -> nn.Module:
    model = SphericalFourierNeuralOperatorNet(
        img_size=config.img_size,
        operator_type=config.operator_type,
        grid=config.grid,
        grid_internal=config.grid_internal,
        scale_factor=config.scale_factor,
        in_chans=config.in_channels,
        out_chans=config.out_channels,
        embed_dim=config.embed_dim,
        num_layers=config.num_layers,
        activation_function=config.activation_function,
        use_mlp=config.use_mlp,
        mlp_ratio=config.mlp_ratio,
        drop_rate=config.drop_rate,
        drop_path_rate=config.drop_path_rate,
        normalization_layer=config.normalization_layer,
        hard_thresholding_fraction=config.hard_thresholding_fraction,
        use_complex_kernels=config.use_complex_kernels,
        pos_embed=cast(bool, False if config.pos_embed == "none" else "lat"),
        big_skip=False,
    )
    if config.stabilize_sht_constants:
        stabilize_sht_constants(model)
    return model


class AtmosphereNeuralOperator(nn.Module):

    def __init__(self, config: AtmosphereModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or AtmosphereModelConfig()
        self.backbone = _build_sfno(self.config)
        scale = (
            torch.ones(self.config.out_channels, dtype=torch.float32)
            if self.config.tendency_scale is None
            else torch.tensor(self.config.tendency_scale, dtype=torch.float32)
        )
        self.register_buffer("tendency_scale", scale.view(1, -1, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        expected = (self.config.in_channels, *self.config.img_size)
        if x.ndim != 4 or x.shape[1:] != expected:
            raise ValueError(
                f"Expected input [B, {expected[0]}, {expected[1]}, {expected[2]}]"
            )
        tendency = self.backbone(x)
        if tendency.shape != x.shape:
            raise RuntimeError(f"Unexpected SFNO output shape: {tuple(tendency.shape)}")
        if not self.config.use_residual_connection:
            return tendency
        return x + tendency * self.tendency_scale.to(
            device=tendency.device, dtype=tendency.dtype
        )

    def rollout(self, x: Tensor, steps: int = 1) -> list[Tensor]:
        if steps < 1:
            raise ValueError("steps must be positive")
        predictions = []
        for _ in range(steps):
            x = self(x)
            predictions.append(x)
        return predictions
