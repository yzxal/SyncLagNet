"""
FBCNet（Mane et al. 2021，改编自 https://github.com/ravikiran-mane/FBCNet）。

- 输入 ``(B, n_bands, n_channels, n_times)``（与 ``01_preprocess_multiband`` 的 ``(N,4,C,T)`` 对齐）。
- SCB + LogVar 时间聚合 + 线性分类头；**无 LogSoftmax**。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .fbmsnet import (
    Conv2dWithConstraint,
    LinearWithConstraint,
    LogVarLayer,
    Swish,
)


class FBCNet(nn.Module):
    """FBCNet：每频段空间卷积 + 对数方差时间聚合。"""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        *,
        n_bands: int = 4,
        m: int = 32,
        stride_factor: int = 4,
        do_weight_norm: bool = True,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)
        self.n_bands = int(n_bands)
        self.m = int(m)
        self.stride_factor = int(stride_factor)
        self.do_weight_norm = bool(do_weight_norm)

        if self.n_times % self.stride_factor != 0:
            raise ValueError(
                f"n_times ({self.n_times}) 须能被 stride_factor ({self.stride_factor}) 整除"
            )

        self.scb = nn.Sequential(
            Conv2dWithConstraint(
                self.n_bands,
                self.m * self.n_bands,
                (self.n_channels, 1),
                groups=self.n_bands,
                max_norm=2.0,
                do_weight_norm=self.do_weight_norm,
                padding=0,
            ),
            nn.BatchNorm2d(self.m * self.n_bands),
            Swish(),
        )
        self.temporal_layer = LogVarLayer(dim=3)
        feat_dim = self._infer_linear_in_features()
        self.feature_dim = int(feat_dim)
        self.last_layer = LinearWithConstraint(
            feat_dim,
            self.n_classes,
            max_norm=0.5,
            do_weight_norm=self.do_weight_norm,
        )

    def _encode_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.scb(x)
        n_t = h.shape[3]
        if n_t % self.stride_factor != 0:
            raise ValueError(
                f"时间维 {n_t} 须能被 stride_factor={self.stride_factor} 整除，"
                f"得到 shape={tuple(h.shape)}"
            )
        h = h.reshape(*h.shape[0:2], self.stride_factor, n_t // self.stride_factor)
        h = self.temporal_layer(h)
        return torch.flatten(h, start_dim=1)

    def _infer_linear_in_features(self) -> int:
        with torch.no_grad():
            d = torch.ones(1, self.n_bands, self.n_channels, self.n_times)
            f = self._encode_features(d)
            return int(f.shape[1])

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.dim() != 4:
            raise ValueError(f"期望 (B, n_bands, C, T)，得到 {tuple(x.shape)}")
        if x.size(1) != self.n_bands:
            raise ValueError(f"期望 n_bands={self.n_bands}，得到 {x.size(1)}")
        if x.size(2) != self.n_channels or x.size(3) != self.n_times:
            raise ValueError(
                f"期望 (B,{self.n_bands},{self.n_channels},{self.n_times})，"
                f"得到 {tuple(x.shape)}"
            )
        feats = self._encode_features(x)
        logits = self.last_layer(feats)
        return {"features": feats, "logits": logits}
