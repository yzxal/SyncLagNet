"""
DARN（Dual Attention Refinement Network）对比基线。

统一接口：输入 ``(B, C, T)``，前向返回 ``{"features", "logits"}``；
``features`` 为 GlobalEncoder 展平后的潜向量，``logits`` 为 LazyLinear 分类头。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from .external import backbone


class DARNNet(nn.Module):
    """
    Parameters
    ----------
    n_channels, n_times :
        EEG 形状 ``(B, n_channels, n_times)``（如 64×1000）。
    fs :
        采样率，用于 DARN 第一层时间卷积核长 ``fs/2``（M3CV 常用 250）。
    out_channels, D, eeg_groups :
        DARN 宽度；需满足 ``out_channels * D`` 能被 ``2 * eeg_groups`` 整除。
    """

    def __init__(
        self,
        n_channels: int = 64,
        n_times: int = 1000,
        n_classes: int = 20,
        *,
        fs: int = 250,
        out_channels: int = 8,
        D: int = 2,
        eeg_groups: int = 2,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times
        self.n_classes = n_classes
        self.fs = fs
        self.darn_out_ch = out_channels * D

        if self.darn_out_ch % (2 * eeg_groups) != 0:
            raise ValueError(
                f"out_channels*D={self.darn_out_ch} 须能被 2*eeg_groups={2 * eeg_groups} 整除"
            )

        input_size = (in_channels, n_channels, n_times)
        implementation = backbone("darnnet", "network")
        self.darn = implementation.DARN(
            in_channels=in_channels,
            out_channels=out_channels,
            D=D,
            fs=fs,
            num_ch=n_channels,
            eeg_groups=eeg_groups,
            input_size=input_size,
        )
        self.encoder = implementation.GlobalEncoder_EEGNet(nfeatl=self.darn_out_ch)
        self.classifier = nn.LazyLinear(n_classes)

        with torch.no_grad():
            d = torch.zeros(1, n_channels, n_times)
            feat = self._encode(d)
            self.feature_dim = int(feat.shape[1])

    def _to_4d(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            return x.unsqueeze(1)
        if x.dim() == 4 and x.size(1) == 1:
            return x
        raise ValueError(f"期望 x 为 (B,C,T) 或 (B,1,C,T)，得到 {tuple(x.shape)}")

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x4 = self._to_4d(x)
        h = self.darn(x4)
        return self.encoder(h)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.dim() == 3 and x.size(1) != self.n_channels:
            raise ValueError(f"期望通道数 {self.n_channels}，得到 {x.size(1)}")
        features = self._encode(x)
        logits = self.classifier(features)
        return {"features": features, "logits": logits}
