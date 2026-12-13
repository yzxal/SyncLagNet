"""
EEGNet（ARL / Lawhern et al. Keras 版结构的 PyTorch 实现）。

与 ``EEGModels.EEGNet`` 一致：Block1 为 ``Conv2D(1×kern)`` + ``DepthwiseConv2D(C×1, D)``
+ ``AvgPool(1×4)``；Block2 为 ``SeparableConv2D(1×16)`` + ``AvgPool(1×8)``；
分类为 ``Dense(nb_classes)`` + ``max_norm``。

- 输入：``(B, n_channels, n_times)``，内部为 ``(B, 1, Chans, Samples)``。
- ``features``：展平向量（与 Keras ``Flatten`` 后、``Dense`` 前一致），供 S2 余弦。
- ``logits``：无 softmax，供 ``CrossEntropyLoss``。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _LinearMaxNorm(nn.Linear):
    """Keras ``Dense(..., kernel_constraint=max_norm(max_norm))``：逐行 L2 限幅后再线性层。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        max_norm: float = 0.25,
        bias: bool = True,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.max_norm = float(max_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if self.max_norm > 0:
            n = w.norm(2, dim=1, keepdim=True).clamp(min=1e-8)
            scale = torch.clamp(self.max_norm / n, max=1.0)
            w = w * scale
        return F.linear(x, w, self.bias)


class EEGNet(nn.Module):
    """EEGNet-8,2 风格（默认 F1=8, D=2, F2=F1*D）。"""

    def __init__(
        self,
        n_channels: int = 64,
        n_times: int = 1000,
        n_classes: int = 20,
        *,
        fs: int | None = 250,
        dropout: float = 0.5,
        kern_length: int | None = None,
        F1: int = 8,
        D: int = 2,
        F2: int | None = None,
        norm_rate: float = 0.25,
        spatial_dropout: bool = False,
        feature_dim: int | None = None,
    ) -> None:
        """
        Parameters
        ----------
        kern_length
            第一时间卷积核长度。``None`` 且提供 ``fs`` 时用 ``max(8, fs // 2)``（与 ARL 说明一致）。
        spatial_dropout
            ``True`` 时用 ``Dropout2d``（类 Keras ``SpatialDropout2D``），否则 ``Dropout``。
        feature_dim
            兼容旧参数；本结构下 **忽略**，``self.feature_dim`` 为展平维数。
        """
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)
        self.fs = int(fs) if fs is not None else 250
        self.dropout_p = float(dropout)
        self.F1 = int(F1)
        self.D = int(D)
        self.F2 = int(F2 if F2 is not None else F1 * D)
        self.norm_rate = float(norm_rate)

        if kern_length is None:
            kl = max(8, self.fs // 2)
        else:
            kl = int(kern_length)
        self.kern_length = kl

        self.conv_temporal = nn.Conv2d(
            1, self.F1, (1, self.kern_length), padding="same", bias=False
        )
        self.bn1 = nn.BatchNorm2d(self.F1)
        self.depthwise = nn.Conv2d(
            self.F1,
            self.F1 * self.D,
            (self.n_channels, 1),
            groups=self.F1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(self.F1 * self.D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.sep_dw = nn.Conv2d(
            self.F1 * self.D,
            self.F1 * self.D,
            (1, 16),
            groups=self.F1 * self.D,
            padding="same",
            bias=False,
        )
        self.sep_pw = nn.Conv2d(self.F1 * self.D, self.F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(self.F2)
        self.pool2 = nn.AvgPool2d((1, 8))

        if spatial_dropout:
            self.drop1 = nn.Dropout2d(self.dropout_p)
            self.drop2 = nn.Dropout2d(self.dropout_p)
        else:
            self.drop1 = nn.Dropout(self.dropout_p)
            self.drop2 = nn.Dropout(self.dropout_p)

        with torch.no_grad():
            flat = self._infer_flat_dim()
        self.feature_dim = int(flat)
        self.classifier = _LinearMaxNorm(
            self.feature_dim, self.n_classes, max_norm=self.norm_rate, bias=True
        )

    def _infer_flat_dim(self) -> int:
        z = torch.zeros(1, 1, self.n_channels, self.n_times)
        z = self._encode(z)
        return int(z.reshape(1, -1).size(1))

    def _to_conv_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            if x.size(1) != self.n_channels:
                raise ValueError(
                    f"期望 x 为 (B, C, T) 且 C={self.n_channels}，得到 {tuple(x.shape)}"
                )
            return x.unsqueeze(1)
        if x.dim() == 4 and x.size(1) == 1:
            return x
        raise ValueError(f"期望 (B, C, T) 或 (B, 1, C, T)，得到 {tuple(x.shape)}")

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """``(B,1,C,T)`` → flatten 前。"""
        x = self.conv_temporal(x)
        x = self.bn1(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)

        x = self.sep_dw(x)
        x = self.sep_pw(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)
        return x

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self._to_conv_input(x)
        if x.size(2) != self.n_channels:
            raise ValueError(
                f"期望空间维为 n_channels={self.n_channels}，得到 {tuple(x.shape)}"
            )
        h = self._encode(x).reshape(x.size(0), -1)
        logits = self.classifier(h)
        return {"features": h, "logits": logits}
