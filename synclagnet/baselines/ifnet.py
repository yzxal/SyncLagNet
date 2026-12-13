"""
IFNet V1（Interactive Frequency CNN，Wang et al. TNSRE 2023）。

- 输入：``(B, n_bands, n_channels, n_times)``，默认 ``n_bands=2``（频段在 channel 维堆叠后进 Stem）。
- ``features``：Stem 输出展平后、分类 FC 之前；``logits``：无 softmax，供 ``CrossEntropyLoss``。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_


class _Conv(nn.Module):
    def __init__(
        self,
        conv: nn.Module,
        activation: nn.Module | None = None,
        bn: nn.BatchNorm1d | None = None,
    ):
        super().__init__()
        self.conv = conv
        self.activation = activation
        if bn is not None:
            self.conv.bias = None
        self.bn = bn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class _InterFre(nn.Module):
    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        out = sum(x)
        return F.gelu(out)


class _Stem(nn.Module):
    def __init__(
        self,
        in_planes: int,
        out_planes: int = 64,
        kernel_size: int = 63,
        patch_size: int = 125,
        radix: int = 2,
    ) -> None:
        super().__init__()
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.mid_planes = out_planes * radix
        self.kernel_size = kernel_size
        self.radix = radix

        self.sconv = _Conv(
            nn.Conv1d(self.in_planes, self.mid_planes, 1, bias=False, groups=radix),
            bn=nn.BatchNorm1d(self.mid_planes),
            activation=None,
        )

        self.tconv = nn.ModuleList()
        ks = kernel_size
        for _ in range(self.radix):
            self.tconv.append(
                _Conv(
                    nn.Conv1d(
                        self.out_planes,
                        self.out_planes,
                        ks,
                        1,
                        groups=self.out_planes,
                        padding=ks // 2,
                        bias=False,
                    ),
                    bn=nn.BatchNorm1d(self.out_planes),
                    activation=None,
                )
            )
            ks //= 2

        self.inter_fre = _InterFre()
        self.down_sampling = nn.AvgPool1d(patch_size, patch_size)
        self.dp = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.sconv(x)
        out = torch.split(out, self.out_planes, dim=1)
        out = [m(t) for t, m in zip(out, self.tconv)]
        out = self.inter_fre(out)
        out = self.down_sampling(out)
        return self.dp(out)


class IFNet(nn.Module):
    """IFNet V1 对比基线（包装为 ``ModelOutputDict``）。"""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        *,
        n_bands: int = 2,
        out_planes: int = 64,
        kernel_size: int = 63,
        radix: int = 2,
        patch_size: int = 125,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)
        self.n_bands = int(n_bands)
        self.out_planes = int(out_planes)
        self.kernel_size = int(kernel_size)
        self.radix = int(radix)
        self.patch_size = int(patch_size)

        if self.n_bands != self.radix:
            raise ValueError(f"n_bands ({self.n_bands}) 须与 radix ({self.radix}) 一致")
        if self.n_times % self.patch_size != 0:
            raise ValueError(
                f"n_times ({self.n_times}) 须能被 patch_size ({self.patch_size}) 整除"
            )

        stem_in = self.n_channels * self.radix
        self.stem = _Stem(
            stem_in,
            out_planes=self.out_planes,
            kernel_size=self.kernel_size,
            patch_size=self.patch_size,
            radix=self.radix,
        )
        fc_in = self.out_planes * (self.n_times // self.patch_size)
        self.feature_dim = int(fc_in)
        self.classifier = nn.Linear(fc_in, self.n_classes)
        self.apply(self._init_params)

    @staticmethod
    def _init_params(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
            trunc_normal_(m.weight, std=0.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _to_stem_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            if x.size(1) != self.n_bands:
                raise ValueError(
                    f"期望 (B, n_bands={self.n_bands}, C, T)，得到 {tuple(x.shape)}"
                )
            if x.size(2) != self.n_channels or x.size(3) != self.n_times:
                raise ValueError(
                    f"期望 (B,{self.n_bands},{self.n_channels},{self.n_times})，得到 {tuple(x.shape)}"
                )
            b, bands, c, t = x.shape
            return x.reshape(b, bands * c, t)
        if x.dim() == 3:
            expected_c = self.n_channels * self.radix
            if x.size(1) != expected_c or x.size(2) != self.n_times:
                raise ValueError(
                    f"期望 (B, {expected_c}, {self.n_times})，得到 {tuple(x.shape)}"
                )
            return x
        raise ValueError(
            f"期望 (B, n_bands, C, T) 或 (B, radix*C, T)，得到 {tuple(x.shape)}"
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self._to_stem_input(x)
        h = self.stem(x).flatten(1)
        logits = self.classifier(h)
        return {"features": h, "logits": logits}
