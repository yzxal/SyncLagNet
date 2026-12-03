"""
Schirrmeister et al. Shallow ConvNet / ShallowFBCSPNet（Braindecode）的纯 PyTorch 实现。

结构：时间/空间可拆分卷积 → BN → ``square`` → 平均池化 → ``safe_log`` → Dropout
→ 时间维分类卷积。输入 ``(B, n_channels, n_times)``，内部转为 ``(B, 1, T, C)``。

- 不按原版末尾 ``LogSoftmax``：S1 用 ``CrossEntropyLoss``，输出 **logits**。
- ``features``：分类卷积之前的特征图展平。
- ``final_conv_length``：默认根据 ``n_times`` 在前向推断机上自动算出（等价原版 ``"auto"``）。
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
from torch.nn import init


class _Expression(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)


def _transpose_to_bc01(x: torch.Tensor) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError(f"期望 (B, C, T)，得到 {tuple(x.shape)}")
    return x.unsqueeze(-1).permute(0, 3, 2, 1).contiguous()


def _square(x: torch.Tensor) -> torch.Tensor:
    return x * x


def _safe_log(x: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.clamp(x, min=1e-6))


def _squeeze_classifier_output(x: torch.Tensor) -> torch.Tensor:
    assert x.size(3) == 1
    x = x[:, :, :, 0]
    if x.size(2) == 1:
        x = x[:, :, 0]
    return x


class ShallowConvNet(nn.Module):
    """Shallow ConvNet（ShallowFBCSPNet），默认超参与 Braindecode / 论文一致。"""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        *,
        n_filters_time: int = 40,
        filter_time_length: int = 25,
        n_filters_spat: int = 40,
        pool_time_length: int = 75,
        pool_time_stride: int = 15,
        pool_mode: str = "mean",
        split_first_layer: bool = True,
        batch_norm: bool = True,
        batch_norm_alpha: float = 0.1,
        drop_prob: float = 0.5,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)
        self.drop_prob = float(drop_prob)
        self.split_first_layer = bool(split_first_layer)
        self.batch_norm = bool(batch_norm)
        self.batch_norm_alpha = float(batch_norm_alpha)

        if pool_mode not in ("mean", "max"):
            raise ValueError(f"pool_mode 须为 mean 或 max，得到 {pool_mode}")
        pool_class = nn.AvgPool2d if pool_mode == "mean" else nn.MaxPool2d

        layers: OrderedDict[str, nn.Module] = OrderedDict()
        layers["dimshuffle"] = _Expression(_transpose_to_bc01)

        if split_first_layer:
            layers["conv_time"] = nn.Conv2d(
                1,
                n_filters_time,
                (filter_time_length, 1),
                stride=1,
            )
            layers["conv_spat"] = nn.Conv2d(
                n_filters_time,
                n_filters_spat,
                (1, self.n_channels),
                stride=1,
                bias=not batch_norm,
            )
            n_filters_conv = n_filters_spat
        else:
            layers["conv_time"] = nn.Conv2d(
                self.n_channels,
                n_filters_time,
                (filter_time_length, 1),
                stride=1,
                bias=not batch_norm,
            )
            n_filters_conv = n_filters_time

        if batch_norm:
            layers["bnorm"] = nn.BatchNorm2d(
                n_filters_conv,
                momentum=batch_norm_alpha,
                affine=True,
                eps=1e-5,
            )

        layers["conv_nonlin"] = _Expression(_square)
        layers["pool"] = pool_class(
            kernel_size=(pool_time_length, 1),
            stride=(pool_time_stride, 1),
        )
        layers["pool_nonlin"] = _Expression(_safe_log)
        layers["drop"] = nn.Dropout(p=self.drop_prob)

        self.encoder = nn.Sequential(layers)

        with torch.no_grad():
            dummy = torch.zeros(1, self.n_channels, self.n_times)
            enc_out = self.encoder(dummy)
            _, _, n_out_time, w_tail = enc_out.shape
            assert w_tail == 1
            final_conv_length = int(n_out_time)

        self.feature_dim = int(n_filters_conv * final_conv_length * w_tail)

        self.conv_classifier = nn.Conv2d(
            n_filters_conv,
            n_classes,
            (final_conv_length, 1),
            bias=True,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        m = self.encoder
        init.xavier_uniform_(m.conv_time.weight, gain=1)
        if m.conv_time.bias is not None:
            init.constant_(m.conv_time.bias, 0)
        if self.split_first_layer:
            init.xavier_uniform_(m.conv_spat.weight, gain=1)
            if m.conv_spat.bias is not None:
                init.constant_(m.conv_spat.bias, 0)
        if self.batch_norm:
            init.constant_(m.bnorm.weight, 1)
            init.constant_(m.bnorm.bias, 0)

        init.xavier_uniform_(self.conv_classifier.weight, gain=1)
        init.constant_(self.conv_classifier.bias, 0)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.dim() != 3:
            raise ValueError(f"期望 (B, C, T)，得到 {tuple(x.shape)}")
        if x.size(1) != self.n_channels or x.size(2) != self.n_times:
            raise ValueError(
                f"期望形状 (B, {self.n_channels}, {self.n_times})，得到 {tuple(x.shape)}"
            )

        h = self.encoder(x)
        feats = h.reshape(h.size(0), -1)
        logits_4d = self.conv_classifier(h)
        logits = _squeeze_classifier_output(logits_4d)
        return {"features": feats, "logits": logits}
