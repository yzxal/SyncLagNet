"""
FBMSNet（MixedConv 分支），改编自 Ravikiran Mane / Schirrmeister 线工作。

- 输入 ``(B, n_bands, n_channels, n_times)``（与本仓库多分频 ``(N,B,C,T)`` 对齐；默认 ``n_bands=4``）。
- 输出 ``{"features", "logits"}``；分类头 **无 LogSoftmax**（与 ``CrossEntropyLoss`` 一致）。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2dWithConstraint(nn.Conv2d):
    def __init__(
        self, *args, do_weight_norm: bool = True, max_norm: float = 1.0, **kwargs
    ):
        self.max_norm = max_norm
        self.do_weight_norm = do_weight_norm
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.do_weight_norm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super().forward(x)


class LinearWithConstraint(nn.Linear):
    def __init__(
        self, *args, do_weight_norm: bool = True, max_norm: float = 1.0, **kwargs
    ):
        self.max_norm = max_norm
        self.do_weight_norm = do_weight_norm
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.do_weight_norm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super().forward(x)


class VarLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.var(dim=self.dim, keepdim=True)


class LogVarLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log(torch.clamp(x.var(dim=self.dim, keepdim=True), 1e-6, 1e6))


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


def _is_static_pad(kernel_size, stride=1, dilation=1, **_):
    return stride == 1 and (dilation * (kernel_size - 1)) % 2 == 0


def _get_padding(kernel_size, stride=1, dilation=1, **_):
    if isinstance(kernel_size, tuple):
        kernel_size = max(kernel_size)
    return ((stride - 1) + dilation * (kernel_size - 1)) // 2


def _calc_same_pad(i: int, k: int, s: int, d: int) -> int:
    return max((-(i // -s) - 1) * s + (k - 1) * d + 1 - i, 0)


def _same_pad_arg(input_size, kernel_size, stride, dilation):
    ih, iw = input_size
    kh, kw = kernel_size
    pad_h = _calc_same_pad(ih, kh, stride[0], dilation[0])
    pad_w = _calc_same_pad(iw, kw, stride[1], dilation[1])
    return [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2]


def conv2d_same(
    x,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    stride: Tuple[int, int] = (1, 1),
    padding: Tuple[int, int] = (0, 0),
    dilation: Tuple[int, int] = (1, 1),
    groups: int = 1,
):
    ih, iw = x.size()[-2:]
    kh, kw = weight.size()[-2:]
    pad_h = _calc_same_pad(ih, kh, stride[0], dilation[0])
    pad_w = _calc_same_pad(iw, kw, stride[1], dilation[1])
    x = F.pad(x, [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2])
    return F.conv2d(x, weight, bias, stride, (0, 0), dilation, groups)


class Conv2dSame(nn.Conv2d):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        super().__init__(
            in_channels, out_channels, kernel_size, stride, 0, dilation, groups, bias
        )

    def forward(self, x):
        return conv2d_same(
            x,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


def get_padding_value(padding, kernel_size, **kwargs):
    dynamic = False
    if isinstance(padding, str):
        padding = padding.lower()
        if padding == "same":
            if _is_static_pad(kernel_size, **kwargs):
                padding = _get_padding(kernel_size, **kwargs)
            else:
                padding = 0
                dynamic = True
        elif padding == "valid":
            padding = 0
        else:
            padding = _get_padding(kernel_size, **kwargs)
    return padding, dynamic


def create_conv2d_pad(in_chs, out_chs, kernel_size, **kwargs):
    padding = kwargs.pop("padding", "")
    kwargs.setdefault("bias", False)
    padding, is_dynamic = get_padding_value(padding, kernel_size, **kwargs)
    if is_dynamic:
        return Conv2dSame(in_chs, out_chs, kernel_size, **kwargs)
    if isinstance(kernel_size, tuple):
        padding = (0, padding)
    return nn.Conv2d(in_chs, out_chs, kernel_size, padding=padding, **kwargs)


def _split_channels(num_chan: int, num_groups: int) -> list[int]:
    split = [num_chan // num_groups for _ in range(num_groups)]
    split[0] += num_chan - sum(split)
    return split


class MixedConv2d(nn.ModuleDict):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding="",
        dilation=1,
        depthwise=False,
        **kwargs,
    ):
        super().__init__()
        kernel_size = kernel_size if isinstance(kernel_size, list) else [kernel_size]
        num_groups = len(kernel_size)
        in_splits = _split_channels(in_channels, num_groups)
        out_splits = _split_channels(out_channels, num_groups)

        for idx, (k, in_ch, out_ch) in enumerate(
            zip(kernel_size, in_splits, out_splits)
        ):
            conv_groups = out_ch if depthwise else 1
            self.add_module(
                str(idx),
                create_conv2d_pad(
                    in_ch,
                    out_ch,
                    k,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=conv_groups,
                    **kwargs,
                ),
            )
        self.splits = in_splits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_split = torch.split(x, self.splits, 1)
        x_out = [conv(x_split[i]) for i, conv in enumerate(self.values())]
        return torch.cat(x_out, 1)


_TEMPORAL_REGISTRY = {"LogVarLayer": LogVarLayer, "VarLayer": VarLayer}


class FBMSNet(nn.Module):
    """
    FBMSNet MixedConv；``n_bands`` 须与多分频数据第一维一致（默认 4）。
    """

    stride_factor = 4

    def _scb(
        self, in_chan: int, out_chan: int, n_chan: int, do_weight_norm: bool = True
    ):
        return nn.Sequential(
            Conv2dWithConstraint(
                in_chan,
                out_chan,
                (n_chan, 1),
                groups=in_chan,
                max_norm=2,
                do_weight_norm=do_weight_norm,
                padding=0,
            ),
            nn.BatchNorm2d(out_chan),
            Swish(),
        )

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        *,
        n_bands: int = 4,
        temporal_layer: str = "LogVarLayer",
        num_feat: int = 36,
        dilatability: int = 8,
        do_weight_norm: bool = True,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)
        self.n_bands = int(n_bands)
        mix_kernel = [(1, 15), (1, 31), (1, 63), (1, 125)]
        if len(mix_kernel) != 4:
            raise ValueError("MixedConv2d 当前固定为 4 个分支")

        self.mix_conv2d = nn.Sequential(
            MixedConv2d(
                in_channels=n_bands,
                out_channels=num_feat,
                kernel_size=mix_kernel,
                stride=1,
                padding="",
                dilation=1,
                depthwise=False,
            ),
            nn.BatchNorm2d(num_feat),
        )
        self.scb = self._scb(
            in_chan=num_feat,
            out_chan=num_feat * dilatability,
            n_chan=n_channels,
            do_weight_norm=do_weight_norm,
        )
        self.temporal_layer = _TEMPORAL_REGISTRY[temporal_layer](dim=3)

        feat_dim = self._infer_linear_in_features()
        self.feature_dim = int(feat_dim)
        self.fc_head = LinearWithConstraint(
            feat_dim, n_classes, max_norm=0.5, do_weight_norm=do_weight_norm
        )

    def _encode_features(self, x: torch.Tensor) -> torch.Tensor:
        y = self.mix_conv2d(x)
        h = self.scb(y)
        n_t = h.shape[3]
        if n_t % self.stride_factor != 0:
            raise ValueError(
                f"时间维 {n_t} 须能被 strideFactor={self.stride_factor} 整除，得到 shape={tuple(h.shape)}"
            )
        h = h.reshape(*h.shape[0:2], self.stride_factor, n_t // self.stride_factor)
        h = self.temporal_layer(h)
        return torch.flatten(h, start_dim=1)

    def _infer_linear_in_features(self) -> int:
        with torch.no_grad():
            d = torch.ones(1, self.n_bands, self.n_channels, self.n_times)
            f = self._encode_features(d)
            return int(f.shape[1])

    def forward(
        self, x: torch.Tensor, labels: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        if x.dim() != 4:
            raise ValueError(f"期望 (B, n_bands, C, T)，得到 {tuple(x.shape)}")
        if x.size(1) != self.n_bands:
            raise ValueError(f"期望 n_bands={self.n_bands}，得到 {x.size(1)}")
        if x.size(2) != self.n_channels or x.size(3) != self.n_times:
            raise ValueError(
                f"期望 (B,{self.n_bands},{self.n_channels},{self.n_times})，得到 {tuple(x.shape)}"
            )
        feats = self._encode_features(x)
        logits = self.fc_head(feats)
        return {"features": feats, "logits": logits}
