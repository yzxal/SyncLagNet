"""
Schirrmeister et al. Deep ConvNet（Braindecode 中 Deep4Net）的纯 PyTorch 实现。

参考 Braindecode ``Deep4Net``：第一层时间/空间可拆分卷积 + 三层 Conv–Pool 块 + 时间维上的分类卷积。
输入与本仓库一致：``(B, n_channels, n_times)``；内部转为 ``(B, 1, T, C)`` 再走原拓扑。

- **不按**原实现的末尾 ``LogSoftmax``：S1 使用 ``CrossEntropyLoss``，直接输出 **logits**。
- ``features``：分类卷积 **之前** 的特征图展平向量，供 S2 余弦检索。
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class _Expression(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)


def _transpose_to_bc01(x: torch.Tensor) -> torch.Tensor:
    """`(B, C, T)` → `(B, 1, T, C)`，与 Braindecode ``dimshuffle`` + 四维输入一致。"""
    if x.dim() != 3:
        raise ValueError(f"期望 (B, C, T)，得到 {tuple(x.shape)}")
    return x.unsqueeze(-1).permute(0, 3, 2, 1).contiguous()


def _squeeze_classifier_output(x: torch.Tensor) -> torch.Tensor:
    """去掉末尾空间维，得到 `(B, n_classes)`。"""
    assert x.size(3) == 1
    x = x[:, :, :, 0]
    if x.size(2) == 1:
        x = x[:, :, 0]
    return x


class DeepConvNet(nn.Module):
    """Deep ConvNet（Deep4Net），默认超参与 Braindecode / 论文常用设置一致。"""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        *,
        n_filters_time: int = 25,
        n_filters_spat: int = 25,
        filter_time_length: int = 10,
        pool_time_length: int = 3,
        pool_time_stride: int = 3,
        n_filters_2: int = 50,
        filter_length_2: int = 10,
        n_filters_3: int = 100,
        filter_length_3: int = 10,
        n_filters_4: int = 200,
        filter_length_4: int = 10,
        first_pool_mode: str = "max",
        later_pool_mode: str = "max",
        drop_prob: float = 0.5,
        split_first_layer: bool = True,
        batch_norm: bool = True,
        batch_norm_alpha: float = 0.1,
        stride_before_pool: bool = False,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)
        self.drop_prob = float(drop_prob)
        self.split_first_layer = bool(split_first_layer)
        self.batch_norm = bool(batch_norm)
        self.batch_norm_alpha = float(batch_norm_alpha)
        self.stride_before_pool = bool(stride_before_pool)

        if self.stride_before_pool:
            conv_stride = pool_time_stride
            pool_stride = 1
        else:
            conv_stride = 1
            pool_stride = pool_time_stride

        self._conv_stride_t = conv_stride
        self._pool_stride_t = pool_stride

        def pool_cls(mode: str) -> type[nn.Module]:
            if mode == "max":
                return nn.MaxPool2d
            if mode == "mean":
                return nn.AvgPool2d
            raise ValueError(f"未知 pool 模式: {mode}")

        first_pool_class = pool_cls(first_pool_mode)
        later_pool_class = pool_cls(later_pool_mode)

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
                stride=(conv_stride, 1),
                bias=not batch_norm,
            )
            n_filters_conv = n_filters_spat
        else:
            layers["conv_time"] = nn.Conv2d(
                self.n_channels,
                n_filters_time,
                (filter_time_length, 1),
                stride=(conv_stride, 1),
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

        layers["conv_nonlin"] = _Expression(F.elu)
        layers["pool"] = first_pool_class(
            kernel_size=(pool_time_length, 1),
            stride=(pool_stride, 1),
        )
        layers["pool_nonlin"] = _Expression(lambda t: t)

        def add_block(
            name_suffix: int,
            n_in: int,
            n_out: int,
            filt_len: int,
        ) -> None:
            s = f"_{name_suffix}"
            layers["drop" + s] = nn.Dropout(p=self.drop_prob)
            layers["conv" + s] = nn.Conv2d(
                n_in,
                n_out,
                (filt_len, 1),
                stride=(conv_stride, 1),
                bias=not batch_norm,
            )
            if batch_norm:
                layers["bnorm" + s] = nn.BatchNorm2d(
                    n_out,
                    momentum=batch_norm_alpha,
                    affine=True,
                    eps=1e-5,
                )
            layers["nonlin" + s] = _Expression(F.elu)
            layers["pool" + s] = later_pool_class(
                kernel_size=(pool_time_length, 1),
                stride=(pool_stride, 1),
            )
            layers["pool_nonlin" + s] = _Expression(lambda t: t)

        add_block(2, n_filters_conv, n_filters_2, filter_length_2)
        add_block(3, n_filters_2, n_filters_3, filter_length_3)
        add_block(4, n_filters_3, n_filters_4, filter_length_4)

        self.encoder = nn.Sequential(layers)

        with torch.no_grad():
            dev = torch.device("cpu")
            dummy = torch.zeros(1, self.n_channels, self.n_times, device=dev)
            enc_out = self.encoder(dummy)
            _, n_filt, n_out_time, w_tail = enc_out.shape
            assert w_tail == 1
            final_conv_length = int(n_out_time)

        self.feature_dim = int(n_filters_4 * final_conv_length * w_tail)

        self.conv_classifier = nn.Conv2d(
            n_filters_4,
            n_classes,
            (final_conv_length, 1),
            bias=True,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        assert isinstance(self.encoder, nn.Sequential)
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

        for block_nr in range(2, 5):
            conv = getattr(m, f"conv_{block_nr}")
            init.xavier_uniform_(conv.weight, gain=1)
            if conv.bias is not None:
                init.constant_(conv.bias, 0)
            if self.batch_norm:
                bn = getattr(m, f"bnorm_{block_nr}")
                init.constant_(bn.weight, 1)
                init.constant_(bn.bias, 0)

        init.xavier_uniform_(self.conv_classifier.weight, gain=1)
        init.constant_(self.conv_classifier.bias, 0)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.dim() != 3:
            raise ValueError(f"期望 (B, C, T)，得到 {tuple(x.shape)}")
        if x.size(1) != self.n_channels:
            raise ValueError(f"期望 C={self.n_channels}，得到 {tuple(x.shape)}")
        if x.size(2) != self.n_times:
            raise ValueError(f"期望 T={self.n_times}，得到 {tuple(x.shape)}")

        h = self.encoder(x)
        feats = h.reshape(h.size(0), -1)
        logits_4d = self.conv_classifier(h)
        logits = _squeeze_classifier_output(logits_4d)
        return {"features": feats, "logits": logits}
