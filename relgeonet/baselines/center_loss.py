"""Center Loss（Wen et al.）；``forward(label, feat)``。"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd import Function


class CenterlossFunc(Function):
    @staticmethod
    def forward(ctx, feature, label, centers, batch_size):
        ctx.save_for_backward(feature, label, centers, batch_size)
        centers_batch = centers.index_select(0, label.long())
        return (feature - centers_batch).pow(2).sum() / 2.0 / batch_size

    @staticmethod
    def backward(ctx, grad_output):
        feature, label, centers, batch_size = ctx.saved_tensors
        centers_batch = centers.index_select(0, label.long())
        diff = centers_batch - feature
        counts = centers.new_ones(centers.size(0))
        ones = centers.new_ones(label.size(0))
        grad_centers = centers.new_zeros(centers.size())

        counts = counts.scatter_add_(0, label.long(), ones)
        idx = label.unsqueeze(1).expand_as(feature).long()
        grad_centers.scatter_add_(0, idx, diff)
        grad_centers = grad_centers / counts.view(-1, 1).clamp(min=1e-8)
        return (
            -grad_output * diff / batch_size,
            None,
            grad_centers / batch_size,
            None,
        )


class CenterLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        feat_dim: int,
        *,
        size_average: bool = True,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        dev_kw = {}
        if device is not None:
            dev_kw["device"] = device
        dt = dtype or torch.float32
        centers = torch.randn(num_classes, feat_dim, dtype=dt, **dev_kw)
        self.centers = nn.Parameter(centers)
        self.centerlossfunc = CenterlossFunc.apply
        self.feat_dim = int(feat_dim)
        self.size_average = bool(size_average)

    def forward(self, label: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        batch_size = feat.size(0)
        feat = feat.view(batch_size, -1)
        if feat.size(1) != self.feat_dim:
            raise ValueError(f"Center dim {self.feat_dim} != feat dim {feat.size(1)}")
        bs_t = feat.new_empty(1).fill_(batch_size if self.size_average else 1)
        return self.centerlossfunc(feat, label, self.centers, bs_t)
