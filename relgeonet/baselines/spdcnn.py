"""
SPD-CNN (Chen et al., Frontiers in Neurorobotics 2022).

Source architecture: ``sabinechen/SPD-CNN-Using-Meta-Transfer-Learing-EEG-Cross-Subject-learning``.
The original paper also uses **meta-transfer-learning for cross-subject** BCI.
That MTL protocol is **not** used here: we train with the same S1 closed-set CE
as the other Table II baselines (zero-shot cross-session, no other-subject
adaptation).

Input alignment: θ/α/β/γ tensors ``(B, 4, C, T)`` → per-band ridge covariance
``(B, 4, C, C)`` as a 4-channel SPD image (original repo used 1-channel LW
covariance from pyriemann). CNN weights follow the published 5-layer stack
with ``mtl=False`` (plain ``nn.Conv2d``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def band_spd_covariance(
    x: torch.Tensor,
    *,
    eps: float = 1e-4,
) -> torch.Tensor:
    """``x: (B, n_bands, d, T)`` → ``(B, n_bands, d, d)`` SPD 协方差。"""
    if x.dim() != 4:
        raise ValueError(f"期望 (B, n_bands, d, T)，得到 {tuple(x.shape)}")
    x = x - x.mean(dim=-1, keepdim=True)
    t = int(x.shape[-1])
    denom = float(max(t - 1, 1))
    cov = torch.matmul(x, x.transpose(-1, -2)) / denom
    d = int(x.shape[-2])
    eye = torch.eye(d, device=x.device, dtype=x.dtype)
    return cov + float(eps) * eye


class SPDCNN(nn.Module):
    """Plain SPD-CNN (no Conv2dMtl) on 4-band covariance maps."""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        *,
        n_bands: int = 4,
        cov_eps: float = 1e-4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)
        self.n_bands = int(n_bands)
        self.cov_eps = float(cov_eps)

        # Chen et al. Fig.1 stack; first conv in_channels = n_bands (was 1).
        self.conv1 = nn.Conv2d(self.n_bands, 4, (2, 2), padding=0)
        self.bn1 = nn.BatchNorm2d(4)
        self.conv2 = nn.Conv2d(4, 8, (2, 2), padding=0)
        self.bn2 = nn.BatchNorm2d(8)
        self.conv3 = nn.Conv2d(8, 16, (3, 3), padding=0)
        self.bn3 = nn.BatchNorm2d(16)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.conv4 = nn.Conv2d(16, 32, (3, 3), padding=0)
        self.bn4 = nn.BatchNorm2d(32)
        self.conv5 = nn.Conv2d(32, 64, (2, 2), padding=0)
        self.bn5 = nn.BatchNorm2d(64)
        self.drop = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()

        feat_dim = self._infer_feature_dim()
        self.feature_dim = int(feat_dim)
        self.classifier = nn.Linear(self.feature_dim, self.n_classes)

    def _spd_maps(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"期望 (B, n_bands, C, T)，得到 {tuple(x.shape)}")
        if x.size(1) != self.n_bands:
            raise ValueError(f"期望 n_bands={self.n_bands}，得到 {x.size(1)}")
        cov = band_spd_covariance(x, eps=self.cov_eps)
        # Numerical range of raw SPD can be large; log1p of eigenvalues is
        # not in the original CNN (they fed LW covariances). Keep raw SPD.
        return cov

    def _cnn(self, spd: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.conv1(spd))
        h = self.bn1(h)
        h = F.elu(self.conv2(h))
        h = self.bn2(h)
        h = F.elu(self.conv3(h))
        h = self.bn3(h)
        h = self.pool3(h)
        h = F.elu(self.conv4(h))
        h = self.bn4(h)
        h = F.elu(self.conv5(h))
        h = self.bn5(h)
        h = self.drop(h)
        return torch.flatten(h, start_dim=1)

    def _infer_feature_dim(self) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, self.n_bands, self.n_channels, self.n_channels)
            return int(self._cnn(dummy).shape[1])

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        spd = self._spd_maps(x)
        feats = self._cnn(spd)
        logits = self.classifier(feats)
        return {"features": feats, "logits": logits}
