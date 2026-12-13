"""Band-relative log covariance and within-scale time-lag statistics."""

import torch
from torch import nn
from torch.nn import functional as F

from .spectral import matrix_log_spd as stable_matrix_log


def _spectral_log(covariance, eps):
    size = covariance.shape[-1]
    values, vectors = torch.linalg.eigh(covariance.reshape(-1, size, size))
    log_values = torch.log(values.clamp(min=eps))
    result = vectors @ torch.diag_embed(log_values) @ vectors.transpose(-1, -2)
    return result.reshape_as(covariance)


def _augmented_covariance(scales, lag):
    """Pool the separately centred [early, late] pairs within each time scale."""
    pooled = None
    dof = 0
    for scale in scales:
        early, late = scale[..., :-lag], scale[..., lag:]
        early = early - early.mean(-1, keepdim=True)
        late = late - late.mean(-1, keepdim=True)
        paired = torch.cat((early, late), dim=-2)
        product = paired @ paired.transpose(-1, -2)
        pooled = product if pooled is None else pooled + product
        dof += early.shape[-1] - 1
    return pooled / dof


class BandCovariance(nn.Module):
    def __init__(self, bands, regions):
        super().__init__()
        self.eps = 1e-4
        # Retain the archived state-dict buffer for direct checkpoint loading.
        self.register_buffer("ref_log", torch.zeros(bands, regions, regions))

    def forward(self, scales, lag, augmented):
        if augmented:
            covariance = _augmented_covariance(scales, lag)
        else:
            joined = torch.cat([scale.flatten(1, 2) for scale in scales], dim=-1)
            features = joined.view(*scales[0].shape[:-1], -1)
            centered = features - features.mean(dim=-1, keepdim=True)
            covariance = (centered @ centered.transpose(-1, -2)) / (features.shape[-1] - 1)
        size = covariance.shape[-1]
        eye = torch.eye(size, device=covariance.device, dtype=covariance.dtype)
        covariance = covariance + self.eps * eye
        if augmented:
            log_cov = stable_matrix_log(covariance, eps=self.eps)
        else:
            log_cov = _spectral_log(covariance, self.eps)
        relative = log_cov - log_cov.mean(dim=1, keepdim=True)
        rows, cols = torch.triu_indices(size, size, device=relative.device)
        return relative[..., rows, cols].flatten(1), log_cov


def lag_statistic(scales, lag, *, symmetric=False):
    """Compute standardized lagged cross-covariance without crossing scale boundaries."""
    cross = None
    variance = None
    dof = 0
    for scale in scales:
        early, late = scale[..., :-lag], scale[..., lag:]
        early = early - early.mean(-1, keepdim=True)
        late = late - late.mean(-1, keepdim=True)
        product = early @ late.transpose(-1, -2)
        energy = 0.5 * (early.square().sum(-1) + late.square().sum(-1))
        cross = product if cross is None else cross + product
        variance = energy if variance is None else variance + energy
        dof += early.shape[-1] - 1
    cross = cross / dof
    inv_std = (variance / dof).clamp_min(1e-8).rsqrt()
    transposed = cross.transpose(-1, -2)
    part = 0.5 * (cross + transposed) if symmetric else 0.5 * (cross - transposed)
    return part * inv_std.unsqueeze(-1) * inv_std.unsqueeze(-2)


class BandResidual(nn.Module):
    def __init__(self, bands, regions):
        super().__init__()
        size = regions * (regions + 1) // 2
        off_diagonal = regions * (regions - 1) // 2
        self.weight = nn.Parameter(torch.zeros(bands, size, off_diagonal))

    def forward(self, statistic):
        size = statistic.shape[-1]
        rows, cols = torch.triu_indices(size, size, offset=1, device=statistic.device)
        vector = F.normalize(statistic[..., rows, cols], p=2, dim=-1, eps=1e-6)
        return torch.einsum("bod,nbd->nbo", self.weight, vector).flatten(1)
