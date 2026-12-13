"""SyncLagNet and the seven ablation settings reported in Table VI."""

import copy

import torch
from torch import nn
from torch.nn import functional as F

from .covariance import BandCovariance, BandResidual, lag_statistic
from .graph import ElectrodeGraphReadout


VARIANTS = ("full", "no_brc", "no_lnc", "no_efga", "no_js", "static", "symmetric", "augcov")
KERNELS = (7, 15, 31, 63, 127)


class TemporalFilters(nn.Module):
    def __init__(self, bands):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv2d(bands, bands, (1, kernel), bias=False, groups=bands)
            for kernel in KERNELS
        )

    def forward(self, segment):
        return [conv(segment) for conv in self.convs]


class RegionalProjection(nn.Module):
    def __init__(self, bands, channels, regions):
        super().__init__()
        self.norm = nn.BatchNorm2d(bands)
        self.conv = nn.Conv2d(bands, bands * regions, (channels, 1), groups=bands, bias=False)
        self.regions = regions

    def forward(self, joined, lengths):
        normalized = F.relu(self.norm(joined))
        scales = []
        for value in normalized.split(lengths, dim=-1):
            projected = self.conv(value).squeeze(2)
            scales.append(projected.reshape(value.shape[0], value.shape[1], self.regions, -1))
        return scales


class BranchIdentityHeads(nn.Module):
    """Auxiliary classifiers initialized from their respective slices of the main head."""

    def __init__(self, classifier, geometry_dim):
        super().__init__()
        self.geometry_dim = geometry_dim
        self.r = copy.deepcopy(classifier)
        self.r.in_features = geometry_dim
        self.r.weight = nn.Parameter(classifier.weight[:, :geometry_dim].detach().clone())
        self.g = copy.deepcopy(classifier)
        self.g.in_features = classifier.in_features - geometry_dim
        self.g.weight = nn.Parameter(classifier.weight[:, geometry_dim:].detach().clone())

    def forward(self, embedding, labels):
        geometry = F.normalize(embedding[:, :self.geometry_dim], p=2, dim=1, eps=1e-8)
        graph = F.normalize(embedding[:, self.geometry_dim:], p=2, dim=1, eps=1e-8)
        return 0.5 * (F.cross_entropy(self.r(geometry), labels) + F.cross_entropy(self.g(graph), labels))


class SyncLagNet(nn.Module):
    """Process standardized (batch, 4 bands, electrodes, time) EEG segments."""

    def __init__(self, variant, n_channels, n_times, n_classes, sampling_rate):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
        self.variant = variant
        self.n_channels = n_channels
        self.n_times = n_times
        self.lag = max(1, round(float(sampling_rate) * 16 / 1000))
        if n_times - max(KERNELS) + 1 <= self.lag + 1:
            raise ValueError("Segment is too short for the largest temporal kernel and lag")
        bands, regions = 4, 8
        self.parallel_conv = TemporalFilters(bands)

        # Preserve the published initialization sequence. The original constructor
        # initialized a dense spatial convolution, then replaced it with the grouped
        # convolution without advancing the shared random stream.
        nn.Conv2d(bands, bands * regions, (n_channels, 1), bias=False)
        with torch.random.fork_rng(devices=[]):
            self.spatial_block = RegionalProjection(bands, n_channels, regions)
        self.dropout = nn.Dropout(0.3)
        geometry_regions = regions * 2 if variant == "augcov" else regions
        self.riemann_agg = None if variant == "no_brc" else BandCovariance(bands, geometry_regions)
        self.electrode_graph_readout = ElectrodeGraphReadout(n_channels)
        if variant == "no_efga":
            self.electrode_graph_readout = None
        self.temporal_residual = None
        if variant not in ("no_lnc", "augcov"):
            self.temporal_residual = BandResidual(bands, regions)

        # The reference training runs inferred the dimension using a train-mode
        # zero segment. This also initialized the BN running statistics and advanced
        # the dropout RNG before constructing the identity classifier.
        with torch.no_grad():
            initial = self.encode(torch.zeros(1, bands, n_channels, n_times))
        self.feature_dim = initial.shape[1]
        self.classifier = nn.Linear(self.feature_dim, n_classes)
        self.branch_identity_heads = None
        if variant not in ("no_js", "no_efga"):
            self.branch_identity_heads = BranchIdentityHeads(self.classifier, self.feature_dim - 64)

    def encode(self, segment):
        if segment.ndim != 4 or segment.shape[1:] != (4, self.n_channels, self.n_times):
            raise ValueError(f"Expected (batch, 4, {self.n_channels}, {self.n_times}); got {tuple(segment.shape)}")
        temporal = self.parallel_conv(segment)
        joint = torch.cat(temporal, dim=-1)
        graph = self.electrode_graph_readout(joint) if self.electrode_graph_readout is not None else None
        scales = self.spatial_block(joint, [part.shape[-1] for part in temporal])

        if self.variant == "no_brc":
            geometry = self.temporal_residual(lag_statistic(scales, self.lag))
        else:
            geometry, log_cov = self.riemann_agg(scales, self.lag, self.variant == "augcov")
            if self.temporal_residual is not None:
                if self.variant == "static":
                    statistic = log_cov - log_cov.mean(dim=1, keepdim=True)
                else:
                    statistic = lag_statistic(scales, self.lag, symmetric=self.variant == "symmetric")
                geometry = geometry + self.temporal_residual(statistic)
        geometry = F.normalize(self.dropout(geometry), p=2, dim=1)
        fused = geometry
        if graph is not None:
            graph = F.normalize(graph, p=2, dim=1)
            # After final L2 normalization the two branches have energies 0.7 / 0.3.
            fused = torch.cat([geometry, ((3.0 / 7.0) ** 0.5) * graph], dim=1)
        return F.normalize(fused, p=2, dim=1)

    def forward(self, segment):
        embedding = self.encode(segment)
        return self.classifier(embedding), embedding

    def auxiliary_loss(self, embedding, labels):
        if self.branch_identity_heads is None:
            return embedding.new_zeros(())
        return self.branch_identity_heads(embedding, labels)


def build_model(variant, n_channels, n_times, n_classes, sampling_rate):
    """Build the paper model or a named Table VI alternative on the CPU."""
    return SyncLagNet(variant, n_channels, n_times, n_classes, sampling_rate)
