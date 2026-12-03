"""Author DRFNet FeatureExtractor + GlobalEncoder; identity protocol adapter.
Author source pinned at Ultramua/DRFNet 07b46811db89180396a76f0a72293c8e2f0b7839.
The only numerical change inside author Module is log-power clamp_min(1e-8).
"""

import torch
from torch import nn
from .external import backbone


class DRFNet(nn.Module):
    def __init__(
        self,
        n_channels=64,
        n_times=1000,
        n_classes=20,
        *,
        fs=250,
        out_channels=64,
        D=2,
        eeg_groups=1,
        sa_groups=1,
        in_channels=1,
    ):
        super().__init__()
        assert (
            n_times == 4 * fs
        ), "The author local encoder infers fs from 4-second windows"
        self.n_channels = n_channels
        self.n_times = n_times
        self.n_classes = n_classes
        md = backbone("drfnet", "network")
        self.feature_extractor = backbone("drfnet", "extractor").FeatureExtractor(
            (in_channels, n_channels, n_times),
            out_channels,
            0.5,
            D,
            eeg_groups,
            sa_groups,
        )
        self.global_enc = md.GlobalEncoder_EEGNet(n_channels, n_times, out_channels * D)
        # Match author constructor shape probe, including its initial BN statistics.
        with torch.no_grad():
            self.feature_dim = int(
                self.global_enc(
                    self.feature_extractor(
                        torch.ones(1, in_channels, n_channels, n_times)
                    )
                ).shape[-1]
            )
        self.classifier = md.Classifier(self.feature_dim, n_classes)

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)
        assert x.shape[1:] == (1, self.n_channels, self.n_times)
        h = self.global_enc(self.feature_extractor(x))
        return dict(features=h, logits=self.classifier(h))
