"""Author backbones with explicit identity/input adapters, no test-driven tuning."""

import torch
from torch import nn
from .external import backbone


class RecentModel(nn.Module):
    def __init__(self, name, channels, times, classes, fs):
        super().__init__()
        self.name = name
        if name == "deformer":
            Deformer = backbone("deformer", "network").Deformer
            # Closest odd sample length to 0.1 seconds, per author README.
            k = int(round(0.1 * fs))
            k = k if k % 2 else k + 1
            self.recipe = dict(
                num_chan=channels,
                num_time=times,
                num_classes=classes,
                temporal_kernel=k,
                num_kernel=64,
                depth=4,
                heads=16,
                mlp_dim=16,
                dim_head=16,
                dropout=0.5,
            )
            self.backbone = Deformer(**self.recipe)
            head = self.backbone.mlp_head
            self.feature_dim = head[0].in_features
        elif name == "msvtnet":
            MSVTNet = backbone("msvtnet", "network").MSVTNet
            self.recipe = dict(nCh=channels, nTime=times, cls=classes)
            self.backbone = MSVTNet(**self.recipe)
            head = self.backbone.last_head
            self.feature_dim = head[1].in_features
        elif name == "ctnet":
            EEGTransformer = backbone("ctnet", "network").EEGTransformer
            self.recipe = dict(
                heads=2,
                emb_size=16,
                depth=6,
                database_type=(classes, channels),
                eeg1_f1=8,
                eeg1_D=2,
                eeg1_kernel_size=64,
                eeg1_pooling_size1=8,
                eeg1_pooling_size2=8,
                eeg1_dropout_rate=0.5,
                eeg1_number_channel=channels,
                flatten_eeg1=(times // 8 // 8) * 16,
            )
            self.backbone = EEGTransformer(**self.recipe)
            head = self.backbone.classification
            self.feature_dim = self.recipe["flatten_eeg1"]
        elif name == "tcformer":
            from .tcformer.tcformer import TCFormerModule

            self.recipe = dict(
                n_channels=channels,
                n_classes=classes,
                F1=32,
                temp_kernel_lengths=(20, 32, 64),
                d_group=16,
                D=2,
                pool_length_1=8,
                pool_length_2=7,
                dropout_conv=0.4,
                use_group_attn=True,
                q_heads=4,
                kv_heads=2,
                trans_depth=5,
                trans_dropout=0.4,
                tcn_depth=2,
                kernel_length_tcn=4,
                dropout_tcn=0.3,
            )
            self.backbone = TCFormerModule(**self.recipe)
            head = self.backbone.tcn_head.classifier
            self.feature_dim = 64
        else:
            raise ValueError(name)
        head.register_forward_pre_hook(self._capture)

    def _capture(self, module, args):
        self._features = args[0].flatten(1)

    def forward(self, x):
        result = self.backbone(
            x.unsqueeze(1) if self.name in ("ctnet", "msvtnet") else x
        )
        out = {"features": self._features}
        if self.name == "msvtnet":
            out.update(logits=result[0], branch_logits=result[1])
        elif self.name == "ctnet":
            out["logits"] = result[1]
        else:
            out["logits"] = result
        return out
