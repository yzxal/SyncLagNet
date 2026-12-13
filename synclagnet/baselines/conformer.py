"""
EEG Conformer（Song et al. 2022，改编自 https://github.com/eeyhsong/EEG-Conformer）。

- 输入 ``(B, n_channels, n_times)``，内部 ``(B, 1, C, T)``。
- ``features``：Transformer 输出展平（分类 MLP 之前）；``logits``：无 softmax。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import Tensor


class _PatchEmbedding(nn.Module):
    def __init__(
        self,
        n_channels: int,
        emb_size: int = 40,
        filter_time_length: int = 25,
        pool_time_length: int = 75,
        pool_time_stride: int = 15,
        drop_prob: float = 0.5,
    ) -> None:
        super().__init__()
        self.shallownet = nn.Sequential(
            nn.Conv2d(1, emb_size, (1, filter_time_length), (1, 1)),
            nn.Conv2d(emb_size, emb_size, (n_channels, 1), (1, 1)),
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
            nn.AvgPool2d((1, pool_time_length), (1, pool_time_stride)),
            nn.Dropout(drop_prob),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(emb_size, emb_size, (1, 1), stride=(1, 1)),
            Rearrange("b e (h) (w) -> b (h w) e"),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.shallownet(x)
        return self.projection(x)


class _MultiHeadAttention(nn.Module):
    def __init__(self, emb_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum("bhqd, bhkd -> bhqk", queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy = energy.masked_fill(~mask, fill_value)

        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum("bhal, bhlv -> bhav", att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.projection(out)


class _ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        return x + self.fn(x, **kwargs)


class _FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size: int, expansion: int, drop_p: float) -> None:
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class _TransformerEncoderBlock(nn.Sequential):
    def __init__(
        self,
        emb_size: int,
        num_heads: int = 10,
        drop_p: float = 0.5,
        forward_expansion: int = 4,
        forward_drop_p: float = 0.5,
    ) -> None:
        super().__init__(
            _ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    _MultiHeadAttention(emb_size, num_heads, drop_p),
                    nn.Dropout(drop_p),
                )
            ),
            _ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    _FeedForwardBlock(
                        emb_size, expansion=forward_expansion, drop_p=forward_drop_p
                    ),
                    nn.Dropout(drop_p),
                )
            ),
        )


class _TransformerEncoder(nn.Sequential):
    def __init__(
        self, depth: int, emb_size: int, num_heads: int, drop_p: float
    ) -> None:
        super().__init__(
            *[
                _TransformerEncoderBlock(emb_size, num_heads, drop_p)
                for _ in range(depth)
            ]
        )


class EEGConformer(nn.Module):
    """EEG Conformer 对比基线。"""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        *,
        emb_size: int = 40,
        depth: int = 6,
        num_heads: int = 10,
        filter_time_length: int = 25,
        pool_time_length: int = 75,
        pool_time_stride: int = 15,
        drop_prob: float = 0.5,
        att_drop_prob: float = 0.5,
        mlp_hidden: int = 256,
        mlp_bottleneck: int = 32,
        mlp_drop_1: float = 0.5,
        mlp_drop_2: float = 0.3,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)
        self.emb_size = int(emb_size)

        if self.emb_size % int(num_heads) != 0:
            raise ValueError(
                f"emb_size ({emb_size}) 须能被 num_heads ({num_heads}) 整除"
            )

        self.patch_embedding = _PatchEmbedding(
            n_channels=self.n_channels,
            emb_size=self.emb_size,
            filter_time_length=filter_time_length,
            pool_time_length=pool_time_length,
            pool_time_stride=pool_time_stride,
            drop_prob=drop_prob,
        )
        self.transformer = _TransformerEncoder(
            depth=int(depth),
            emb_size=self.emb_size,
            num_heads=int(num_heads),
            drop_p=att_drop_prob,
        )

        flat_dim = self._infer_flat_dim()
        self.feature_dim = int(flat_dim)
        self.classifier = nn.Sequential(
            nn.Linear(flat_dim, int(mlp_hidden)),
            nn.ELU(),
            nn.Dropout(mlp_drop_1),
            nn.Linear(int(mlp_hidden), int(mlp_bottleneck)),
            nn.ELU(),
            nn.Dropout(mlp_drop_2),
            nn.Linear(int(mlp_bottleneck), self.n_classes),
        )

    def _encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.dim() != 4 or x.size(1) != 1:
            raise ValueError(f"期望 (B, C, T) 或 (B, 1, C, T)，得到 {tuple(x.shape)}")
        if x.size(2) != self.n_channels or x.size(3) != self.n_times:
            raise ValueError(
                f"期望 (B,1,{self.n_channels},{self.n_times})，得到 {tuple(x.shape)}"
            )
        tokens = self.patch_embedding(x)
        return self.transformer(tokens)

    def _infer_flat_dim(self) -> int:
        with torch.no_grad():
            d = torch.zeros(1, 1, self.n_channels, self.n_times)
            tokens = self._encode_tokens(d)
            return int(tokens.reshape(1, -1).size(1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        tokens = self._encode_tokens(x)
        feats = tokens.flatten(1)
        logits = self.classifier(feats)
        return {"features": feats, "logits": logits}
