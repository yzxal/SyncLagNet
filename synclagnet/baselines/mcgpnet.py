"""
MCGPNet 对比基线（时序多尺度 Tception + 图卷积 + DiffPool）。

- 输入：``(B, n_channels, n_times)``（内部转为 ``(B, 1, C, T)`` 与原始 Conv2d 一致）。
- ``features``：分类头之前 ``fc2`` 输出，维数为 ``out_graph``。
- ``logits``：``fc3(features)``。
- ``aux_loss``（可选）：DiffPool 的 link / entropy 正则，由 S1 trainer 与 CE 相加。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


_EPS_POOL = 1e-30


def dense_diff_pool(
    x: torch.Tensor,
    adj: torch.Tensor,
    s: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.unsqueeze(0) if x.dim() == 2 else x
    adj = adj.unsqueeze(0) if adj.dim() == 2 else adj
    s = s.unsqueeze(0) if s.dim() == 2 else s
    batch_size, num_nodes, _ = x.size()
    if mask is not None:
        mask = mask.view(batch_size, num_nodes, 1).to(x.dtype)
        x, s = x * mask, s * mask
    out = torch.matmul(s.transpose(1, 2), x)
    out_adj = torch.matmul(torch.matmul(s.transpose(1, 2), adj), s)

    link_loss = adj - torch.matmul(s, s.transpose(1, 2)) + _EPS_POOL
    link_loss = torch.norm(link_loss, p=2)
    link_loss = link_loss / adj.numel()
    ent_loss = (-s * torch.log(s + _EPS_POOL)).sum(dim=-1).mean()
    return out, out_adj, link_loss, ent_loss


class GraphConvolution(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.weight, gain=1.44)
        if bias:
            self.bias = nn.Parameter(
                torch.zeros((1, 1, out_features), dtype=torch.float32)
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        out = torch.matmul(adj, x)
        out = torch.matmul(out, self.weight)
        if self.bias is not None:
            out = out - self.bias
        return out

    def reset_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)


class PowerLayer(nn.Module):
    def __init__(self, dim: int, length: int, step: int):
        super().__init__()
        self.dim = dim
        self.pooling = nn.AvgPool2d(kernel_size=(1, length), stride=(1, step))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log(self.pooling(x.pow(2)) + 1e-8)


class MCGPNet(nn.Module):
    """MCGPNet：与常见实现相同的结构，适配本仓库统一 I/O。"""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        *,
        fs: int = 250,
        num_t: int = 9,
        out_graph: int = 32,
        out_graph_: int = 16,
        dropout_rate: float = 0.3,
        pool: int = 4,
        pool_step_rate: float = 0.25,
        aux_loss_weight: float = 0.1,
        in_freq: int = 1,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)
        self.fs = int(fs)
        self.num_t = int(num_t)
        self.out_graph = int(out_graph)
        self.out_graph_ = int(out_graph_)
        self.aux_loss_weight = float(aux_loss_weight)
        self.feature_dim = self.out_graph

        self.window = [0.1, 0.2, 0.5]
        self.pool = pool
        self.channel = self.n_channels
        input_size = (in_freq, self.n_channels, self.n_times)

        self.tception1 = self._temporal_learner(
            input_size[0],
            self.num_t,
            (1, max(1, int(self.window[0] * self.fs))),
            self.pool,
            pool_step_rate,
        )
        self.tception2 = self._temporal_learner(
            input_size[0],
            self.num_t,
            (1, max(1, int(self.window[1] * self.fs))),
            self.pool,
            pool_step_rate,
        )
        self.tception3 = self._temporal_learner(
            input_size[0],
            self.num_t,
            (1, max(1, int(self.window[2] * self.fs))),
            self.pool,
            pool_step_rate,
        )
        self.bn_t = nn.BatchNorm2d(self.num_t)
        self.bn_t_ = nn.BatchNorm2d(self.num_t)
        self.one_x_one_conv = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Conv2d(self.num_t, self.num_t, kernel_size=(1, 1), stride=(1, 1)),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(1, 2)),
        )
        temporal_feat = self._temporal_feature_len(input_size)
        self.local_filter_weight = nn.Parameter(
            torch.empty(self.channel, temporal_feat)
        )
        nn.init.xavier_uniform_(self.local_filter_weight)
        self.local_filter_bias = nn.Parameter(
            torch.zeros((1, self.channel, 1), dtype=torch.float32)
        )
        self.global_adj = nn.Parameter(torch.empty(self.channel, self.channel))
        nn.init.xavier_uniform_(self.global_adj)

        self.bn_post_local = nn.BatchNorm1d(self.channel, affine=False)
        self.bn_ = nn.BatchNorm1d(self.channel)
        self.entry_conv_first = GraphConvolution(
            in_features=temporal_feat, out_features=self.out_graph
        )
        self.entry_conv_block = GraphConvolution(
            in_features=self.out_graph, out_features=self.out_graph
        )
        self.pool_conv_first = GraphConvolution(
            in_features=temporal_feat, out_features=self.out_graph_
        )
        self.pool_conv_block = GraphConvolution(
            in_features=self.out_graph_, out_features=self.out_graph_
        )
        self.pool_linear = nn.Linear(self.out_graph_ * 2, self.out_graph_)
        self.embed_conv_first = GraphConvolution(
            in_features=self.out_graph * 2, out_features=self.out_graph
        )
        self.embed_conv_block = GraphConvolution(
            in_features=self.out_graph, out_features=self.out_graph
        )
        fc1_in = (2 * 4) * self.out_graph
        self.fc1 = nn.Linear(fc1_in, self.out_graph * 2)
        self.fc2 = nn.Linear(self.out_graph * 2, self.out_graph)
        self.fc3 = nn.Linear(self.out_graph, self.n_classes)
        self.bn_embed_first = nn.BatchNorm1d(self.out_graph_, affine=False)
        self.bn_embed_second = nn.BatchNorm1d(self.out_graph_, affine=False)
        self.bn_logits = nn.BatchNorm1d(self.n_classes, affine=False)

    def _temporal_learner(
        self,
        in_chan: int,
        out_chan: int,
        kernel: tuple[int, int],
        pool: int,
        pool_step_rate: float,
    ) -> nn.Sequential:
        step = max(1, int(pool_step_rate * pool))
        return nn.Sequential(
            nn.Conv2d(in_chan, out_chan, kernel_size=kernel, stride=(1, 1)),
            PowerLayer(dim=-1, length=pool, step=step),
        )

    def _temporal_feature_len(self, input_size: tuple[int, int, int]) -> int:
        data = torch.ones(1, input_size[0], input_size[1], int(input_size[2]))
        z = self.tception1(data)
        out = z
        z = self.tception2(data)
        out = torch.cat((out, z), dim=-1)
        z = self.tception3(data)
        out = torch.cat((out, z), dim=-1)
        out = self.bn_t(out)
        out = self.one_x_one_conv(out)
        out = self.bn_t_(out)
        out = out.permute(0, 2, 1, 3)
        out = torch.reshape(out, (out.size(0), out.size(1), -1))
        return int(out.size(-1))

    def _to_conv_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            if x.size(1) != self.n_channels:
                raise ValueError(
                    f"期望 (B, C, T) 且 C={self.n_channels}，得到 {tuple(x.shape)}"
                )
            return x.unsqueeze(1)
        if x.dim() == 4 and x.size(1) == 1:
            return x
        raise ValueError(f"期望 (B, C, T) 或 (B, 1, C, T)，得到 {tuple(x.shape)}")

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self._to_conv_input(x)
        y = self.tception1(x)
        out = y
        y = self.tception2(x)
        out = torch.cat((out, y), dim=-1)
        y = self.tception3(x)
        out = torch.cat((out, y), dim=-1)
        out = self.bn_t(out)
        out = self.one_x_one_conv(out)
        out = self.bn_t_(out)
        out = out.permute(0, 2, 1, 3)
        out = torch.reshape(out, (out.size(0), out.size(1), -1))
        out = self._local_filter_fun(out, self.local_filter_weight)
        out = self.bn_post_local(out)
        adj = self._get_adj(out)
        layer_out_1 = self.entry_conv_first(out, adj)
        layer_out_2 = self.entry_conv_block(layer_out_1, adj)
        layer_out_1 = self.bn_(layer_out_1)
        out_all_entry = [layer_out_1]
        layer_out_2 = self.bn_(layer_out_2)
        out_all_entry.append(layer_out_2)
        out_all_entry_t = torch.cat(out_all_entry, dim=2)

        out_mean_1 = torch.mean(out_all_entry_t, dim=1)
        transformed_global_1 = torch.tanh(out_mean_1)
        sigmoid_scores_1 = F.softmax(
            torch.matmul(out_all_entry_t, transformed_global_1.unsqueeze(-1)), dim=-2
        )
        representation_1 = torch.matmul(
            torch.transpose(out_all_entry_t, 2, 1), sigmoid_scores_1
        )
        representation_1 = torch.transpose(representation_1, 2, 1).squeeze(1)
        representation_1 = torch.cat(
            (representation_1, torch.sum(out_all_entry_t, dim=1)), dim=1
        )

        layer_out_1 = self.pool_conv_first(out, adj)
        layer_out_2 = self.pool_conv_block(layer_out_1, adj)
        layer_out_1 = self.bn_(layer_out_1)
        layer_out_2 = self.bn_(layer_out_2)
        out_all_pool = torch.cat([layer_out_1, layer_out_2], dim=2)
        pooling_tensor = F.softmax(self.pool_linear(out_all_pool), dim=-1)
        x_pool, adj_pool, link_loss, ent_loss = dense_diff_pool(
            out_all_entry_t, adj, pooling_tensor
        )

        layer_out_1 = self.embed_conv_first(x_pool, adj_pool)
        layer_out_2 = self.embed_conv_block(layer_out_1, adj_pool)
        layer_out_1 = self.bn_embed_first(layer_out_1)
        layer_out_2 = self.bn_embed_second(layer_out_2)
        out_all = torch.cat([layer_out_1, layer_out_2], dim=2)

        out_mean_2 = torch.mean(out_all, dim=1)
        transformed_global_2 = torch.tanh(out_mean_2)
        sigmoid_scores_2 = F.softmax(
            torch.matmul(out_all, transformed_global_2.unsqueeze(-1)), dim=-2
        )
        representation_2 = torch.matmul(
            torch.transpose(out_all, 2, 1), sigmoid_scores_2
        )
        representation_2 = torch.transpose(representation_2, 2, 1).squeeze(1)
        representation_2 = torch.cat(
            (representation_2, torch.sum(out_all, dim=1)), dim=1
        )
        output = torch.cat([representation_1, representation_2], dim=1)
        h = F.relu(self.fc1(output))
        mid = self.fc2(h)
        features = F.relu(mid)
        logits = self.bn_logits(self.fc3(features))

        aux = self.aux_loss_weight * (link_loss + 2.0 * ent_loss)
        out = {
            "features": features,
            "logits": logits,
            "link_loss": link_loss,
            "entropy_loss": ent_loss,
        }
        if self.training:
            out["aux_loss"] = aux
        return out

    def _local_filter_fun(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        w = w.unsqueeze(0).repeat(x.size(0), 1, 1)
        return F.relu(torch.mul(x, w) - self.local_filter_bias)

    def _get_adj(self, x: torch.Tensor, self_loop: bool = True) -> torch.Tensor:
        adj = self._self_similarity(x)
        num_nodes = adj.shape[-1]
        g = self.global_adj + self.global_adj.transpose(0, 1)
        adj = F.relu(adj * g)
        if self_loop:
            eye = torch.eye(num_nodes, device=x.device, dtype=x.dtype)
            adj = adj + eye
        rowsum = torch.sum(adj, dim=-1)
        mask = torch.zeros_like(rowsum)
        mask[rowsum == 0] = 1
        rowsum = rowsum + mask
        d_inv_sqrt = torch.pow(rowsum, -0.5)
        d_mat_inv_sqrt = torch.diag_embed(d_inv_sqrt)
        adj = torch.bmm(torch.bmm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
        return adj

    @staticmethod
    def _self_similarity(x: torch.Tensor) -> torch.Tensor:
        x_ = x.permute(0, 2, 1)
        return torch.bmm(x, x_)
