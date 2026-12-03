"""Electrode frequential graph aggregation (EFGA)."""

import torch
from torch import nn
from torch.nn import functional as F


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.weight, gain=1.44)
        self.bias = nn.Parameter(torch.zeros(1, 1, out_features))

    def forward(self, nodes, adjacency):
        # The archived MCGP-style graph layer subtracts its learned bias.
        support = torch.matmul(adjacency, nodes)
        return torch.matmul(support, self.weight) - self.bias


class ElectrodeGraphReadout(nn.Module):
    def __init__(self, channels, bands=4, bins=4, hidden=32, output=64):
        super().__init__()
        self.bins = bins
        self.global_adj = nn.Parameter(torch.empty(channels, channels))
        nn.init.xavier_uniform_(self.global_adj)
        self.bn = nn.BatchNorm1d(channels)
        self.gcn1 = GraphConvolution(bands * bins, hidden)
        self.gcn2 = GraphConvolution(hidden, hidden)
        self.out_proj = nn.Linear(hidden * 4, output)

    def forward(self, temporal):
        batch, bands, channels, time = temporal.shape
        energy = temporal.pow(2).reshape(batch * bands, channels, time)
        pooled = F.adaptive_avg_pool1d(energy, self.bins)
        log_power = torch.log(pooled + 1e-8).view(batch, bands, channels, self.bins)
        nodes = log_power.permute(0, 2, 1, 3).reshape(batch, channels, bands * self.bins)
        nodes = self.bn(nodes)

        similarities = torch.bmm(nodes, nodes.transpose(1, 2))
        weights = self.global_adj + self.global_adj.transpose(0, 1)
        adjacency = F.relu(similarities * weights)
        adjacency = adjacency + torch.eye(channels, device=nodes.device, dtype=nodes.dtype)
        inv_degree = torch.diag_embed(torch.pow(adjacency.sum(dim=-1), -0.5))
        adjacency = torch.bmm(torch.bmm(inv_degree, adjacency), inv_degree)

        first = F.relu(self.gcn1(nodes, adjacency))
        second = F.relu(self.gcn2(first, adjacency))
        features = torch.cat([first, second], dim=-1)
        query = torch.tanh(features.mean(dim=1)).unsqueeze(-1)
        attention = F.softmax(torch.matmul(features, query), dim=1)
        readout = torch.cat([(features * attention).sum(dim=1), features.sum(dim=1)], dim=1)
        return self.out_proj(readout)
