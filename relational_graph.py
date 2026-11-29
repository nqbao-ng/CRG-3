"""Within-modality R-GCN and R-GAT updates on the CRG causal relation masks."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .adjacency import adjacency_from_neighbors, mask_dense_adjacency
from .graph import GateUpdate


class RelationalMessagePassing(nn.Module):
    """Project messages for one relation, then pool by degree or learned attention."""

    def __init__(self, hidden, use_attention):
        super().__init__()
        self.message = nn.Linear(hidden, hidden, bias=False)
        self.score = nn.Linear(hidden, 2, bias=False) if use_attention else None

    def forward(self, features, edges):
        values = self.message(features)
        if self.score is None:
            degree = edges.sum(dim=-1, keepdim=True).clamp_min(1)
            summed = torch.bmm(edges.to(values.dtype), values)
            return summed / degree.to(summed.dtype)

        # Each relation and modality learns its own target and source scores.
        target, source = self.score(values).float().unbind(dim=-1)
        scores = F.leaky_relu(target.unsqueeze(-1) + source.unsqueeze(-2), negative_slope=0.2)
        scores = scores.masked_fill(~edges, -torch.inf)
        # Give empty rows finite logits before softmax, then remove their weights.
        scores = torch.where(edges.any(dim=-1, keepdim=True), scores, 0.0)
        weights = scores.softmax(dim=-1).masked_fill(~edges, 0.0)
        return torch.bmm(weights.to(values.dtype), values)


class RelationalGraphLayer(nn.Module):
    """Aggregate typed historical messages with a plain residual update."""

    relations = ("diff", "same", "adjacent")

    def __init__(self, cfg):
        super().__init__()
        self.window = cfg.local_window
        use_attention = cfg.graph_update_mode == "causal_rgat"
        self.pre_norm = nn.ModuleDict({m: nn.LayerNorm(cfg.hidden) for m in cfg.modalities})
        self.messages = nn.ModuleDict({
            m: nn.ModuleDict({
                r: RelationalMessagePassing(cfg.hidden, use_attention) for r in self.relations
            }) for m in cfg.modalities
        })
        self.update = None
        self.dropout = nn.Dropout(cfg.dropout)
        if cfg.legacy_relational_update:
            self.update = nn.ModuleDict({
                m: GateUpdate(cfg.hidden, cfg.dropout) for m in cfg.modalities})
            if cfg.graph_gate == "off":
                for update in self.update.values():
                    update.gate = None

    def forward(self, features, diff, same, valid, *, adjacency=None):
        if adjacency is None:
            adjacency = adjacency_from_neighbors(diff, same, valid, self.window)
        else:
            adjacency = mask_dense_adjacency(adjacency, valid, self.window)

        updated = {}
        for modality, nodes in features.items():
            normalized = self.pre_norm[modality](nodes)
            diff_context, same_context, adjacent_context = (
                self.messages[modality][r](normalized, adjacency[r]) for r in self.relations)
            context = diff_context + same_context + adjacent_context
            if self.update is None:
                updated[modality] = (nodes + self.dropout(context)) * valid.unsqueeze(-1)
            else:
                updated[modality] = self.update[modality](nodes, context, valid)

        diagnostics = {
            "diff": {"neighbor_count": adjacency["diff"].sum(dim=-1).detach()},
            "same": {"neighbor_count": adjacency["same"].sum(dim=-1).detach()},
            "adjacent_present": adjacency["adjacent"].any(dim=-1).detach(),
            "scan_token_count": torch.zeros_like(valid, dtype=torch.long),
        }
        return updated, diagnostics
