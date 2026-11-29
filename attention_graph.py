"""Pool windowed dialogue history and scan its roles before Adjacent and Target.

Each nonempty relation uses joint softmax + sum, separate softmax per modality
+ mean of modality contexts, or legacy joint softmax + source-count mean.
History reads the layer-input snapshot as separate Diff/Same roles or as one
role pooled over their union. The gated tanh SSM scans separately per modality.
Missing roles are compacted out; scan state resets per target. No future input.
Adjacent can use the input snapshot (A), or the previous updated node in this
same layer (B). B preserves gradient through the node chain; groups still use H.
Same/Diff connectivity remains dense [B,N,N], row=target and column=source.
Gather at most W historical K/V positions before attention. The history scope
selects either all source modalities or only the receiving modality.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import GateUpdate
from .gated_local import GatedRoleScanBlock
from .relational_graph import RelationalGraphLayer
from .adjacency import (adjacency_from_neighbors, build_speaker_adjacency,
                        mask_dense_adjacency)


def attention_messages(query, keys, values, mask, normalization="joint", *, scores=None):
    """[rows,d], [rows,K,M,d], [rows,K] -> messages [rows,K,d], effective weights.

    Empty rows have exactly zero weights and finite gradients. Joint weights sum
    to one across K*M; per_modality weights sum to one over K in each modality.
    """
    if scores is None:
        scores = (query[:, None, None].float() * keys.float()).sum(-1) / math.sqrt(query.shape[-1])
    elif scores.shape != keys.shape[:-1]:
        raise ValueError('Precomputed attention scores must match [rows, sources, modalities]')
    else:
        scores = scores.float()
    expanded_mask = mask.unsqueeze(-1).expand_as(scores)
    scores = scores.masked_fill(~expanded_mask, -torch.inf)
    scores = torch.where(mask.any(-1)[:, None, None], scores, torch.zeros_like(scores))
    if normalization == "joint":
        weights = scores.flatten(1).softmax(-1).reshape_as(scores)
    elif normalization == 'per_modality':
        weights = scores.softmax(dim=1)
    else:
        raise ValueError(f"Unknown normalization: {normalization}")
    weights = weights.masked_fill(~expanded_mask, 0)
    messages = (weights.to(values.dtype).unsqueeze(-1) * values).sum(dim=2)
    return messages, weights



def attention_pool(query, keys, values, mask, reduction="mean", *, scores=None):
    """Sum, legacy source-count mean, or mean of separate modality contexts.

    sum: joint softmax over source time x modality, no additional division.
    mean: same joint softmax, divide by valid utterances * source modalities.
    modality_mean: softmax over time separately for each source modality, sum
    over time, then average modality contexts. No utterance-count division.
    Empty groups remain zero. Preserve legacy operations exactly for old modes.
    """
    if reduction == 'modality_mean':
        messages, weights = attention_messages(query, keys, values, mask,
                                               'per_modality', scores=scores)
    elif scores is None:
        messages, weights = attention_messages(query, keys, values, mask)
    else:
        messages, weights = attention_messages(query, keys, values, mask, scores=scores)
    pooled = messages.sum(dim=1)
    if reduction == "mean":
        count = (mask.sum(dim=1) * values.shape[2]).clamp_min(1)
        pooled = pooled / count.to(pooled.dtype).unsqueeze(-1)
    elif reduction == 'modality_mean':
        pooled = pooled / values.shape[2]
    elif reduction != "sum":
        raise ValueError(f"Unknown attention pool reduction: {reduction}")
    return pooled, weights


class AdditiveRelationScorer(nn.Module):
    """GAT-style scoring on retained Q/K, without per-edge concatenation.

    e = LeakyReLU(a_target^T Q_i + a_source^T K_j + a_relation^T e_R).
    Value projection, graph structure, joint softmax and role pooling stay separate.
    """
    negative_slope = 0.2

    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(3, hidden))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, query, keys, relation_embedding):
        weight = self.weight.float()
        target = (query.float() * weight[0]).sum(-1)[:, None, None]
        source = (keys.float() * weight[1]).sum(-1)
        relation = (relation_embedding.float() * weight[2]).sum()
        return F.leaky_relu(target + source + relation, self.negative_slope)


def pack_role_tokens(tokens, present):
    """Compact present roles in their original order; padding stays after the read.

    tokens [rows,roles,d], present [rows,roles]. The target read is always
    present for scanned rows. Return the padded sequence and the read position.
    """
    positions = (present.long().cumsum(1) - 1).clamp_min(0)
    packed = torch.zeros_like(tokens).scatter_add(
        1, positions.unsqueeze(-1).expand_as(tokens), tokens * present.unsqueeze(-1))
    return packed, present.sum(1) - 1


def dense_adjacent_features(adjacency, features):
    """A_adj @ H within one modality; A_adj is constrained to its subdiagonal."""
    # Preserve the source dtype: AMP must not introduce an extra cast before
    # the existing adjacent projection compared with the former shifted H.
    with torch.autocast(device_type=features.device.type, enabled=False):
        return torch.bmm(adjacency.to(features.dtype), features)


class AttentionGraphLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.graph_update_mode != "attention_joint":
            raise ValueError("AttentionGraphLayer requires attention_joint")
        d = cfg.hidden
        self.window = cfg.local_window
        self.chunk_size = cfg.attention_chunk_size
        self.adjacent_source = cfg.attention_adjacent_source
        self.pool_reduction = cfg.attention_pool_reduction
        self.attention_score = cfg.attention_score
        self.history_scope = cfg.attention_history_scope
        self.merge_same_diff = cfg.attention_relation_grouping == "merge_same_diff"
        history_roles = ("history",) if self.merge_same_diff else ("diff", "same")
        pooled_order = (*history_roles, "adjacent", "target")
        scan_order = pooled_order if self.merge_same_diff else cfg.attention_role_order.split("_")
        self.role_indices = tuple(pooled_order.index(role) for role in scan_order)
        self.modalities = tuple(cfg.modalities)
        # Q/K/V projections are shared BETWEEN groups within this layer, while
        # each group has its own softmax denominator and role embedding.
        self.pre_norm = nn.ModuleDict({m: nn.LayerNorm(d) for m in self.modalities})
        self.query = nn.ModuleDict({m: nn.Linear(d, d, bias=False) for m in self.modalities})
        self.key = nn.ModuleDict({m: nn.Linear(d, d, bias=False) for m in self.modalities})
        self.value = nn.ModuleDict({m: nn.Linear(d, d, bias=False) for m in self.modalities})
        self.relation_embedding = nn.ParameterDict({
            role: nn.Parameter(torch.zeros(d)) for role in history_roles})
        self.adjacent_proj = nn.ModuleDict({m: nn.Linear(d, d) for m in self.modalities})
        self.adjacent_embedding = nn.Parameter(torch.zeros(d))
        self.read_proj = nn.ModuleDict({m: nn.Linear(d, d) for m in self.modalities})
        self.read_embedding = nn.ParameterDict({m: nn.Parameter(torch.zeros(d)) for m in self.modalities})
        self.scan = nn.ModuleDict({m: GatedRoleScanBlock(
            d, cfg.d_state, cfg.d_conv, no_selective_scan=cfg.no_selective_scan)
            for m in self.modalities})
        self.update = nn.ModuleDict({m: GateUpdate(d, cfg.dropout) for m in self.modalities})
        if cfg.graph_gate == "off":
            # Keep the same initialization for the remaining parameters.
            for update in self.update.values():
                update.gate = None
        if self.attention_score == 'gat':
            # Isolate new initialization so subsequent layers/classifier and
            # common weights match a same-seed dot-product control.
            with torch.random.fork_rng(devices=[]):
                self.gat_scorer = nn.ModuleDict({m: AdditiveRelationScorer(d) for m in self.modalities})
            # Separate from the retained post-pooling relation embeddings.
            self.score_relation_embedding = nn.ParameterDict({
                role: nn.Parameter(torch.zeros(d)) for role in history_roles})

    def _pool_relation_rows(self, query, keys, values, target_rows, diff_mask,
                            same_mask, modality):
        # target_rows are flattened B*N indices. Gather only the chronological
        # interval [i-W, i). Restrict modalities before gathering the window.
        if self.history_scope == 'intra':
            source_modality = self.modalities.index(modality)
            keys = keys[:, :, source_modality:source_modality + 1]
            values = values[:, :, source_modality:source_modality + 1]
        length = keys.shape[1]
        width = min(self.window, max(0, length - 1))
        dialogue_rows = torch.div(target_rows, length, rounding_mode='floor')
        positions = (target_rows.remainder(length)[:, None] - width
                     + torch.arange(width, device=keys.device)[None])
        present_sources = positions >= 0
        source_indices = positions.clamp_min(0)
        source_keys = keys[dialogue_rows[:, None], source_indices]
        source_values = values[dialogue_rows[:, None], source_indices]
        # Near the start of a dialogue, clamped negative positions are padding,
        # not repeated edges to source0. Preserve any explicitly blocked edges.
        diff_window = diff_mask.gather(1, source_indices)
        same_window = same_mask.gather(1, source_indices)
        masks = ({"history": diff_window | same_window} if self.merge_same_diff
                 else {"diff": diff_window, "same": same_window})
        tokens, present = [], []
        for role, mask in masks.items():
            mask = mask & present_sources
            scores = None
            if self.attention_score == "gat":
                scores = self.gat_scorer[modality](
                    query, source_keys, self.score_relation_embedding[role])
            pooled, _ = attention_pool(query, source_keys, source_values, mask,
                                       self.pool_reduction, scores=scores)
            tokens.append(pooled + self.relation_embedding[role])
            present.append(mask.any(-1))
        return tokens, present

    def _role_rows(self, query, keys, values, target_rows, diff_mask, same_mask,
                   adjacent, adjacent_mask, read, modality):
        tokens, present = self._pool_relation_rows(
            query, keys, values, target_rows, diff_mask, same_mask, modality)
        tokens.extend((adjacent + self.adjacent_embedding, read))
        present.extend((adjacent_mask, torch.ones_like(adjacent_mask)))
        return pack_role_tokens(
            torch.stack([tokens[index] for index in self.role_indices], dim=1),
            torch.stack([present[index] for index in self.role_indices], dim=1))

    def _scan_rows(self, *args):
        sequence, read_position = self._role_rows(*args)
        modality = args[-1]
        return self.scan[modality](sequence, read_position)

    @staticmethod
    def _scatter_context(node, rows, chunks):
        flat_node = node.reshape(-1, node.shape[-1])
        output = torch.zeros_like(flat_node)
        if chunks:
            output = output.index_copy(0, rows, torch.cat(chunks).to(output.dtype))
        return output.reshape_as(node)

    def _finish_scan_rows(self, node, valid, rows, chunks, modality):
        context = self._scatter_context(node, rows, chunks)
        return self.update[modality](node, context, valid)

    def _updated_adjacent_nodes(self, H, valid, queries, keys, values, diff_mask,
                                same_mask, adjacent_mask, read, active, modality):
        """B: target i waits for Y_(i-1), while group queries/keys/values stay from H.

        Batch dialogues at the same time step. Never detach Y_(i-1): this is
        feature recurrence across targets, not reuse of the inner SSM state.
        """
        B, N, d = H.shape
        nodes = []
        previous = H.new_zeros(B, d)
        batch_offsets = torch.arange(B, device=H.device) * N
        for time in range(N):
            all_rows = batch_offsets + time
            rows = all_rows[active[all_rows]]
            # Same normalization/projection as A, but applied to updated Y.
            adjacent = self.adjacent_proj[modality](self.pre_norm[modality](previous))
            chunks = []
            for chunk in rows.split(self.chunk_size):
                # split() on an empty tensor returns one empty chunk. CUDA scan
                # cannot consume that batch (notably at time0 and window0).
                if chunk.numel() == 0:
                    continue
                dialogue_rows = torch.div(chunk, N, rounding_mode='floor')
                inputs = (queries[chunk], keys, values, chunk, diff_mask[chunk],
                          same_mask[chunk], adjacent[dialogue_rows],
                          adjacent_mask[chunk], read[chunk], modality)
                chunks.append(self._scan_rows(*inputs))
            dialogue_rows = torch.div(rows, N, rounding_mode='floor')
            current = self._finish_scan_rows(H[:, time], valid[:, time], dialogue_rows,
                                             chunks, modality)
            nodes.append(current)
            previous = current
        return torch.stack(nodes, dim=1)

    def forward(self, H, diff, same, valid, *, adjacency=None):
        B, N, d = H[self.modalities[0]].shape
        if adjacency is None:
            adjacency = adjacency_from_neighbors(diff, same, valid, self.window)
        else:
            adjacency = mask_dense_adjacency(adjacency, valid, self.window)
        normed = {m: self.pre_norm[m](H[m]) for m in self.modalities}
        keys = torch.stack([self.key[m](normed[m]) for m in self.modalities], 2)
        values = torch.stack([self.value[m](normed[m]) for m in self.modalities], 2)
        diff_mask = adjacency['diff'].reshape(B * N, N)
        same_mask = adjacency['same'].reshape(B * N, N)
        adjacent_mask = adjacency['adjacent'].any(-1).reshape(-1)
        diff_present, same_present = diff_mask.any(-1), same_mask.any(-1)
        history_present = diff_present | same_present
        active = (history_present | adjacent_mask) & valid.reshape(-1)
        history_count = (history_present.long() if self.merge_same_diff
                         else diff_present.long() + same_present.long())
        role_count = history_count + adjacent_mask.long() + 1
        diagnostics = {
            'diff': {'neighbor_count': diff_mask.sum(-1).reshape(B, N).detach()},
            'same': {'neighbor_count': same_mask.sum(-1).reshape(B, N).detach()},
            'adjacent_present': adjacent_mask.reshape(B, N).detach(),
            'scan_token_count': (role_count * active).reshape(B, N).detach(),
        }
        rows = active.nonzero(as_tuple=True)[0]
        result = {}
        for m in self.modalities:
            queries = self.query[m](normed[m]).reshape(B * N, d)
            read = (self.read_proj[m](normed[m]) + self.read_embedding[m]).reshape(B * N, d)
            if self.adjacent_source == "updated":
                result[m] = self._updated_adjacent_nodes(
                    H[m], valid, queries, keys, values, diff_mask,
                    same_mask, adjacent_mask, read, active, m)
                continue
            # Adjacent adjacency only allows source i-1 in the same modality.
            prev_features = dense_adjacent_features(adjacency['adjacent'], normed[m])
            adjacent = self.adjacent_proj[m](prev_features).reshape(B * N, d)
            chunks = []
            for chunk in rows.split(self.chunk_size):
                if chunk.numel() == 0:
                    continue
                inputs = (queries[chunk], keys, values, chunk, diff_mask[chunk],
                          same_mask[chunk], adjacent[chunk],
                          adjacent_mask[chunk], read[chunk], m)
                chunks.append(self._scan_rows(*inputs))
            result[m] = self._finish_scan_rows(H[m], valid, rows, chunks, m)
        return result, diagnostics


class AttentionGraphEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.window = cfg.local_window
        layer = AttentionGraphLayer if cfg.graph_update_mode == "attention_joint" else RelationalGraphLayer
        self.layers = nn.ModuleList(layer(cfg) for _ in range(cfg.graph_layers))
        self.final_norm = nn.ModuleDict({
            m: nn.LayerNorm(cfg.hidden) for m in cfg.modalities})

    def forward(self, H, diff, same, valid, *, speakers=None, adjacency=None):
        # Build structural matrices once per encoder call, reuse across layers.
        # Attention coefficients still depend on each layer's current features.
        if adjacency is None:
            adjacency = (build_speaker_adjacency(speakers, valid, self.window)
                         if speakers is not None else
                         adjacency_from_neighbors(diff, same, valid, self.window))
        diagnostics = {}
        for index, layer in enumerate(self.layers):
            H, diagnostics[index] = layer(H, diff, same, valid, adjacency=adjacency)
        mask = valid.unsqueeze(-1)
        return {m: norm(H[m]) * mask.to(H[m].dtype) for m, norm in self.final_norm.items()}, diagnostics
