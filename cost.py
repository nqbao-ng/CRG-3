"""Shape-based forward arithmetic accounting, including the selective SSM recurrence.

Convention: one multiply-accumulate = two FLOPs. Count Linear/Conv1d (including
bias), dense adjacency aggregation, attention arithmetic, and the sequential-equivalent
SSM recurrence. Exclude normalization, activations/softmax/transcendentals,
masking, data movement and miscellaneous vector additions. This is an explicit
major-arithmetic estimate, not a hardware instruction count or training FLOPs.
"""
from collections import Counter

import torch.nn as nn

from . import attention_graph
from .state_scan import SelectiveStateScan
from .gated_local import GatedLocalMixer, MeanPooledRoleMixer
from .relational_graph import RelationalMessagePassing


class ForwardCost:
    def __init__(self, model):
        self.model = model
        self.counts = Counter()
        self.handles = []

    def linear(self, module, inputs, output):
        macs = output.numel() * module.in_features
        self.counts['linear_macs'] += macs
        self.counts['linear_flops'] += 2 * macs + (output.numel() if module.bias is not None else 0)

    def conv(self, module, inputs, output):
        # Count every computed convolution output, including padded positions.
        macs = output.numel() * (module.in_channels // module.groups) * module.kernel_size[0]
        self.counts['conv1d_macs'] += macs
        self.counts['conv1d_flops'] += 2 * macs + (output.numel() if module.bias is not None else 0)

    def scan(self, module, inputs, output):
        rows, length = inputs[0].shape[:2]
        tokens = rows * length * module.d_inner
        state = module.d_state
        # Per channel/token: delta*A (S); delta*B*u (2S); state update
        # (2S); state*C reduction (2S-1); D*u+readout (2): 7S+1.
        self.counts['scan_arithmetic_flops'] += tokens * (7 * state + 1)
        self.counts['scan_exp_evaluations_excluded'] += tokens * state + module.d_inner * state
        self.counts['scan_channel_tokens'] += tokens
        self.counts['scan_calls'] += 1

    def role_mean_pool(self, module, inputs, output):
        rows, length, channels = inputs[0].shape
        # Sum present roles and divide; mask/data movement remain excluded.
        # Without read_position, forward computes a causal prefix mean at each token.
        read_position = inputs[1] if len(inputs) > 1 else None
        operations = 2 * length - 1 if read_position is None else length
        self.counts['role_pool_flops'] += rows * operations * channels
        self.counts['role_pool_calls'] += 1

    def gated_local(self, module, inputs, output):
        rows, length, channels = inputs[0].shape
        width = module.kernel_size
        # Actual vectorized arithmetic includes zero-padded source slots.
        # Gates: two C-length dot products + bias + combine = 4C FLOPs/slot.
        # Candidate multiply, gate multiply, reduce K terms, output bias = 3KC.
        # sigmoid/softmax/tanh/SiLU and masks stay excluded by this convention.
        slots = rows * length * width * channels
        # Removing k_l also removes one candidate multiplication per slot.
        self.counts['gated_local_flops'] += 6 * slots
        self.counts['gated_local_calls'] += 1

    def additive_score(self, module, inputs, output):
        rows, width, modalities, hidden = inputs[1].shape
        # Three scalar dot-product terms, then two additions per edge.
        # LeakyReLU stays excluded, as for other activations.
        self.counts['attention_flops'] += (
            (rows + rows * width * modalities + 1) * (2 * hidden - 1)
            + 2 * rows * width * modalities)
        self.counts['gat_score_calls'] += 1

    def relational_message(self, module, inputs, output):
        _, edges = inputs
        self.counts['adjacency_flops'] += 2 * edges.numel() * output.shape[-1]
        if module.score is None:
            self.counts['adjacency_flops'] += output.numel()  # degree normalization
        else:
            self.counts['attention_flops'] += edges.numel()  # target and source score addition

    def __enter__(self):
        for module in self.model.modules():
            if isinstance(module, nn.Linear):
                self.handles.append(module.register_forward_hook(self.linear))
            elif isinstance(module, nn.Conv1d):
                self.handles.append(module.register_forward_hook(self.conv))
            elif isinstance(module, SelectiveStateScan):
                self.handles.append(module.register_forward_hook(self.scan))
            elif isinstance(module, MeanPooledRoleMixer):
                self.handles.append(module.register_forward_hook(self.role_mean_pool))
            elif isinstance(module, GatedLocalMixer):
                self.handles.append(module.register_forward_hook(self.gated_local))
            elif isinstance(module, attention_graph.AdditiveRelationScorer):
                self.handles.append(module.register_forward_hook(self.additive_score))
            elif isinstance(module, RelationalMessagePassing):
                self.handles.append(module.register_forward_hook(self.relational_message))
        self.original_attention = attention_graph.attention_messages

        def counted_attention(query, keys, values, mask, normalization='joint', *, scores=None):
            rows, width, modalities, hidden = keys.shape
            # Dot product (2H-1) plus scale (1); weighted values and their sum.
            self.counts['attention_flops'] += (
                (rows * width * modalities * 2 * hidden if scores is None else 0)
                + rows * width * hidden * (2 * modalities - 1))
            self.counts['attention_calls'] += 1
            return self.original_attention(query, keys, values, mask, normalization, scores=scores)

        attention_graph.attention_messages = counted_attention
        self.original_pool = attention_graph.attention_pool

        def counted_pool(query, keys, values, mask, reduction='mean', *, scores=None):
            # attention_messages counts modality reduction; pooling also reduces time.
            rows, width, _, hidden = keys.shape
            self.counts['attention_flops'] += rows * hidden * max(0, width - 1)
            if reduction in ('mean', 'modality_mean'):
                self.counts['attention_flops'] += rows * hidden  # source-count or modality-count division
            self.counts['attention_pool_calls'] += 1
            return self.original_pool(query, keys, values, mask, reduction, scores=scores)

        attention_graph.attention_pool = counted_pool
        self.original_adjacent = attention_graph.dense_adjacent_features

        def counted_adjacent(adjacency, features):
            batch, targets, sources = adjacency.shape
            self.counts['adjacency_flops'] += 2 * batch * targets * sources * features.shape[-1]
            return self.original_adjacent(adjacency, features)

        attention_graph.dense_adjacent_features = counted_adjacent
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        attention_graph.attention_messages = self.original_attention
        attention_graph.attention_pool = self.original_pool
        attention_graph.dense_adjacent_features = self.original_adjacent

    def result(self):
        result = dict(self.counts)
        result['total_major_arithmetic_flops'] = sum(self.counts[k] for k in (
            'linear_flops', 'conv1d_flops', 'attention_flops', 'scan_arithmetic_flops',
            'gated_local_flops', 'adjacency_flops', 'role_pool_flops'))
        result['gflops'] = result['total_major_arithmetic_flops'] / 1e9
        return result
