"""Token-ID memory for the DSpark Markov head. No target-side capture is required."""

import math

import torch
from torch import nn
from torch.nn import functional as F

# Key pattern per hash head, as the n-gram positions it mixes. Offsets count
# back from the candidate token: 0 = the candidate itself, 1 = the previous
# token, 2 = the one before that. Position k is hashed with multipliers[k];
# a head's key is the XOR of the products of its pattern's positions.
# "t-1|t" and "t-2|t-1|t" are the original bigram/trigram keys; keys without
# the candidate ("t-2", "t-1", "t-2|t-1") provide context-only modulation.
_PATTERN_OFFSETS = {
    "t-2": (2,),
    "t-1": (1,),
    "t-2|t": (2, 0),
    "t-2|t-1": (2, 1),
    "t-1|t": (1, 0),
    "t-2|t-1|t": (2, 1, 0),
}


def engram_weight_layout(options):
    """Return the options that must match when loading trained Engram weights."""
    if options is None:
        return None
    layout = {key: value for key, value in options.items() if key != "value_init"}
    # Missing and explicitly disabled gates describe the same old architecture.
    if layout.get("vector_gate") is False:
        layout.pop("vector_gate")
    if layout.get("signed_sqrt_gate") is False:
        layout.pop("signed_sqrt_gate")
    if layout.get("anchor_injection_layer") is None:
        layout.pop("anchor_injection_layer", None)
    return layout


class EngramValueProjection(nn.Linear):
    """Keep the initial Engram residual zero, including after HF post_init."""


class EngramVectorGateProjection(nn.Linear):
    """Zero logits give an identity modulation, 2 * sigmoid(0) = 1."""


class EngramAnchorReadout(nn.Module):
    """Independent context gate and zero-initialized backbone residual readout."""

    def __init__(self, width, hidden_size, eps, signed_sqrt_gate=False):
        super().__init__()
        self.query = nn.Linear(hidden_size, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.query_norm = nn.RMSNorm(width, eps=eps)
        self.key_norm = nn.RMSNorm(width, eps=eps)
        self.value = EngramValueProjection(width, hidden_size, bias=False)
        nn.init.zeros_(self.value.weight)
        self.scale = width ** -0.5
        self.signed_sqrt_gate = signed_sqrt_gate

    def forward(self, memory, hidden):
        q = self.query_norm(self.query(hidden))
        k = self.key_norm(self.key(memory))
        score = (q.float() * k.float()).sum(-1, keepdim=True) * self.scale
        if self.signed_sqrt_gate:
            score = score.abs().clamp_min(1e-6).sqrt() * score.sign()
        value = self.value(memory)
        return score.sigmoid().to(value.dtype) * value


class EngramMemory(nn.Module):
    def __init__(self, config, hidden_size, markov_rank, eps):
        super().__init__()
        self.vector_gate = config.get("vector_gate", False)
        if type(self.vector_gate) is not bool:
            raise ValueError("Engram vector_gate must be a boolean")
        self.signed_sqrt_gate = config.get("signed_sqrt_gate", False)
        if type(self.signed_sqrt_gate) is not bool:
            raise ValueError("Engram signed_sqrt_gate must be a boolean")
        value_init = config.get("value_init", "zero")
        if value_init not in ("zero", "random"):
            raise ValueError("Engram value_init must be zero or random")
        if config.get("hash_version") != "xor_v1":
            raise ValueError("Unsupported Engram hash_version")
        self.heads_per_order = config.get("heads_per_order", 2)
        if type(self.heads_per_order) is not int or self.heads_per_order < 1:
            raise ValueError("Engram heads_per_order must be a positive integer")
        patterns = config.get("head_patterns")
        if patterns is None:
            # Legacy layout: heads_per_order bigram heads, then trigram heads.
            patterns = ["t-1|t"] * self.heads_per_order + [
                "t-2|t-1|t"
            ] * self.heads_per_order
        if not isinstance(patterns, (list, tuple)) or not patterns:
            raise ValueError("Engram head_patterns must be a non-empty list")
        unknown = sorted({p for p in patterns if p not in _PATTERN_OFFSETS})
        if unknown:
            raise ValueError(f"Unsupported Engram head patterns: {unknown}")
        self.pattern_names = tuple(patterns)
        self.patterns = tuple(_PATTERN_OFFSETS[name] for name in self.pattern_names)
        self.bucket_counts = tuple(config["bucket_counts"])
        self.multipliers = tuple(config["hash_multipliers"])
        if (
            len(self.bucket_counts) != len(self.patterns)
            or len(set(self.bucket_counts)) != len(self.bucket_counts)
            or any(type(n) is not int or n < 2 for n in self.bucket_counts)
        ):
            raise ValueError(
                "Engram requires one distinct bucket count >= 2 per hash head"
            )
        if len(self.multipliers) != 3 or any(
            type(n) is not int or n <= 0 or n % 2 == 0 for n in self.multipliers
        ):
            raise ValueError("Engram requires three positive odd hash multipliers")
        head_dim = config["head_dim"]
        if type(head_dim) is not int or head_dim <= 0:
            raise ValueError("Engram head_dim must be a positive integer")
        width = len(self.bucket_counts) * head_dim
        self.tables = nn.ModuleList(
            nn.Embedding(n, head_dim) for n in self.bucket_counts
        )
        self.query = nn.Linear(hidden_size, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        # The zero-initialized subclass is also preserved by HF post_init.
        # A regular Linear follows the same initialization path as the key.
        value_projection = EngramValueProjection if value_init == "zero" else nn.Linear
        self.value = value_projection(width, markov_rank, bias=False)
        if value_init == "zero":
            nn.init.zeros_(self.value.weight)
        self.query_norm = nn.RMSNorm(width, eps=eps)
        self.key_norm = nn.RMSNorm(width, eps=eps)
        self.scale = 1 / math.sqrt(width)
        if self.vector_gate:
            # Preserve the RNG stream used by HF to initialize shared weights.
            device = self.value.weight.device
            devices = [] if device.type in ("cpu", "meta") else [device]
            with torch.random.fork_rng(
                devices=devices, device_type=device.type if devices else "cuda"
            ):
                self.vector_gate_norm = nn.RMSNorm(hidden_size, eps=eps)
                self.vector_gate_proj = EngramVectorGateProjection(hidden_size, markov_rank)
                nn.init.zeros_(self.vector_gate_proj.weight)
                nn.init.zeros_(self.vector_gate_proj.bias)

        self.anchor_injection_layer = config.get("anchor_injection_layer")
        if self.anchor_injection_layer is not None:
            if (
                type(self.anchor_injection_layer) is not int
                or self.anchor_injection_layer < 0
            ):
                raise ValueError(
                    "Engram anchor_injection_layer must be a nonnegative integer or null"
                )
            self.anchor_readout = EngramAnchorReadout(
                width, hidden_size, eps, self.signed_sqrt_gate
            )

    def bucket_ids(self, input_ids):
        """[batch, sequence, heads]; -1 denotes unavailable history for a head's pattern."""
        ids = input_ids.long()
        padded = F.pad(ids, (2, 0), value=-1)
        tokens = (ids, padded[:, 1:-1], padded[:, :-2])  # t, t-1, t-2
        # One multiplier per position, newest to oldest; a head's key is the
        # XOR of the products of the positions its pattern names.
        products = tuple(
            tokens[offset] * self.multipliers[offset] for offset in range(3)
        )
        heads = []
        for count, offsets in zip(self.bucket_counts, self.patterns):
            mixed, valid = 0, ids >= 0
            for offset in offsets:
                mixed = mixed ^ products[offset]
                if offset:
                    valid = valid & (tokens[offset] >= 0)
            heads.append(torch.where(valid, mixed.remainder(count), -1))
        return torch.stack(heads, dim=-1)

    def lookup(self, bucket_ids):
        chunks = []
        for index, table in enumerate(self.tables):
            ids = bucket_ids[..., index]
            row = table(ids.clamp_min(0))
            chunks.append(row * (ids >= 0).unsqueeze(-1))
        return torch.cat(chunks, dim=-1)

    def forward(self, bucket_ids, hidden_states):
        memory = self.lookup(bucket_ids)
        q = self.query_norm(self.query(hidden_states))
        k = self.key_norm(self.key(memory))
        score = (q.float() * k.float()).sum(-1, keepdim=True) * self.scale
        if self.signed_sqrt_gate:
            # Match the original Engram demo; clamp keeps backward finite at zero.
            score = score.abs().clamp_min(1e-6).sqrt() * score.sign()
        gate = score.sigmoid()
        value = self.value(memory)
        if self.vector_gate:
            modulation = 2.0 * self.vector_gate_proj(
                self.vector_gate_norm(hidden_states)
            ).float().sigmoid()
            value = modulation.to(value.dtype) * value
        return gate.to(value.dtype) * value
