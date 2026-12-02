"""Token-ID memory for the DSpark Markov head. No target-side capture is required."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

# Key pattern per hash head, as the n-gram positions it mixes. Offsets count
# back from the last known token: 0 = that token, 1 = its predecessor,
# 2 = the one before that. This is NOT the proposed next-token candidate.
# Position k is hashed with multipliers[k];
# a head's key is the XOR of the products of its pattern's positions.
# "t-1|t" and "t-2|t-1|t" are the original bigram/trigram keys; keys without
# the last known token ("t-2", "t-1", "t-2|t-1") provide older-history modulation.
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
    return layout


class EngramValueProjection(nn.Linear):
    """Keep the initial Engram residual zero, including after HF post_init."""


class EngramVectorGateProjection(nn.Linear):
    """Zero logits give an identity modulation, 2 * sigmoid(0) = 1."""


class EngramCandidateOutputProjection(nn.Linear):
    """Zero-initialized scalar correction, also preserved by HF post_init."""


class EngramMemory(nn.Module):
    def __init__(self, config, hidden_size, markov_rank, eps):
        super().__init__()
        self.readout = config.get("readout", "gated")
        if self.readout not in ("gated", "candidate"):
            raise ValueError("Engram readout must be gated or candidate")
        self.is_candidate = self.readout == "candidate"
        self.vector_gate = config.get("vector_gate", False)
        if type(self.vector_gate) is not bool:
            raise ValueError("Engram vector_gate must be a boolean")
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
        self.memory_width = width
        candidate = config.get("candidate_scorer", {})
        if not isinstance(candidate, dict):
            raise ValueError("Engram candidate_scorer must be an object")
        if not self.is_candidate and candidate:
            raise ValueError("candidate_scorer requires readout=candidate")
        self.use_memory = candidate.get("use_memory", True)
        if type(self.use_memory) is not bool:
            raise ValueError("candidate_scorer.use_memory must be a boolean")
        self.tables = nn.ModuleList(
            nn.Embedding(n, head_dim) for n in self.bucket_counts
            if self.use_memory
        )
        if self.is_candidate:
            if self.vector_gate:
                raise ValueError("candidate readout replaces vector_gate; disable vector_gate")
            self.candidate_count = candidate.get("candidate_count", 32)
            self.projection_dim = candidate.get("projection_dim", 128)
            scorer_hidden_dim = candidate.get("hidden_dim", 128)
            self.chunk_size = candidate.get("chunk_size", 64)
            for name, value in (
                ("candidate_count", self.candidate_count),
                ("projection_dim", self.projection_dim),
                ("hidden_dim", scorer_hidden_dim),
                ("chunk_size", self.chunk_size),
            ):
                if type(value) is not int or value <= 0:
                    raise ValueError(f"candidate_scorer.{name} must be a positive integer")
            p = self.projection_dim
            self.hidden_proj = nn.Linear(hidden_size, p, bias=False)
            self.previous_proj = nn.Linear(hidden_size, p, bias=False)
            self.candidate_proj = nn.Linear(hidden_size, p, bias=False)
            self.memory_proj = nn.Linear(width, p, bias=False) if self.use_memory else None
            self.scorer_in = nn.Linear(4 * p, scorer_hidden_dim)
            self.scorer_out = EngramCandidateOutputProjection(scorer_hidden_dim, 1)
            nn.init.zeros_(self.scorer_out.weight)
            nn.init.zeros_(self.scorer_out.bias)
            return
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
        """Read causal history only; candidate IDs never enter the hash keys."""
        chunks = []
        for index, table in enumerate(self.tables):
            ids = bucket_ids[..., index]
            row = table(ids.clamp_min(0))
            chunks.append(row * (ids >= 0).unsqueeze(-1))
        return torch.cat(chunks, dim=-1)

    def forward(self, bucket_ids, hidden_states):
        if self.is_candidate:
            raise ValueError("candidate readout requires correct_logits and target embeddings")
        memory = self.lookup(bucket_ids)
        q = self.query_norm(self.query(hidden_states))
        k = self.key_norm(self.key(memory))
        gate = ((q.float() * k.float()).sum(-1, keepdim=True) * self.scale).sigmoid()
        value = self.value(memory)
        if self.vector_gate:
            modulation = 2.0 * self.vector_gate_proj(
                self.vector_gate_norm(hidden_states)
            ).float().sigmoid()
            value = modulation.to(value.dtype) * value
        return gate.to(value.dtype) * value

    def _score_candidates(self, hidden, previous_ids, memory_features, candidates, embedding_weight):
        # The target input embedding is frozen and owned by the training wrapper.
        # Do not register a duplicate copy in the draft checkpoint.
        previous = F.embedding(previous_ids.long(), embedding_weight).to(hidden.dtype)
        candidate = F.embedding(candidates, embedding_weight).to(hidden.dtype)
        h = self.hidden_proj(hidden)
        t = self.previous_proj(previous)
        v = self.candidate_proj(candidate)
        count = candidates.shape[-1]
        x = torch.cat(
            [h[:, None].expand(-1, count, -1), t[:, None].expand(-1, count, -1),
             v, memory_features[:, None].expand(-1, count, -1)], dim=-1,
        )
        return self.scorer_out(F.silu(self.scorer_in(x))).squeeze(-1)

    def correct_logits(self, logits, token_ids, hidden_states, bucket_ids, embedding_weight):
        if embedding_weight is None:
            raise ValueError("candidate Engram requires the frozen target input embedding weight")
        if embedding_weight.shape != (logits.shape[-1], self.hidden_proj.in_features):
            raise ValueError("target input embedding shape must match draft vocabulary and hidden size")
        if hidden_states.shape[:-1] != logits.shape[:-1] or token_ids.shape != logits.shape[:-1]:
            raise ValueError("candidate Engram hidden/token positions must match logits")
        if bucket_ids.shape != (*token_ids.shape, len(self.bucket_counts)):
            raise ValueError("candidate Engram buckets must match token positions and hash heads")
        if self.candidate_count > logits.shape[-1]:
            raise ValueError("candidate_count cannot exceed vocabulary size")
        # Selection uses only the actual baseline logits, never teacher labels.
        ids = logits.detach().topk(self.candidate_count, dim=-1).indices
        flat_ids = ids.reshape(-1, self.candidate_count)
        flat_h = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat_t = token_ids.reshape(-1)
        flat_b = bucket_ids.reshape(-1, bucket_ids.shape[-1])
        # One lookup graph per table, shared by all candidate chunks. Putting
        # this in the chunk checkpoint creates a full dense embedding gradient
        # for EVERY chunk (hundreds of table-sized buffers on real runs).
        memory_features = (
            self.memory_proj(self.lookup(flat_b)) if self.use_memory
            else flat_h.new_zeros((flat_h.shape[0], self.projection_dim))
        )
        weight = embedding_weight.detach()
        scores = []
        for start in range(0, flat_h.shape[0], self.chunk_size):
            end = start + self.chunk_size
            args = (flat_h[start:end], flat_t[start:end], memory_features[start:end],
                    flat_ids[start:end], weight)
            # Avoid saving [all positions, K, target hidden size] embeddings
            # for backward; recompute each bounded chunk instead.
            if self.training and torch.is_grad_enabled():
                score = checkpoint(self._score_candidates, *args, use_reentrant=False)
            else:
                score = self._score_candidates(*args)
            scores.append(score)
        if not scores:
            return logits
        correction = torch.cat(scores).reshape_as(ids).to(logits.dtype)
        # Preserve the complete vocabulary and its normalizer for CE/L1/KL
        # and probabilistic verification. This is not a top-k sampler.
        return logits.scatter_add(-1, ids, correction)
