"""Exact n-gram lookup with context-dependent sparse logit corrections."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class CSTMZeroEmbedding(nn.Embedding):
    """Zero initialization must survive Hugging Face post_init."""


class CSTM(nn.Module):
    def __init__(self, options, hidden_size, vocab_size, eps):
        super().__init__()
        self.vocab_size = vocab_size
        if vocab_size ** 3 >= 2**63:
            raise ValueError("CSTM trigram keys exceed signed int64")
        self.counts = tuple(options["entry_counts"])
        self.k = options["candidate_count"]
        self.rank = options["query_rank"]
        if (len(self.counts) != 2 or any(type(n) is not int or n < 0 for n in self.counts)
                or type(self.k) is not int or self.k < 1
                or type(self.rank) is not int or self.rank < 1):
            raise ValueError("Invalid CSTM dimensions")
        if options.get("lookup_version") != "exact_radix_v1":
            raise ValueError("Unsupported CSTM lookup version")
        rows = 1 + sum(self.counts)
        # Row zero is the miss sentinel. These persistent buffers travel in HF weights.
        self.register_buffer("keys2", torch.zeros(self.counts[0], dtype=torch.int64))
        self.register_buffer("keys3", torch.zeros(self.counts[1], dtype=torch.int64))
        self.register_buffer("token_ids", torch.full((rows, self.k), -1, dtype=torch.int32))
        self.bias = CSTMZeroEmbedding(rows, self.k, padding_idx=0)
        self.weights = CSTMZeroEmbedding(rows, self.k * self.rank, padding_idx=0)
        nn.init.zeros_(self.bias.weight)
        nn.init.zeros_(self.weights.weight)
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.query = nn.Linear(hidden_size, self.rank, bias=False)
        self.scale = 1 / math.sqrt(self.rank)

    def bucket_ids(self, input_ids):
        """Entry for history ending at each input position, inclusive."""
        ids = input_ids.long()
        padded = F.pad(ids, (2, 0), value=-1)
        previous, older = padded[:, 1:-1], padded[:, :-2]
        key2 = previous * self.vocab_size + ids
        key3 = older * self.vocab_size**2 + key2
        entries = torch.zeros_like(ids)
        offset = 1
        for keys, key, available in (
            (self.keys2, key2, previous >= 0),
            (self.keys3, key3, older >= 0),
        ):
            if keys.numel():
                index = torch.searchsorted(keys, key.contiguous())
                safe = index.clamp_max(keys.numel() - 1)
                hit = available & (index < keys.numel()) & (keys[safe] == key)
                entries = torch.where(hit, index + offset, entries)
            offset += keys.numel()
        return entries

    def forward(self, entries, hidden_states, logits):
        ids = self.token_ids[entries]
        valid = (entries[..., None] > 0) & (ids >= 0)
        q = self.query(self.norm(hidden_states))
        matrix = self.weights(entries).reshape(*entries.shape, self.k, self.rank)
        scores = self.bias(entries) + (matrix.float() * q.float().unsqueeze(-2)).sum(-1) * self.scale
        scores = scores.masked_fill(~valid, 0).to(logits.dtype)
        return logits.scatter_add(-1, ids.clamp_min(0).long(), scores)
