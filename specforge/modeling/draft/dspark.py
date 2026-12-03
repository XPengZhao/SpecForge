# coding=utf-8
"""DSpark draft model entry point and Markov heads."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

from .dflash import DFlashDraftModel
from .markov_engram import EngramMemory, EngramValueProjection, EngramVectorGateProjection
from .registry import register_draft


def _sample(logits: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
    if temperature < 1e-5:
        return torch.argmax(logits, dim=-1)
    batch_size, seq_len, vocab_size = logits.shape
    flat_logits = logits.reshape(-1, vocab_size) / temperature
    probs = torch.softmax(flat_logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).view(batch_size, seq_len)


class AcceptRatePredictor(nn.Module):
    """Predict target/draft distribution acceptance probability per draft step."""

    def __init__(self, input_dim: int, *, bias: bool = True):
        super().__init__()
        self.proj = nn.Linear(int(input_dim), 1, bias=bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(features).squeeze(-1)


class VanillaMarkovHead(nn.Module):
    """Low-rank previous-token logit bias used by DSpark."""

    def __init__(self, *, vocab_size: int, markov_rank: int):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.markov_rank = int(markov_rank)
        self.markov_head_type = "vanilla"
        if self.markov_rank <= 0:
            raise ValueError(f"markov_rank must be > 0, got {self.markov_rank}")
        self.markov_w1 = nn.Embedding(self.vocab_size, self.markov_rank)
        self.markov_w2 = nn.Linear(self.markov_rank, self.vocab_size, bias=False)

    def get_prev_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_w1(token_ids.long())

    def project_bias(self, latent_states: torch.Tensor) -> torch.Tensor:
        return self.markov_w2(latent_states)

    def compute_step_bias(
        self,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        del hidden_states
        return self.project_bias(self.get_prev_embeddings(token_ids))

    def apply_step_logits(
        self,
        logits: torch.Tensor,
        *,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return logits + self.compute_step_bias(token_ids, hidden_states)

    def apply_block_logits(
        self,
        base_logits: torch.Tensor,
        *,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if base_logits.size(-2) == 0:
            return base_logits
        return base_logits + self.compute_step_bias(token_ids, hidden_states)

    def sample_block_tokens(
        self,
        base_logits: torch.Tensor,
        *,
        first_prev_token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
        temperature: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, proposal_len = base_logits.shape[:2]
        if proposal_len == 0:
            empty_tokens = torch.empty(
                batch_size,
                0,
                dtype=torch.long,
                device=base_logits.device,
            )
            return empty_tokens, base_logits

        sampled_tokens = []
        corrected_logits = []
        prev_token_ids = first_prev_token_ids.long()
        for step_idx in range(proposal_len):
            step_hidden = None if hidden_states is None else hidden_states[:, step_idx]
            step_logits = self.apply_step_logits(
                base_logits[:, step_idx],
                token_ids=prev_token_ids,
                hidden_states=step_hidden,
            )
            corrected_logits.append(step_logits.unsqueeze(1))
            next_token_ids = _sample(
                step_logits.unsqueeze(1),
                temperature=temperature,
            ).squeeze(1)
            sampled_tokens.append(next_token_ids)
            prev_token_ids = next_token_ids
        return torch.stack(sampled_tokens, dim=1), torch.cat(corrected_logits, dim=1)


class EngramMarkovHead(VanillaMarkovHead):
    def __init__(self, config, options, rank, initialize_memory=None):
        super().__init__(vocab_size=config.vocab_size, markov_rank=rank)
        self.markov_head_type = "engram"
        # Shared weights and the subsequent training RNG stream must start
        # exactly as in vanilla. Training constructs the draft on CPU.
        device = self.markov_w1.weight.device
        devices = [] if device.type in ("cpu", "meta") else [device]
        with torch.random.fork_rng(
            devices=devices, device_type=device.type if devices else "cuda"
        ):
            seed = torch.initial_seed() ^ 0x454E4752414D
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.get_device_module(device).device(device):
                    torch.get_device_module(device).manual_seed(seed)
            self.memory = EngramMemory(
                options, config.hidden_size, rank, config.rms_norm_eps
            )
            if initialize_memory is not None:
                # HF post_init will skip this already-initialized subtree.
                self.memory.apply(initialize_memory)

    def compute_step_bias(self, token_ids, hidden_states, *, bucket_ids=None):
        if bucket_ids is None:
            raise ValueError("Engram requires causal bucket IDs for each prediction")
        correction = self.memory(bucket_ids, hidden_states)
        latent = self.get_prev_embeddings(token_ids) + correction
        return self.project_bias(latent)

    def apply_block_logits(self, base_logits, *, token_ids, hidden_states, bucket_ids):
        return base_logits + self.compute_step_bias(
            token_ids, hidden_states, bucket_ids=bucket_ids
        )


class GatedMarkovHead(VanillaMarkovHead):
    def __init__(self, *, vocab_size: int, markov_rank: int, hidden_size: int):
        super().__init__(vocab_size=vocab_size, markov_rank=markov_rank)
        self.markov_head_type = "gated"
        self.gate_proj = nn.Linear(hidden_size + markov_rank, markov_rank)

    def compute_gate(
        self,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if hidden_states is None:
            raise ValueError("gated Markov head requires hidden_states")
        prev_embeddings = self.get_prev_embeddings(token_ids)
        gate_inputs = torch.cat([hidden_states, prev_embeddings], dim=-1)
        return torch.sigmoid(self.gate_proj(gate_inputs))

    def compute_step_bias(
        self,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        prev_embeddings = self.get_prev_embeddings(token_ids)
        gate = self.compute_gate(token_ids, hidden_states).to(prev_embeddings.dtype)
        return self.project_bias(gate * prev_embeddings)


class RNNMarkovHead(VanillaMarkovHead):
    """Recurrent DSpark Markov head unrolled inside one draft block."""

    def __init__(self, *, vocab_size: int, markov_rank: int, hidden_size: int):
        super().__init__(vocab_size=vocab_size, markov_rank=markov_rank)
        self.markov_head_type = "rnn"
        self.state_size = markov_rank
        self.joint_proj = nn.Linear(2 * markov_rank + hidden_size, 3 * markov_rank)

    def _rnn_step(
        self,
        state: torch.Tensor,
        prev_embeddings: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.cat([state, prev_embeddings, hidden_states], dim=-1)
        gate_raw, candidate_raw, output_raw = self.joint_proj(z).chunk(3, dim=-1)
        gate = torch.sigmoid(gate_raw)
        candidate = torch.tanh(candidate_raw)
        new_state = gate * state + (1.0 - gate) * candidate
        return new_state, self.project_bias(torch.tanh(output_raw))

    def compute_step_bias(
        self,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if hidden_states is None:
            raise ValueError("rnn Markov head requires hidden_states")
        prev_embeddings = self.get_prev_embeddings(token_ids)
        state = torch.zeros_like(prev_embeddings)
        _, bias = self._rnn_step(state, prev_embeddings, hidden_states)
        return bias

    def apply_block_logits(
        self,
        base_logits: torch.Tensor,
        *,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if hidden_states is None:
            raise ValueError("rnn Markov head requires hidden_states")
        block_size = base_logits.size(-2)
        if block_size == 0:
            return base_logits

        state = torch.zeros(
            *base_logits.shape[:-2],
            self.markov_rank,
            device=base_logits.device,
            dtype=hidden_states.dtype,
        )
        output_logits = []
        for step_idx in range(block_size):
            prev_emb = self.get_prev_embeddings(token_ids[..., step_idx])
            state, bias = self._rnn_step(
                state,
                prev_emb,
                hidden_states[..., step_idx, :],
            )
            output_logits.append(base_logits[..., step_idx, :] + bias)
        return torch.stack(output_logits, dim=-2)

    def sample_block_tokens(
        self,
        base_logits: torch.Tensor,
        *,
        first_prev_token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
        temperature: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if hidden_states is None:
            raise ValueError("rnn Markov head requires hidden_states")
        batch_size, proposal_len = base_logits.shape[:2]
        if proposal_len == 0:
            empty_tokens = torch.empty(
                batch_size,
                0,
                dtype=torch.long,
                device=base_logits.device,
            )
            return empty_tokens, base_logits

        state = torch.zeros(
            batch_size,
            self.markov_rank,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        sampled_tokens = []
        corrected_logits = []
        prev_token_ids = first_prev_token_ids.long()
        for step_idx in range(proposal_len):
            prev_emb = self.get_prev_embeddings(prev_token_ids)
            state, bias = self._rnn_step(state, prev_emb, hidden_states[:, step_idx])
            step_logits = base_logits[:, step_idx] + bias
            corrected_logits.append(step_logits.unsqueeze(1))
            next_token_ids = _sample(
                step_logits.unsqueeze(1),
                temperature=temperature,
            ).squeeze(1)
            sampled_tokens.append(next_token_ids)
            prev_token_ids = next_token_ids
        return torch.stack(sampled_tokens, dim=1), torch.cat(corrected_logits, dim=1)


def build_markov_head(
    config, dspark_config: dict, *, initialize_memory=None
) -> Optional[nn.Module]:
    markov_rank = int(dspark_config.get("markov_rank", 0) or 0)
    if markov_rank < 0:
        raise ValueError(f"markov_rank must be >= 0, got {markov_rank}")
    markov_head_type = str(dspark_config.get("markov_head_type", "vanilla")).lower()
    if markov_rank == 0:
        if markov_head_type == "engram":
            raise ValueError("Engram requires markov_rank > 0")
        return None

    if markov_head_type == "vanilla":
        return VanillaMarkovHead(
            vocab_size=config.vocab_size,
            markov_rank=markov_rank,
        )
    if markov_head_type == "engram":
        return EngramMarkovHead(
            config, dspark_config["engram"], markov_rank, initialize_memory
        )
    if markov_head_type == "gated":
        return GatedMarkovHead(
            vocab_size=config.vocab_size,
            markov_rank=markov_rank,
            hidden_size=config.hidden_size,
        )
    if markov_head_type == "rnn":
        return RNNMarkovHead(
            vocab_size=config.vocab_size,
            markov_rank=markov_rank,
            hidden_size=config.hidden_size,
        )
    raise ValueError(f"Unsupported markov_head_type: {markov_head_type!r}")


@register_draft
class DSparkDraftModel(DFlashDraftModel):
    """DFlash backbone with DSpark Markov/confidence heads."""

    expected_projector_type = "dspark"

    def __init__(self, config) -> None:
        dflash_config = getattr(config, "dflash_config", None) or {}
        projector_type = dflash_config.get("projector_type")
        if projector_type is None:
            dflash_config["projector_type"] = self.expected_projector_type
            config.dflash_config = dflash_config
        elif projector_type != self.expected_projector_type:
            raise ValueError(
                "DSparkDraftModel requires " "dflash_config.projector_type='dspark'."
            )
        super().__init__(config)

    def _init_weights(self, module):
        if isinstance(module, EngramVectorGateProjection):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
            return
        super()._init_weights(module)
        if isinstance(module, EngramValueProjection):
            nn.init.zeros_(module.weight)

    def _init_draft_head(self, config, dflash_config: dict) -> None:
        self.sample_from_anchor = getattr(config, "sample_from_anchor", True)
        if not isinstance(self.sample_from_anchor, bool):
            raise ValueError("sample_from_anchor must be a boolean")
        self.pos0_no_markov = dflash_config.get("pos0_no_markov", False)
        if not isinstance(self.pos0_no_markov, bool):
            raise ValueError("pos0_no_markov must be a boolean")
        self.markov_head = build_markov_head(
            config, dflash_config, initialize_memory=self._initialize_weights
        )
        self.requires_engram_history = isinstance(self.markov_head, EngramMarkovHead)
        self.requires_anchor_engram = (
            self.requires_engram_history
            and self.markov_head.memory.anchor_injection_layer is not None
        )
        if self.requires_anchor_engram:
            if self.markov_head.memory.anchor_injection_layer >= len(self.layers):
                raise ValueError(
                    "anchor_injection_layer must index an existing backbone layer"
                )
        confidence_alpha = float(dflash_config.get("confidence_head_alpha", 0.0) or 0.0)
        self.enable_confidence_head = bool(
            dflash_config.get("enable_confidence_head", confidence_alpha > 0.0)
        )
        self.confidence_head_with_markov = bool(
            dflash_config.get("confidence_head_with_markov", False)
        )
        if self.confidence_head_with_markov and self.markov_head is None:
            raise ValueError(
                "confidence_head_with_markov=True requires markov_rank > 0"
            )

        self.confidence_head = None
        if self.enable_confidence_head:
            input_dim = config.hidden_size
            if self.confidence_head_with_markov:
                input_dim += self.markov_head.markov_rank
            self.confidence_head = AcceptRatePredictor(input_dim=input_dim)

    def _prepare_layer_input(
        self, layer_idx, hidden_states, anchor_bucket_ids, anchor_keep_mask
    ):
        if (
            not self.requires_anchor_engram
            or layer_idx != self.markov_head.memory.anchor_injection_layer
        ):
            return hidden_states
        if anchor_bucket_ids is None or anchor_keep_mask is None:
            raise ValueError(
                "Anchor Engram requires causal anchor buckets and a block keep mask"
            )
        block_width = self.block_size + int(not self.sample_from_anchor)
        blocks = hidden_states.unflatten(1, (-1, block_width))
        if anchor_bucket_ids.shape != (
            *blocks.shape[:2], len(self.markov_head.memory.tables)
        ):
            raise ValueError("Anchor Engram buckets must have shape [batch, blocks, heads]")
        if anchor_keep_mask.shape != blocks.shape[:2]:
            raise ValueError("Anchor Engram keep mask must have shape [batch, blocks]")
        memory = self.markov_head.memory
        correction = memory.anchor_readout(
            memory.lookup(anchor_bucket_ids), blocks[:, :, 0]
        )
        correction = correction * anchor_keep_mask.to(correction.dtype).unsqueeze(-1)
        anchor = blocks[:, :, :1] + correction.unsqueeze(2)
        return torch.cat((anchor, blocks[:, :, 1:]), dim=2).flatten(1, 2)

    def apply_logits_head(
        self,
        base_logits: torch.Tensor,
        *,
        prev_token_ids: Optional[torch.Tensor] = None,
        prev_token_embeddings: Optional[torch.Tensor] = None,
        hidden_states: torch.Tensor,
        engram_bucket_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del prev_token_embeddings
        if self.markov_head is None:
            return base_logits
        if prev_token_ids is None:
            raise ValueError("DSparkDraftModel requires prev_token_ids")
        draft_logits = self.markov_head.apply_block_logits(
            base_logits,
            token_ids=prev_token_ids,
            hidden_states=hidden_states,
            **({"bucket_ids": engram_bucket_ids} if self.requires_engram_history else {}),
        )
        if self.pos0_no_markov and draft_logits.shape[-2] > 0:
            # Ablation: the first predicted position of each block keeps the
            # backbone's logits; only later positions receive the Markov bias
            # (the head still computes position 0, its contribution is simply
            # overwritten here).
            draft_logits[..., 0, :] = base_logits[..., 0, :]
        return draft_logits

    def _sample_draft_tokens(self, target, draft_hidden, block_output_ids):
        if self.requires_engram_history:
            raise NotImplementedError(
                "Engram generation requires pre-anchor token history"
            )
        return super()._sample_draft_tokens(target, draft_hidden, block_output_ids)

    def predict_confidence(
        self,
        hidden_states: torch.Tensor,
        *,
        prev_token_ids: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if self.confidence_head is None:
            return None
        if self.confidence_head_with_markov:
            assert self.markov_head is not None
            if prev_token_ids is None:
                raise ValueError("prev_token_ids is required for Markov confidence")
            prev_embeddings = self.markov_head.get_prev_embeddings(prev_token_ids).to(
                hidden_states.dtype
            )
            hidden_states = torch.cat([hidden_states, prev_embeddings], dim=-1)
        return self.confidence_head(hidden_states).float()


__all__ = [
    "AcceptRatePredictor",
    "DSparkDraftModel",
    "GatedMarkovHead",
    "RNNMarkovHead",
    "VanillaMarkovHead",
    "build_markov_head",
]
