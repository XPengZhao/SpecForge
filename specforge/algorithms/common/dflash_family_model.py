# coding=utf-8
"""DFlash-family training models and shared masking helpers."""

import math
from typing import TYPE_CHECKING, Any, Dict, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from specforge.training.profiling import record_draft_positions, region
from specforge.algorithms.common.dspark_metrics import acceptance_stats, tau_loss_terms

if TYPE_CHECKING:
    from specforge.modeling.draft.dflash import DFlashDraftModel

try:
    from torch.nn.attention.flex_attention import create_block_mask

    FLEX_ATTENTION_AVAILABLE = True
except ImportError:
    FLEX_ATTENTION_AVAILABLE = False
    create_block_mask = None

# NPU workaround: flex_attention is not available on Ascend NPU.
if hasattr(torch, "npu") and torch.npu.is_available():
    FLEX_ATTENTION_AVAILABLE = False


_VALID_LOSS_TYPES = {
    "dflash",
    "dpace",
    "dpace-cumulative-confidence-only",
    "dpace-continuation-value-only",
}
_DPACE_LOSS_TYPES = _VALID_LOSS_TYPES - {"dflash"}


def compute_accept_len(
    pred_ids_4d: torch.Tensor,
    target_ids_4d: torch.Tensor,
    valid_mask_4d: torch.Tensor,
) -> torch.Tensor:
    """Compute per-block acceptance length."""
    correct = (pred_ids_4d == target_ids_4d) | (~valid_mask_4d)
    accept_prefix = correct.long().cumprod(dim=2) * valid_mask_4d.long()
    return accept_prefix.sum(dim=2).float()


def create_dflash_sdpa_mask(
    anchor_positions,
    block_keep_mask,
    S,
    block_size,
    device,
    context_window=None,
):
    B, N = anchor_positions.shape
    Q_LEN = N * block_size
    KV_LEN = S + N * block_size

    q_indices = torch.arange(Q_LEN, device=device).view(1, 1, -1, 1)  # (1, 1, Q_LEN, 1)
    kv_indices = torch.arange(KV_LEN, device=device).view(
        1, 1, 1, -1
    )  # (1, 1, 1, KV_LEN)

    q_block_ids = q_indices // block_size

    anchor_expanded = anchor_positions.view(B, 1, N, 1).repeat_interleave(
        block_size, dim=2
    )

    mask_context = (kv_indices < S) & (kv_indices < anchor_expanded)
    if context_window is not None:
        # Match vLLM's sliding-window convention: the configured window
        # includes the current query, leaving window - 1 historical tokens.
        first_context = anchor_expanded - int(context_window) + 1
        mask_context = mask_context & (kv_indices >= first_context)

    is_draft = kv_indices >= S
    kv_block_ids = (kv_indices - S) // block_size
    mask_draft = is_draft & (q_block_ids == kv_block_ids)

    valid_block = block_keep_mask.view(B, 1, N, 1).repeat_interleave(block_size, dim=2)

    final_mask = (mask_context | mask_draft) & valid_block
    return final_mask


def create_dflash_block_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    S: int,
    block_size: int,
    device: torch.device,
    context_window: Optional[int] = None,
):
    """Construct Flex Attention BlockMask for DFlash training.

    KV: [Context (S tokens) | Block_0 | Block_1 | ... | Block_{n-1}]
    Q:  [Block_0 | Block_1 | ... | Block_{n-1}]

    Rules:
      1. Each block sees the configured context window strictly before its anchor.
      2. Intra-block attention is bidirectional.
      3. Different blocks are invisible to each other.
      4. Invalid blocks (block_keep_mask=False) see nothing.
    """

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        safe_q_block_id = q_block_id.clamp(max=N - 1)
        anchor_pos = anchor_positions[b, safe_q_block_id]

        is_context = kv_idx < S
        mask_context = is_context & (kv_idx < anchor_pos)
        if context_window is not None:
            # Match vLLM's sliding-window convention: the configured window
            # includes the current query, leaving window - 1 historical tokens.
            first_context = anchor_pos - int(context_window) + 1
            mask_context = mask_context & (kv_idx >= first_context)

        is_draft = kv_idx >= S
        kv_block_id = (kv_idx - S) // block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)

        is_valid_block = block_keep_mask[b, safe_q_block_id]
        in_bounds = q_block_id < N
        return (mask_context | mask_draft) & is_valid_block & in_bounds

    B, N = anchor_positions.shape
    Q_LEN = N * block_size
    KV_LEN = S + N * block_size

    return create_block_mask(
        dflash_mask_mod, B=B, H=None, Q_LEN=Q_LEN, KV_LEN=KV_LEN, device=device
    )


class OnlineDFlashModel(nn.Module):
    """DFlash online training wrapper with DFlash and D-PACE losses."""

    def __init__(
        self,
        draft_model: "DFlashDraftModel",
        target_lm_head: nn.Module,
        target_embed_tokens: nn.Module,
        mask_token_id: int,
        block_size: int = 16,
        attention_backend: str = "flex_attention",
        num_anchors: int = 512,
        loss_decay_gamma: Optional[float] = None,
        loss_type: str = "dflash",
        dpace_alpha: float = 0.5,
    ):
        super().__init__()
        if loss_type not in _VALID_LOSS_TYPES:
            raise ValueError(
                f"loss_type={loss_type!r}; must be one of {sorted(_VALID_LOSS_TYPES)}"
            )
        if not 0.0 <= dpace_alpha <= 1.0:
            raise ValueError(f"dpace_alpha must be in [0, 1], got {dpace_alpha}")

        self.draft_model = draft_model
        self.lm_head = target_lm_head
        self.embed_tokens = target_embed_tokens
        self.block_size = block_size
        self.query_block_size = block_size
        self.mask_token_id = mask_token_id
        self.attention_backend = attention_backend
        self.num_anchors = num_anchors
        self.loss_decay_gamma = loss_decay_gamma
        self.loss_type = loss_type
        self.dpace_alpha = dpace_alpha

    def _sample_anchor_positions(
        self, seq_len: int, loss_mask: torch.Tensor, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Randomly sample anchor positions per sample; returns (anchors, keep_mask)."""
        bs = self.block_size
        bsz = loss_mask.shape[0]
        max_anchor = max(seq_len - bs, 0)

        valid = loss_mask[:, : max_anchor + 1] > 0.5
        valid_counts = valid.sum(dim=1)
        max_n = min(self.num_anchors, int(valid_counts.max().item()) - 1)

        if max_n <= 0:
            raise ValueError("should preprocess the data.")

        indices = (
            torch.arange(max_anchor + 1, device=device).unsqueeze(0).expand(bsz, -1)
        )
        masked_indices = torch.where(
            valid, indices, torch.tensor(seq_len + 1, device=device)
        )

        random_vals = torch.rand(bsz, max_anchor + 1, device=device)
        random_vals = torch.where(valid, random_vals, torch.tensor(2.0, device=device))

        _, sorted_idx = random_vals.sort(dim=1)
        gathered = torch.gather(masked_indices, 1, sorted_idx)
        anchors = gathered[:, :max_n].sort(dim=1).values

        keep_mask = torch.arange(max_n, device=device).unsqueeze(
            0
        ) < valid_counts.unsqueeze(1).clamp(max=max_n)
        anchors = torch.where(
            keep_mask, anchors, torch.tensor(0, dtype=torch.long, device=device)
        )

        return anchors, keep_mask

    def _create_position_ids(self, anchor_positions: torch.Tensor) -> torch.Tensor:
        """Create absolute position IDs for parallel draft blocks."""
        bsz, n_blocks = anchor_positions.shape
        device = anchor_positions.device
        offsets = torch.arange(self.query_block_size, device=device).view(1, 1, -1)
        pos_ids = anchor_positions.unsqueeze(-1) + offsets
        return pos_ids.view(bsz, -1)

    def _create_noise_embed(self, input_ids, anchor_positions, block_keep_mask):
        bsz, seq_len = input_ids.shape
        n = anchor_positions.shape[1]
        bs = self.query_block_size
        device = input_ids.device

        noise_ids = torch.full(
            (bsz, n * bs), self.mask_token_id, dtype=torch.long, device=device
        )

        block_starts = torch.arange(n, device=device) * bs
        block_starts = block_starts.unsqueeze(0).expand(bsz, -1)

        valid_anchor_positions = anchor_positions.clamp(0, seq_len - 1)
        anchor_tokens = torch.gather(input_ids, 1, valid_anchor_positions)

        flat_batch_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, n)
        noise_ids[flat_batch_idx, block_starts] = torch.where(
            block_keep_mask,
            anchor_tokens,
            torch.tensor(self.mask_token_id, dtype=torch.long, device=device),
        )

        return self.embed_tokens(noise_ids)

    def _dpace_weight(
        self,
        prob: torch.Tensor,
        binary_mask: torch.Tensor,
        binary_mask_b: torch.Tensor,
        loss_type: str,
    ) -> torch.Tensor:
        """Compute detached D-PACE position weights.

        ``prob`` is the draft probability on the target token at each draft
        position. Invalid positions are treated as multiplicative no-ops inside
        prefix products and excluded from suffix sums; the caller still
        multiplies the returned weights by ``binary_mask`` before reduction.
        """
        smooth = (1.0 - self.dpace_alpha) * prob + self.dpace_alpha
        smooth = torch.where(binary_mask_b, smooth, torch.ones_like(smooth))
        prefix = torch.cumprod(smooth, dim=-1)

        if loss_type == "dpace-cumulative-confidence-only":
            return prefix

        suffix = torch.flip(
            torch.cumsum(torch.flip(prefix * binary_mask, dims=[-1]), dim=-1),
            dims=[-1],
        )

        if loss_type == "dpace":
            return suffix
        if loss_type == "dpace-continuation-value-only":
            return suffix / prefix.clamp_min(torch.finfo(prefix.dtype).tiny)
        raise ValueError(f"unknown D-PACE loss_type {loss_type!r}")

    def _forward_draft_blocks(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        anchor_positions: Optional[torch.Tensor] = None,
        block_keep_mask: Optional[torch.Tensor] = None,
        draft_layout=None,
        pack_context: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if (anchor_positions is None) != (block_keep_mask is None):
            raise ValueError(
                "anchor_positions and block_keep_mask must be provided together"
            )
        if anchor_positions is None:
            anchor_positions, block_keep_mask = self._sample_anchor_positions(
                seq_len, loss_mask, device
            )
        assert block_keep_mask is not None

        noise_embedding = self._create_noise_embed(
            input_ids, anchor_positions, block_keep_mask
        )

        context_position_ids = (
            torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        )
        draft_position_ids = self._create_position_ids(anchor_positions)
        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)

        with region("attention_mask"):
            if self.attention_backend == "flex_attention":
                dflash_attn_mask = create_dflash_block_mask(
                    anchor_positions=anchor_positions,
                    block_keep_mask=block_keep_mask,
                    S=seq_len,
                    block_size=self.query_block_size,
                    device=device,
                    context_window=getattr(self.draft_model, "context_window", None),
                )
            else:
                dflash_attn_mask = create_dflash_sdpa_mask(
                    anchor_positions=anchor_positions,
                    block_keep_mask=block_keep_mask,
                    S=seq_len,
                    block_size=self.query_block_size,
                    device=device,
                    context_window=getattr(self.draft_model, "context_window", None),
                )

        layout_args = {}
        if draft_layout is not None:
            layout_args["draft_layout"] = draft_layout
        if pack_context:
            from specforge.modeling.draft.dflash import ContextLayout

            with region("pack_context"):
                layout_args["context_layout"] = ContextLayout.from_anchors(
                    anchor_positions, block_keep_mask, seq_len
                )
        output_hidden = self.draft_model(
            position_ids=full_position_ids,
            noise_embedding=noise_embedding,
            target_hidden=hidden_states,
            attention_mask=dflash_attn_mask,
            **layout_args,
        )
        if self.query_block_size != self.block_size:
            # Drop each block's anchor after attention, before any prediction head.
            blocks = output_hidden.unflatten(
                1, (anchor_positions.size(1), self.query_block_size)
            )
            output_hidden = blocks[:, :, 1:].flatten(1, 2)
        return anchor_positions, block_keep_mask, output_hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Parallel block-wise training forward pass; returns
        (loss, accuracy, metrics) — same shape as Domino's forward."""
        if self.attention_backend == "flex_attention" and not FLEX_ATTENTION_AVAILABLE:
            raise ValueError(
                "flex_attention is not available on this device; use sdpa/eager."
            )
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        anchor_positions, block_keep_mask, output_hidden = self._forward_draft_blocks(
            input_ids=input_ids,
            hidden_states=hidden_states,
            loss_mask=loss_mask,
        )

        logits = self.lm_head(output_hidden)

        # --- Labels: same-position prediction (position k predicts token anchor+k) ---
        label_offsets = torch.arange(0, self.block_size, device=device).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        valid_label_mask = label_indices < seq_len
        safe_label_indices = label_indices.clamp(max=seq_len - 1)

        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_label_indices,
        )

        # --- Weight mask: block validity * bounds * exclude anchor (pos 0) * loss_mask ---
        weight_mask = (
            block_keep_mask.unsqueeze(-1).expand(-1, -1, self.block_size).float()
        )
        weight_mask = weight_mask * valid_label_mask.float()

        pos_in_block = torch.arange(self.block_size, device=device).view(1, 1, -1)
        weight_mask = weight_mask * (pos_in_block > 0).float()

        original_loss_mask_gathered = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_label_indices,
        )
        weight_mask = weight_mask * original_loss_mask_gathered

        binary_eval_mask = weight_mask.view(-1)

        # --- Cross entropy ---
        flat_logits = logits.view(-1, logits.size(-1))
        flat_targets = target_ids.view(-1)

        loss_per_token = F.cross_entropy(flat_logits, flat_targets, reduction="none")

        if self.loss_type == "dflash":
            # Preserve the existing DFlash weighted-mean behavior.
            loss_weights = weight_mask
            if self.loss_decay_gamma is not None and self.loss_decay_gamma > 0:
                k = torch.arange(self.block_size, device=device).view(1, 1, -1)
                decay_weights = torch.exp(
                    -(k - 1).clamp(min=0).float() / self.loss_decay_gamma
                )
                loss_weights = loss_weights * decay_weights

            flat_weights = loss_weights.view(-1)
            valid_token_count = flat_weights.sum() + 1e-6
            loss = (loss_per_token * flat_weights).sum() / valid_token_count
        elif self.loss_type in _DPACE_LOSS_TYPES:
            neg_log_q = loss_per_token.view_as(target_ids)
            with torch.no_grad():
                q = torch.exp(-neg_log_q)
                dpace_weights = self._dpace_weight(
                    q,
                    weight_mask,
                    weight_mask > 0,
                    self.loss_type,
                )
            loss_weights = weight_mask * dpace_weights
            loss = (neg_log_q * loss_weights).sum() / float(bsz)
        else:
            raise ValueError(f"unknown loss_type {self.loss_type!r}")

        # --- Accuracy ---
        with torch.no_grad():
            pred_ids = torch.argmax(flat_logits, dim=-1)
            correct = (pred_ids == flat_targets) & (binary_eval_mask > 0.5)
            accuracy_denom = binary_eval_mask.sum()
            accuracy = correct.sum().float() / (accuracy_denom + 1e-6)

        metrics = {"accuracy_denom": accuracy_denom.detach()}
        if self.training:
            with torch.no_grad():
                token_loss = loss_per_token.detach().view_as(weight_mask)
                objective = "ce_loss" if self.loss_type == "dflash" else "objective_loss"
                objective_denom = (
                    loss_weights.sum() if self.loss_type == "dflash"
                    else loss_weights.new_tensor(float(bsz))
                )
                sums = {
                    objective: (token_loss * loss_weights).sum(),
                    "acc": correct.sum().float(),
                }
                denoms = {objective: objective_denom, "acc": accuracy_denom}
                correct_by_position = correct.view_as(weight_mask).sum((0, 1))
                count_by_position = weight_mask.sum((0, 1))
                ce_by_position = (token_loss * weight_mask).sum((0, 1))
                # Slot 0 is the known anchor, not a draft prediction.
                for position in range(1, self.block_size):
                    for suffix, numerator in (
                        ("accuracy", correct_by_position), ("loss", ce_by_position)
                    ):
                        name = f"mtp_{position}_{suffix}"
                        sums[name] = numerator[position]
                        denoms[name] = count_by_position[position]
                metrics = {"log_window": {
                    "sums": sums, "denoms": denoms, "weights": {objective: 1.0}
                }}
        return loss, accuracy, metrics


class OnlineDominoModel(OnlineDFlashModel):
    """Domino online training wrapper over DFlash block-parallel components."""

    def __init__(
        self,
        draft_model: "DFlashDraftModel",
        target_lm_head: nn.Module,
        target_embed_tokens: nn.Module,
        mask_token_id: int,
        block_size: int = 16,
        attention_backend: str = "flex_attention",
        num_anchors: int = 512,
        loss_decay_gamma: Optional[float] = None,
        shift_label: bool = False,
    ):
        super().__init__(
            draft_model=draft_model,
            target_lm_head=target_lm_head,
            target_embed_tokens=target_embed_tokens,
            mask_token_id=mask_token_id,
            block_size=block_size,
            attention_backend=attention_backend,
            num_anchors=num_anchors,
            loss_decay_gamma=loss_decay_gamma,
            loss_type="dflash",
        )
        self.shift_label = shift_label

    def _sample_anchor_positions(
        self, seq_len: int, loss_mask: torch.Tensor, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Randomly sample anchor positions per sample; returns (anchors, keep_mask)."""
        bs = self.block_size
        bsz = loss_mask.shape[0]
        max_anchor = max(seq_len - bs, 0)

        valid = loss_mask[:, : max_anchor + 1] > 0.5
        valid_counts = valid.sum(dim=1)
        max_n = max(1, min(self.num_anchors, int(valid_counts.max().item()) - 1))

        indices = (
            torch.arange(max_anchor + 1, device=device).unsqueeze(0).expand(bsz, -1)
        )
        masked_indices = torch.where(
            valid, indices, torch.tensor(seq_len + 1, device=device)
        )

        random_vals = torch.rand(bsz, max_anchor + 1, device=device)
        random_vals = torch.where(valid, random_vals, torch.tensor(2.0, device=device))

        _, sorted_idx = random_vals.sort(dim=1)
        gathered = torch.gather(masked_indices, 1, sorted_idx)
        anchors = gathered[:, :max_n].sort(dim=1).values

        keep_mask = torch.arange(max_n, device=device).unsqueeze(
            0
        ) < valid_counts.unsqueeze(1).clamp(max=max_n)
        anchors = torch.where(
            keep_mask, anchors, torch.tensor(0, dtype=torch.long, device=device)
        )

        return anchors, keep_mask

    def _build_domino_head_inputs(
        self,
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        target_ids: torch.Tensor,
        output_hidden: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n, bs = target_ids.shape
        hidden4d = output_hidden.reshape(bsz, n, bs, output_hidden.shape[-1])

        prev_ids = target_ids
        if self.shift_label:
            prev_offsets = torch.arange(
                0, self.block_size, device=input_ids.device
            ).view(1, 1, -1)
            prev_indices = (anchor_positions.unsqueeze(-1) + prev_offsets).clamp(
                max=input_ids.size(1) - 1
            )
            prev_ids = torch.gather(
                input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
                2,
                prev_indices,
            )

        return hidden4d, prev_ids

    def _apply_domino_head(
        self,
        base_logits4d: torch.Tensor,
        hidden4d: torch.Tensor,
        prev_ids: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> torch.Tensor:
        head_token_ids = prev_ids if self.shift_label else target_ids
        head_token_embeddings = self.embed_tokens(head_token_ids)
        return self.draft_model.apply_logits_head(
            base_logits4d,
            hidden_states=hidden4d,
            prev_token_embeddings=head_token_embeddings,
        )

    def _compute_extra_metrics(
        self,
        pred_ids: torch.Tensor,
        flat_base_logits: torch.Tensor,
        flat_targets: torch.Tensor,
        binary_eval_mask: torch.Tensor,
        actual_token_count: torch.Tensor,
        target_ids: torch.Tensor,
        eval_weight_mask: torch.Tensor,
        final_loss: torch.Tensor,
        base_loss: torch.Tensor,
        lambda_base: float,
    ) -> Dict[str, torch.Tensor]:
        bsz, n, bs = target_ids.shape

        base_pred_ids = torch.argmax(flat_base_logits, dim=-1)
        base_correct = (base_pred_ids == flat_targets) & (binary_eval_mask > 0.5)
        base_accuracy = base_correct.sum().float() / actual_token_count

        valid_mask_4d = (eval_weight_mask > 0).bool()
        pred_accept_len = compute_accept_len(
            pred_ids.view(bsz, n, bs), target_ids, valid_mask_4d
        )
        base_accept_len = compute_accept_len(
            base_pred_ids.view(bsz, n, bs), target_ids, valid_mask_4d
        )

        valid_block_mask = valid_mask_4d.any(dim=2)
        num_valid_blocks = valid_block_mask.sum().float() + 1e-6
        avg_accept_len = (
            (pred_accept_len + 1.0) * valid_block_mask.float()
        ).sum() / num_valid_blocks
        base_avg_accept_len = (
            (base_accept_len + 1.0) * valid_block_mask.float()
        ).sum() / num_valid_blocks

        return {
            "final_loss": final_loss.detach(),
            "base_loss": base_loss.detach(),
            "base_accuracy": base_accuracy.detach(),
            "accept_len": avg_accept_len.detach(),
            "base_accept_len": base_avg_accept_len.detach(),
            "lambda_base": torch.tensor(lambda_base, device=final_loss.device),
        }

    def _compute_weighted_losses(
        self,
        final_logits: torch.Tensor,
        base_logits: torch.Tensor,
        target_ids: torch.Tensor,
        weight_mask: torch.Tensor,
        lambda_base: float,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        flat_logits = final_logits.reshape(-1, final_logits.size(-1))
        flat_base_logits = base_logits.reshape(-1, base_logits.size(-1))
        flat_targets = target_ids.reshape(-1)
        flat_weights = weight_mask.reshape(-1)

        valid_token_count = flat_weights.sum() + 1e-6

        final_loss_per_token = F.cross_entropy(
            flat_logits, flat_targets, reduction="none"
        )
        final_loss = (final_loss_per_token * flat_weights).sum() / valid_token_count

        base_loss_per_token = F.cross_entropy(
            flat_base_logits, flat_targets, reduction="none"
        )
        base_loss = (base_loss_per_token * flat_weights).sum() / valid_token_count

        loss = (1.0 - lambda_base) * final_loss + lambda_base * base_loss

        return loss, final_loss, base_loss, flat_logits, flat_base_logits, flat_targets

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        lambda_base: float = 0.0,
    ):
        """Parallel Domino training forward pass."""
        if self.attention_backend == "flex_attention" and not FLEX_ATTENTION_AVAILABLE:
            raise ValueError(
                "flex_attention is not available on this device; use sdpa/eager."
            )
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        anchor_positions, block_keep_mask, output_hidden = self._forward_draft_blocks(
            input_ids=input_ids,
            hidden_states=hidden_states,
            loss_mask=loss_mask,
        )

        label_start = 1 if self.shift_label else 0
        label_offsets = torch.arange(
            label_start, label_start + self.block_size, device=device
        ).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        valid_label_mask = label_indices < seq_len
        safe_target_indices = label_indices.clamp(max=seq_len - 1)

        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_target_indices,
        )

        bsz, n, bs = target_ids.shape
        base_logits = self.lm_head(output_hidden)
        hidden4d, prev_ids = self._build_domino_head_inputs(
            input_ids=input_ids,
            anchor_positions=anchor_positions,
            target_ids=target_ids,
            output_hidden=output_hidden,
        )
        base_logits4d = base_logits.reshape(bsz, n, bs, -1)
        final_logits = self._apply_domino_head(
            base_logits4d=base_logits4d,
            hidden4d=hidden4d,
            prev_ids=prev_ids,
            target_ids=target_ids,
        ).reshape(bsz, n * bs, -1)

        weight_mask = (
            block_keep_mask.unsqueeze(-1).expand(-1, -1, self.block_size).float()
        )
        weight_mask = weight_mask * valid_label_mask.float()

        if not self.shift_label:
            pos_in_block = torch.arange(self.block_size, device=device).view(1, 1, -1)
            weight_mask = weight_mask * (pos_in_block > 0).float()

        original_loss_mask_gathered = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_target_indices,
        )
        weight_mask = weight_mask * original_loss_mask_gathered

        eval_weight_mask = weight_mask.clone()
        binary_eval_mask = weight_mask.view(-1)

        if self.loss_decay_gamma is not None and self.loss_decay_gamma > 0:
            k = torch.arange(self.block_size, device=device).view(1, 1, -1)
            offset = 0 if self.shift_label else 1
            decay_weights = torch.exp(
                -(k - offset).clamp(min=0).float() / self.loss_decay_gamma
            )
            weight_mask = weight_mask * decay_weights

        loss, final_loss, base_loss, flat_logits, flat_base_logits, flat_targets = (
            self._compute_weighted_losses(
                final_logits=final_logits,
                base_logits=base_logits,
                target_ids=target_ids,
                weight_mask=weight_mask,
                lambda_base=lambda_base,
            )
        )

        with torch.no_grad():
            pred_ids = torch.argmax(flat_logits, dim=-1)
            correct = (pred_ids == flat_targets) & (binary_eval_mask > 0.5)
            accuracy_denom = binary_eval_mask.sum()
            actual_token_count = accuracy_denom + 1e-6
            accuracy = correct.sum().float() / actual_token_count

            metrics = self._compute_extra_metrics(
                pred_ids=pred_ids,
                flat_base_logits=flat_base_logits,
                flat_targets=flat_targets,
                binary_eval_mask=binary_eval_mask,
                actual_token_count=actual_token_count,
                target_ids=target_ids,
                eval_weight_mask=eval_weight_mask,
                final_loss=final_loss,
                base_loss=base_loss,
                lambda_base=lambda_base,
            )
            metrics["accuracy_denom"] = accuracy_denom.detach()

        return loss, accuracy, metrics


class _PendingDenominator(NamedTuple):
    weights: torch.Tensor
    local_sum: torch.Tensor
    global_sum: torch.Tensor
    work: "torch.distributed.Work"


class OnlineDSparkModel(OnlineDFlashModel):
    """DSpark wrapper; objective arguments come from validated TrainingConfig."""

    def __init__(
        self,
        draft_model: "DFlashDraftModel",
        target_lm_head: nn.Module,
        target_embed_tokens: nn.Module,
        mask_token_id: int,
        block_size: int = 16,
        attention_backend: str = "flex_attention",
        num_anchors: int = 512,
        loss_decay_gamma: Optional[float] = None,
        dspark_loss_mode: str = "original",
        dspark_ce_loss_alpha: float = 0.1,
        dspark_l1_loss_alpha: float = 0.9,
        dspark_kl_loss_alpha: float = 1.0,
        dspark_lk_loss_alpha: float = 1.0,
        dspark_lk_loss_type: Optional[str] = None,
        dspark_lk_kl_scale: float = 1.0,
        dspark_lk_kl_decay: float = 1.0,
        dspark_confidence_head_alpha: float = 1.0,
        dspark_tau_loss_alpha: float = 0.0,
        recompute_loss: bool = False,
        pack_valid_blocks: bool = False,
        fused_ce_l1: bool = False,
        pack_mlp: bool = False,
        pack_attention: bool = False,
        pack_context: bool = False,
        async_denominator: bool = False,
        fuse_markov_add: bool = False,
    ):
        super().__init__(
            draft_model=draft_model,
            target_lm_head=target_lm_head,
            target_embed_tokens=target_embed_tokens,
            mask_token_id=mask_token_id,
            block_size=block_size,
            attention_backend=attention_backend,
            num_anchors=num_anchors,
            loss_decay_gamma=loss_decay_gamma,
            loss_type="dflash",
        )
        if not getattr(draft_model, "sample_from_anchor", True):
            self.query_block_size = block_size + 1
        self.loss_type = "dspark"
        if not math.isfinite(dspark_tau_loss_alpha) or dspark_tau_loss_alpha < 0:
            raise ValueError("dspark_tau_loss_alpha must be finite and >= 0")
        self.dspark_tau_loss_alpha = float(dspark_tau_loss_alpha)
        self.dspark_loss_mode = dspark_loss_mode
        self.dspark_ce_loss_alpha = dspark_ce_loss_alpha
        self.dspark_l1_loss_alpha = dspark_l1_loss_alpha
        self.dspark_kl_loss_alpha = dspark_kl_loss_alpha
        if self.dspark_loss_mode == "lk":
            if dspark_lk_loss_type not in ("alpha", "lambda"):
                raise ValueError(
                    "dspark_loss_mode='lk' requires dspark_lk_loss_type "
                    "in {'alpha', 'lambda'}"
                )
        elif dspark_lk_loss_type is not None:
            raise ValueError("dspark_lk_loss_type requires dspark_loss_mode='lk'")
        for name, value in (
            ("dspark_lk_loss_alpha", dspark_lk_loss_alpha),
            ("dspark_lk_kl_scale", dspark_lk_kl_scale),
            ("dspark_lk_kl_decay", dspark_lk_kl_decay),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        self.dspark_lk_loss_alpha = float(dspark_lk_loss_alpha)
        self.dspark_lk_loss_type = dspark_lk_loss_type
        self.dspark_lk_kl_scale = float(dspark_lk_kl_scale)
        self.dspark_lk_kl_decay = float(dspark_lk_kl_decay)
        self.dspark_confidence_head_alpha = dspark_confidence_head_alpha
        self.recompute_loss = recompute_loss
        self.pack_valid_blocks = pack_valid_blocks
        self.fused_ce_l1 = fused_ce_l1
        if pack_mlp or pack_attention or pack_context or fuse_markov_add:
            from specforge.modeling.draft.dspark import DSparkDraftModel

            if not isinstance(draft_model, DSparkDraftModel):
                raise ValueError("DSpark backbone packing and Markov addmm require Qwen3 DSpark")
        self.pack_mlp = pack_mlp
        self.pack_attention = pack_attention
        self.pack_context = pack_context
        self.async_denominator = async_denominator
        self.fuse_markov_add = fuse_markov_add

    def _build_anchor_candidate_mask(
        self,
        seq_len: int,
        loss_mask: torch.Tensor,
    ) -> torch.Tensor:
        num_candidates = max(seq_len - 1, 0)
        if num_candidates == 0:
            return loss_mask[:, :0].bool()
        anchor_valid = loss_mask[:, :num_candidates] > 0.5
        first_target_valid = loss_mask[:, 1 : num_candidates + 1] > 0.5
        return anchor_valid & first_target_valid

    def _sample_anchor_positions(
        self, seq_len: int, loss_mask: torch.Tensor, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample fixed-width DSpark anchors; invalid slots are masked out."""
        valid = self._build_anchor_candidate_mask(seq_len, loss_mask)
        bsz = loss_mask.shape[0]
        num_candidates = valid.shape[1]
        max_n = int(self.num_anchors)
        if num_candidates == 0:
            anchors = torch.zeros(bsz, max_n, dtype=torch.long, device=device)
            keep_mask = torch.zeros(bsz, max_n, dtype=torch.bool, device=device)
            return anchors, keep_mask

        valid_counts = valid.sum(dim=1)
        indices = (
            torch.arange(num_candidates, device=device).unsqueeze(0).expand(bsz, -1)
        )
        masked_indices = torch.where(
            valid,
            indices,
            torch.full(indices.shape, seq_len + 1, dtype=indices.dtype, device=indices.device),
        )
        if not self.training:
            sorted_valid = masked_indices.sort(dim=1).values
            slots = torch.arange(max_n, device=device).unsqueeze(0).expand(bsz, -1)
            kept_counts = valid_counts.clamp(max=max_n)
            source_indices = torch.round(
                slots.float()
                * (valid_counts.clamp_min(1).unsqueeze(1) - 1).float()
                / (kept_counts.clamp_min(2).unsqueeze(1) - 1).float()
            ).long()
            source_indices = torch.minimum(
                source_indices,
                valid_counts.clamp_min(1).unsqueeze(1) - 1,
            ).clamp(max=max(num_candidates - 1, 0))
            anchors = torch.gather(sorted_valid, 1, source_indices)
            keep_mask = slots < kept_counts.unsqueeze(1)
            anchors = torch.where(keep_mask, anchors, torch.zeros_like(anchors))
            return anchors, keep_mask

        random_vals = torch.rand(bsz, num_candidates, device=device)
        random_vals = torch.where(
            valid, random_vals, torch.full(random_vals.shape, 2.0, dtype=random_vals.dtype, device=device)
        )
        _, sorted_idx = random_vals.sort(dim=1)
        gathered = torch.gather(masked_indices, 1, sorted_idx)
        if num_candidates < max_n:
            pad = torch.full(
                (bsz, max_n - num_candidates),
                seq_len + 1,
                dtype=gathered.dtype,
                device=device,
            )
            gathered = torch.cat([gathered, pad], dim=1)
        anchors = gathered[:, :max_n].sort(dim=1).values
        keep_mask = torch.arange(max_n, device=device).unsqueeze(0) < (
            valid_counts.unsqueeze(1).clamp(max=max_n)
        )
        anchors = torch.where(keep_mask, anchors, torch.zeros_like(anchors))
        return anchors, keep_mask

    def _build_dspark_labels_and_mask(
        self,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = input_ids.shape[1]
        device = input_ids.device
        label_offsets = torch.arange(1, self.block_size + 1, device=device).view(
            1, 1, -1
        )
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        safe_label_indices = label_indices.clamp(max=seq_len - 1)
        safe_label_indices = torch.where(
            block_keep_mask.unsqueeze(-1),
            safe_label_indices,
            torch.zeros_like(safe_label_indices),
        )
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_label_indices,
        )

        target_valid = label_indices < seq_len
        target_loss_mask = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, label_indices.size(1), -1),
            2,
            safe_label_indices,
        )
        eval_mask = target_valid & (target_loss_mask > 0.5)
        eval_mask = eval_mask & block_keep_mask.unsqueeze(-1)
        eval_mask = eval_mask.to(torch.int32).cumprod(dim=-1).bool()
        return target_ids, eval_mask, safe_label_indices

    def _dspark_loss_weight_mask(
        self,
        eval_mask: torch.Tensor,
    ) -> torch.Tensor:
        loss_weight_mask = eval_mask.to(torch.float32)
        if self.loss_decay_gamma is not None and self.loss_decay_gamma > 0:
            positions = torch.arange(eval_mask.shape[-1], device=eval_mask.device).view(
                1, 1, -1
            )
            decay_weights = torch.exp(-positions.float() / float(self.loss_decay_gamma))
            loss_weight_mask = loss_weight_mask * decay_weights
        return loss_weight_mask

    @torch.no_grad()
    def _unique_target_probs(self, target_hidden, safe_label_indices):
        """Project each (sample, target position) once; retain FP32 probabilities.

        Keep only a compact inverse index for the blocks. Expanding all block
        probabilities here would undo the memory benefit of deduplication.
        """
        if target_hidden is None:
            return None
        batch, sequence, width = target_hidden.shape
        positions = (safe_label_indices - 1).clamp(min=0)
        rows = positions + torch.arange(batch, device=positions.device)[:, None, None] * sequence
        unique_rows, inverse = torch.unique(rows.reshape(-1), sorted=True, return_inverse=True)
        hidden = target_hidden.reshape(batch * sequence, width).index_select(0, unique_rows)
        # Bound temporary FP32 logits independently of sequence/anchor count.
        probs = None
        for start in range(0, hidden.size(0), 1024):
            with region("target_lm_head_softmax"):
                logits = self.lm_head(hidden[start:start + 1024]).float()
                if probs is None:
                    probs = logits.new_empty((hidden.size(0), logits.size(-1)))
                # Write directly into the deduplicated FP32 table.
                torch.softmax(logits, dim=-1, out=probs[start:start + logits.size(0)])
                del logits
        return probs, inverse.reshape_as(safe_label_indices)

    def _pos_loss(
        self,
        dl_p: torch.Tensor,        # (bsz, num_anchors, vocab)
        target_probs: Optional[torch.Tensor],  # FP32 (bsz, num_anchors, vocab)
        tids_p: torch.Tensor,     # (bsz, num_anchors) long
        cconf_p: Optional[torch.Tensor],  # (bsz, num_anchors) or None
    ):
        """Per-position DSpark losses. Designed to run under
        ``torch.utils.checkpoint`` so the (bsz, num_anchors, vocab) fp32
        softmaxes / CE upcast are recomputed in backward instead of being saved.
        """
        bsz, num_anchors = tids_p.shape
        vocab = dl_p.size(-1)

        zeros = dl_p[..., 0].float().new_zeros((bsz, num_anchors))
        kl = zeros
        lk = zeros
        acceptance = zeros
        if self.dspark_loss_mode == "original":
            # Flatten to 2D for cross_entropy: some PyTorch versions reject a
            # 3D-logit / 2D-target pair with "expected target size [.., V]".
            ce = F.cross_entropy(
                dl_p.reshape(bsz * num_anchors, vocab),
                tids_p.reshape(-1),
                reduction="none",
            ).view(bsz, num_anchors)
        else:
            ce = zeros

        needs_l1 = (
            target_probs is not None
            and (
                (self.dspark_loss_mode == "original" and self.dspark_l1_loss_alpha > 0)
                or self.dspark_tau_loss_alpha > 0
                or cconf_p is not None
                or not self.training
            )
        )
        draft_probs = None
        if needs_l1 or self.dspark_loss_mode == "lk":
            draft_probs = torch.softmax(dl_p.float(), dim=-1)
        if needs_l1:
            l1 = (draft_probs - target_probs).abs().sum(dim=-1)
        else:
            l1 = zeros

        if self.dspark_loss_mode == "lk":
            if target_probs is None:
                raise ValueError("LK loss requires target probabilities")
            # Same expected-acceptance definition as core.lk_loss:
            # sum(min(target_p, draft_p)) per position.
            acceptance = torch.minimum(target_probs, draft_probs).sum(dim=-1)
            if self.dspark_lk_loss_type == "lambda":
                student_log_probs = F.log_softmax(dl_p.float(), dim=-1)
                kl = F.kl_div(
                    student_log_probs,
                    target_probs,
                    reduction="none",
                ).sum(dim=-1)
                kl_weight = self.dspark_lk_kl_scale * torch.exp(
                    -self.dspark_lk_kl_decay * acceptance.detach()
                )
                lk = kl_weight * kl + (1.0 - kl_weight) * (1.0 - acceptance)
            else:
                lk = -torch.log(acceptance.clamp_min(1e-8))

        if self.dspark_loss_mode == "kl" and target_probs is not None:
            student_log_probs = F.log_softmax(dl_p.float(), dim=-1)
            kl = F.kl_div(
                student_log_probs,
                target_probs,
                reduction="none",
            ).sum(dim=-1)
        elif self.dspark_loss_mode != "lk":
            kl = zeros

        conf_err = self._confidence_loss(cconf_p, l1) if cconf_p is not None else zeros
        return ce, l1, kl, lk, conf_err, acceptance

    @staticmethod
    def _confidence_loss(prediction, l1):
        accept = (1.0 - 0.5 * l1.detach()).clamp(0.0, 1.0)
        return F.binary_cross_entropy_with_logits(prediction.float(), accept, reduction="none")

    @staticmethod
    def _valid_rows(eval_mask):
        rows = eval_mask[..., 0].reshape(-1).nonzero().flatten()
        # Keep a masked block so empty ranks still participate in backward.
        return rows if rows.numel() else rows.new_zeros(1)

    def _start_denominator(self, eval_mask):
        # Preserve the rank-local denominator for logging. Only the detached
        # copy is mutated by the reduction, and no state spans microbatches.
        with region("denominator_launch"):
            weights = self._dspark_loss_weight_mask(eval_mask)
            local_sum = weights.sum()
            global_sum = local_sum.detach().clone()
            work = torch.distributed.all_reduce(global_sum, async_op=True)
        return _PendingDenominator(weights, local_sum, global_sum, work)

    def _compute_dspark_loss(
        self,
        *,
        draft_logits: torch.Tensor,
        target_ids: torch.Tensor,
        eval_mask: torch.Tensor,
        confidence_pred: Optional[torch.Tensor],
        unique_target_probs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pred_ids: Optional[torch.Tensor] = None,
        pending: Optional[_PendingDenominator] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        has_target = unique_target_probs is not None
        if pending is None:
            loss_weight_mask = self._dspark_loss_weight_mask(eval_mask)
            ce_loss_den = loss_weight_mask.sum()
        else:
            loss_weight_mask = pending.weights
            ce_loss_den = pending.local_sum
        ce_loss_sum = loss_weight_mask.new_zeros(())
        l1_loss_sum = loss_weight_mask.new_zeros(())
        kl_loss_sum = loss_weight_mask.new_zeros(())
        lk_loss_sum = loss_weight_mask.new_zeros(())
        confidence_loss_sum = loss_weight_mask.new_zeros(())
        confidence_mae_sum = loss_weight_mask.new_zeros(())
        metric_sums = {}
        metric_denoms = {}
        accept_rates = []
        tau_accept_rates = []
        use_confidence_loss = (
            confidence_pred is not None and self.dspark_confidence_head_alpha > 0
        )
        needs_target_distribution = (
            self.dspark_loss_mode == "kl"
            or self.dspark_loss_mode == "lk"
            or self.dspark_l1_loss_alpha > 0
            or self.dspark_tau_loss_alpha > 0
            or use_confidence_loss
            or not self.training
        )
        if (
            not has_target
            and (
                self.dspark_loss_mode in ("kl", "lk")
                or self.dspark_l1_loss_alpha > 0
                or self.dspark_tau_loss_alpha > 0
                or use_confidence_loss
            )
        ):
            raise ValueError(
                "DSpark distribution/confidence loss requires target_last_hidden_states. "
                "Use the disaggregated DSpark server-capture path so the "
                "consumer receives target_last_hidden_states."
            )

        fused = None
        if (
            getattr(self, "fused_ce_l1", False)
            and self.training
            and self.dspark_loss_mode == "original"
            and self.dspark_l1_loss_alpha > 0
            and not self.recompute_loss
            and unique_target_probs is not None
            and draft_logits.is_contiguous()
            and draft_logits.dtype in (torch.bfloat16, torch.float32)
            and draft_logits.device.type in ("cpu", "cuda")
            and not torch.is_autocast_enabled(draft_logits.device.type)
        ):
            from specforge.algorithms.common.dspark_loss import fused_ce_l1

            with region("fused_ce_l1"):
                fused = fused_ce_l1(draft_logits, *unique_target_probs, target_ids, pred_ids)

        # A single UnbindBackward assembles all position gradients. Separate
        # slices would each scatter into the full [B, anchors, K, vocab] shape.
        for position, dl_p in enumerate(draft_logits.unbind(dim=2)):
            # Pass teacher probabilities to the loss only when needed.
            # Acceptance metrics can still use them in CE-only training.
            target_p = None
            if fused is None and unique_target_probs is not None:
                probs, inverse = unique_target_probs
                target_p = probs.index_select(0, inverse[:, :, position].reshape(-1)).reshape(
                    *inverse.shape[:2], probs.size(-1)
                )
            tl_p = target_p if needs_target_distribution else None
            tids_p = target_ids[:, :, position]
            cconf_p = (
                None if not use_confidence_loss else confidence_pred[..., position]
            )
            wmask_p = loss_weight_mask[..., position]

            if fused is not None:
                ce_p, l1_p = fused[0][..., position], fused[1][..., position]
                kl_p = lk_p = torch.zeros_like(l1_p)
                if cconf_p is not None:
                    conf_err_p = self._confidence_loss(cconf_p, l1_p)
            elif self.recompute_loss:
                ce_p, l1_p, kl_p, lk_p, conf_err_p, acc_p = _grad_checkpoint(
                    self._pos_loss,
                    dl_p,
                    tl_p,
                    tids_p,
                    cconf_p,
                    use_reentrant=False,
                )
            else:
                ce_p, l1_p, kl_p, lk_p, conf_err_p, acc_p = self._pos_loss(
                    dl_p, tl_p, tids_p, cconf_p
                )

            if self.dspark_tau_loss_alpha > 0:
                tau_accept_rates.append((1.0 - 0.5 * l1_p).clamp(0.0, 1.0))

            ce_position_sum = (ce_p * wmask_p).sum()
            position_denom = wmask_p.sum()
            ce_loss_sum = ce_loss_sum + ce_position_sum
            position_losses = {"ce": ce_position_sum}
            if self.dspark_loss_mode == "lk":
                lk_position_sum = (lk_p * wmask_p).sum()
                lk_loss_sum = lk_loss_sum + lk_position_sum
                position_losses["lk"] = lk_position_sum

            if fused is not None or tl_p is not None:
                l1_position_sum = (l1_p * wmask_p).sum()
                kl_position_sum = (kl_p * wmask_p).sum()
                l1_loss_sum = l1_loss_sum + l1_position_sum
                kl_loss_sum = kl_loss_sum + kl_position_sum
                position_losses.update(l1=l1_position_sum, kl=kl_position_sum)
            else:
                l1_position_sum = l1_p.new_zeros(())
                kl_position_sum = kl_p.new_zeros(())

            if has_target:
                with torch.no_grad():
                    # Reuse the loss's L1 when available; KL/CE-only runs
                    # still need actual distribution overlap for this metric.
                    if self.dspark_loss_mode == "lk":
                        # The LK objective's per-position acceptance is the
                        # direct metric; the L1-based surrogate below would
                        # double-count here.
                        accept_rates.append(acc_p.detach().clamp(0.0, 1.0))
                    else:
                        if (
                            (self.dspark_loss_mode == "original" and self.dspark_l1_loss_alpha > 0)
                            or self.dspark_tau_loss_alpha > 0
                            or cconf_p is not None
                            or not self.training
                        ):
                            metric_l1 = l1_p.detach()
                        else:
                            metric_l1 = (dl_p.float().softmax(dim=-1) - target_p).abs().sum(dim=-1)
                        accept_rates.append((1.0 - 0.5 * metric_l1).clamp(0.0, 1.0))

            position_sum = (
                ce_position_sum
                if self.dspark_loss_mode == "original"
                else lk_position_sum
                if self.dspark_loss_mode == "lk"
                else kl_position_sum
            )
            if self.training:
                position_losses = {"loss": position_sum}
            for component, value in position_losses.items():
                name = f"mtp_{position + 1}_{component}"
                metric_sums[name] = value.detach()
                metric_denoms[name] = position_denom.detach()

            if use_confidence_loss:
                confidence_loss_sum = confidence_loss_sum + (
                    conf_err_p * wmask_p
                ).sum()
                with torch.no_grad():
                    accept_p = (1.0 - 0.5 * l1_p).clamp(0.0, 1.0)
                    confidence_mae_sum = confidence_mae_sum + (
                        (cconf_p.float().sigmoid() - accept_p).abs() * wmask_p
                    ).sum()

        if accept_rates:
            accept_sums, accept_denoms = acceptance_stats(
                torch.stack(accept_rates, dim=-1), eval_mask
            )
            metric_sums.update(accept_sums)
            metric_denoms.update(accept_denoms)

        if self.dspark_loss_mode == "original":
            objective_sum = (
                self.dspark_ce_loss_alpha * ce_loss_sum
                + self.dspark_l1_loss_alpha * l1_loss_sum
                + self.dspark_confidence_head_alpha * confidence_loss_sum
            )
        elif self.dspark_loss_mode == "lk":
            objective_sum = (
                self.dspark_lk_loss_alpha * lk_loss_sum
                + self.dspark_confidence_head_alpha * confidence_loss_sum
            )
        else:
            objective_sum = (
                self.dspark_kl_loss_alpha * kl_loss_sum
                + self.dspark_confidence_head_alpha * confidence_loss_sum
            )
        if self.dspark_tau_loss_alpha > 0:
            tau_num, tau_den = tau_loss_terms(torch.stack(tau_accept_rates, dim=-1), eval_mask)
            metric_sums["tau_loss"] = tau_num.detach()
            metric_denoms["tau_loss"] = tau_den.detach()
            global_tau_denominator = tau_den.detach().clone()
        world_size = 1
        if pending is not None:
            with region("denominator_wait", timed=True):
                pending.work.wait()
            global_denominator = pending.global_sum
            world_size = torch.distributed.get_world_size()
        else:
            global_denominator = ce_loss_den.detach().clone()
            if (
                self.training
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
            ):
                with region("denominator_wait", timed=True):
                    torch.distributed.all_reduce(global_denominator)
                world_size = torch.distributed.get_world_size()

        if self.dspark_tau_loss_alpha > 0 and world_size > 1:
            torch.distributed.all_reduce(global_tau_denominator)

        # FSDP/DDP average gradients across ranks. Compensate so the gradient
        # remains sum(N_r) / sum(D_r), including unequal or empty local masks.
        loss = objective_sum * world_size / global_denominator.clamp_min(1e-6)
        if self.dspark_tau_loss_alpha > 0:
            loss = loss + self.dspark_tau_loss_alpha * tau_num * world_size / global_tau_denominator.clamp_min(1.0)
        metric_sums["ce_loss"] = ce_loss_sum.detach()
        metric_denoms["ce_loss"] = ce_loss_den.detach()
        if has_target and needs_target_distribution:
            metric_sums["l1_loss"] = l1_loss_sum.detach()
            metric_denoms["l1_loss"] = ce_loss_den.detach()
            metric_sums["kl_loss"] = kl_loss_sum.detach()
            metric_denoms["kl_loss"] = ce_loss_den.detach()
        if self.dspark_loss_mode == "lk":
            metric_sums["lk_loss"] = lk_loss_sum.detach()
            metric_denoms["lk_loss"] = ce_loss_den.detach()
        if use_confidence_loss:
            metric_sums["confidence_loss"] = confidence_loss_sum.detach()
            metric_denoms["confidence_loss"] = ce_loss_den.detach()
            metric_sums["confidence_mae"] = confidence_mae_sum.detach()
            metric_denoms["confidence_mae"] = ce_loss_den.detach()
        objective_weights = (
            {"ce_loss": self.dspark_ce_loss_alpha, "l1_loss": self.dspark_l1_loss_alpha}
            if self.dspark_loss_mode == "original"
            else {"lk_loss": self.dspark_lk_loss_alpha}
            if self.dspark_loss_mode == "lk"
            else {"kl_loss": self.dspark_kl_loss_alpha}
        )
        objective_weights["tau_loss"] = self.dspark_tau_loss_alpha
        objective_weights["confidence_loss"] = self.dspark_confidence_head_alpha
        return loss, {
            "sums": metric_sums,
            "denoms": metric_denoms,
            "weights": {
                name: weight for name, weight in objective_weights.items()
                if weight > 0 and name in metric_sums
            },
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_last_hidden_states: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Parallel DSpark training forward pass."""
        if self.attention_backend == "flex_attention" and not FLEX_ATTENTION_AVAILABLE:
            raise ValueError(
                "flex_attention is not available on this device; use sdpa/eager."
            )
        bsz = input_ids.shape[0]
        layout = labels = pending = head_rows = None
        pack_backbone = (
            self.training and self.query_block_size == self.block_size
            and (self.pack_mlp or self.pack_attention)
        )
        overlap = (
            self.training and self.async_denominator
            and torch.distributed.is_available() and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        )
        with region("draft_blocks"):
            sampled = {}
            if pack_backbone or overlap:
                anchors, keep = self._sample_anchor_positions(
                    input_ids.size(1), loss_mask, input_ids.device
                )
                sampled.update(anchor_positions=anchors, block_keep_mask=keep)
            if pack_backbone:
                from specforge.modeling.draft.dflash import DraftBlockLayout

                # Every kept DSpark anchor has a supervised first prediction.
                # Compute the dynamic index once for every layer and the head.
                rows = keep.flatten().nonzero().flatten()
                if rows.numel() < keep.numel():
                    # Keep one masked block on empty ranks for distributed backward.
                    layout = DraftBlockLayout(
                        rows=rows if rows.numel() else rows.new_zeros(1),
                        batch=bsz,
                        blocks=keep.size(1),
                        block_size=self.block_size,
                        pack_mlp=self.pack_mlp,
                        pack_attention=self.pack_attention,
                    )
                sampled["draft_layout"] = layout
            if overlap:
                labels = self._build_dspark_labels_and_mask(input_ids, loss_mask, anchors, keep)
                # Sum in exactly the same packed order as the synchronous path.
                early_mask = labels[1]
                if self.pack_valid_blocks and (not pack_backbone or layout is not None):
                    head_rows = layout.rows if layout is not None else self._valid_rows(early_mask)
                    early_mask = early_mask.flatten(0, 1).index_select(0, head_rows).unsqueeze(0)
                pending = self._start_denominator(early_mask)
            if self.training and self.pack_context:
                sampled["pack_context"] = True
            anchor_positions, block_keep_mask, output_hidden = self._forward_draft_blocks(
                input_ids=input_ids,
                hidden_states=hidden_states,
                loss_mask=loss_mask,
                **sampled,
            )

        num_blocks = anchor_positions.size(1)
        if layout is not None and not self.pack_valid_blocks:
            output_hidden = layout.restore(output_hidden)
        if labels is None:
            labels = self._build_dspark_labels_and_mask(
                input_ids, loss_mask, anchor_positions, block_keep_mask
            )
        target_ids, eval_mask, safe_label_indices = labels
        anchor_token_ids = torch.gather(input_ids, 1, anchor_positions)
        prev_token_ids = torch.cat(
            [anchor_token_ids.unsqueeze(-1), target_ids[:, :, :-1]],
            dim=-1,
        )
        # Hash before packing so each anchor sees only its own sample's history.
        head_kwargs = {}
        if getattr(self.draft_model, "requires_engram_history", False):
            with region("engram_buckets"):
                buckets = self.draft_model.markov_head.memory.bucket_ids(input_ids)
                offsets = torch.arange(self.block_size, device=input_ids.device)
                positions = (anchor_positions[..., None] + offsets).clamp_max(input_ids.size(1) - 1)
                batch = torch.arange(bsz, device=input_ids.device)[:, None, None]
                head_kwargs["engram_bucket_ids"] = buckets[batch, positions]
        anchor_slots = bsz * num_blocks
        packed_output = layout is not None and self.pack_valid_blocks
        if packed_output:
            output_hidden_4d = output_hidden.unsqueeze(0)
        else:
            output_hidden_4d = output_hidden.reshape(bsz, num_blocks, self.block_size, -1)
        # When all sampled anchors are valid, skip a second nonzero and
        # identity gathers. The dense head already has exactly the right rows.
        if self.training and self.pack_valid_blocks and (not pack_backbone or packed_output):
            # Masks are prefix-closed. Keep entire blocks for Markov history,
            # position weights and cumulative acceptance. Only hidden-size
            # tensors are gathered, never [B, anchors, K, vocab] logits.
            with region("pack_valid_blocks"):
                rows = layout.rows if packed_output else head_rows
                if rows is None:
                    rows = self._valid_rows(eval_mask)

                def pack(tensor):
                    return tensor.flatten(0, 1).index_select(0, rows).unsqueeze(0)

                if not packed_output:
                    output_hidden_4d = pack(output_hidden_4d)
                prev_token_ids = pack(prev_token_ids)
                if "engram_bucket_ids" in head_kwargs:
                    head_kwargs["engram_bucket_ids"] = pack(head_kwargs["engram_bucket_ids"])
                target_ids = pack(target_ids)
                eval_mask = pack(eval_mask)
                if target_last_hidden_states is not None:
                    # The teacher lookup subtracts one from each label index.
                    # Offset into the flattened batch without mixing samples.
                    sequence = target_last_hidden_states.size(1)
                    offsets = (rows // num_blocks).view(1, -1, 1) * sequence
                    safe_label_indices = pack(safe_label_indices).clamp_min(1) + offsets
                    target_last_hidden_states = (
                        target_last_hidden_states.flatten(0, 1).unsqueeze(0)
                    )
                bsz, num_blocks = eval_mask.shape[:2]
                output_hidden = output_hidden_4d.flatten(1, 2)
        with region("lm_head"):
            logits = self.lm_head(output_hidden)
        base_logits = logits.reshape(bsz, num_blocks, self.block_size, -1)
        with region("markov"):
            draft_logits = self.draft_model.apply_logits_head(
                base_logits,
                prev_token_ids=prev_token_ids,
                hidden_states=output_hidden_4d,
                **head_kwargs,
                **({"fuse_markov_add": True} if self.training and self.fuse_markov_add else {}),
            )
        confidence_pred = None
        if self.dspark_confidence_head_alpha > 0:
            with region("confidence"):
                confidence_pred = self.draft_model.predict_confidence(
                    output_hidden_4d,
                    prev_token_ids=prev_token_ids,
                )
        with region("loss", timed=True):
            return self._loss_and_metrics(
                draft_logits, target_ids, eval_mask, safe_label_indices,
                target_last_hidden_states, confidence_pred, anchor_slots=anchor_slots,
                pending=pending,
            )

    def _loss_and_metrics(
        self, draft_logits, target_ids, eval_mask, safe_label_indices,
        target_last_hidden_states, confidence_pred=None, *, anchor_slots=None, pending=None,
    ):
        with region("target_probs"):
            unique_target_probs = self._unique_target_probs(
                target_last_hidden_states, safe_label_indices,
            )
        pred_ids = draft_logits.argmax(dim=-1).reshape(-1)
        with region("objective"):
            loss, stats = self._compute_dspark_loss(
                pred_ids=pred_ids,
                pending=pending,
                draft_logits=draft_logits,
                target_ids=target_ids,
                eval_mask=eval_mask,
                confidence_pred=confidence_pred,
                unique_target_probs=unique_target_probs,
            )
        flat_targets = target_ids.reshape(-1)
        binary_eval_mask = eval_mask.reshape(-1)
        with torch.no_grad():
            correct = (pred_ids == flat_targets) & binary_eval_mask
            accuracy_denom = binary_eval_mask.to(torch.float32).sum()
            accuracy = correct.sum().float() / (accuracy_denom + 1e-6)
            correct_3d = correct.view_as(eval_mask)
            if self.training:
                stats["sums"]["acc"] = correct.sum().float()
                stats["denoms"]["acc"] = accuracy_denom
                position_correct = correct_3d.sum(dim=(0, 1), dtype=torch.float32)
                position_count = eval_mask.sum(dim=(0, 1), dtype=torch.float32)
                record_draft_positions(
                    position_count, anchor_slots or eval_mask.size(0) * eval_mask.size(1)
                )
                for position in range(eval_mask.shape[-1]):
                    name = f"mtp_{position + 1}_accuracy"
                    stats["sums"][name] = position_correct[position]
                    stats["denoms"][name] = position_count[position]
                metrics = {"log_window": stats}
            else:
                metrics = {
                    "accuracy_denom": accuracy_denom,
                    "metric_loss_denoms": [stats["denoms"]["ce_loss"]],
                    "eval_metric_sums": stats["sums"],
                    "eval_metric_denoms": stats["denoms"],
                    "eval_objective_weights": stats["weights"],
                    "acc_corrects": [
                        correct_3d[..., position].sum()
                        for position in range(eval_mask.shape[-1])
                    ],
                    "acc_denoms": [
                        eval_mask[..., position].sum()
                        for position in range(eval_mask.shape[-1])
                    ],
                }
        return loss, accuracy, metrics


class OnlineDFlashDistillationModel(OnlineDSparkModel):
    """Pure DFlash mask predictions with the shared DSpark objective.

    Keep the DFlash sampler and attention layout. Only mask outputs participate
    in distillation; target hidden at j-1 supervises token j.
    """

    _sample_anchor_positions = OnlineDFlashModel._sample_anchor_positions

    def forward(
        self, input_ids, hidden_states, loss_mask, target_last_hidden_states=None,
    ):
        if target_last_hidden_states is None:
            raise ValueError("DFlash distillation requires target_last_hidden_states")
        if self.block_size < 2:
            raise ValueError("DFlash distillation requires anchor + at least one mask")
        anchors, keep, output = self._forward_draft_blocks(
            input_ids=input_ids, hidden_states=hidden_states, loss_mask=loss_mask,
        )
        batch, sequence = input_ids.shape
        # Discard the known anchor before LM projection and loss computation.
        mask_output = output.reshape(batch, anchors.size(1), self.block_size, -1)[
            ..., 1:, :
        ]
        # Removing the anchor leaves gaps between blocks. Feeding that 4D
        # strided view to a frozen Linear dispatches many small batched GEMMs.
        # Pack the much smaller hidden tensor once and project all mask rows
        # together, as in the DSpark LM-head path.
        flat_output = mask_output.reshape(-1, output.shape[-1])
        logits = self.lm_head(flat_output).reshape(
            batch, anchors.size(1), self.block_size - 1, -1
        )
        offsets = torch.arange(1, self.block_size, device=input_ids.device)
        indices = anchors.unsqueeze(-1) + offsets
        safe = indices.clamp(max=sequence - 1)
        targets = input_ids[:, None, :].expand(-1, anchors.size(1), -1).gather(2, safe)
        supervised = loss_mask[:, None, :].expand(-1, anchors.size(1), -1).gather(2, safe)
        valid = (indices < sequence) & keep.unsqueeze(-1) & (supervised > 0.5)
        # Same contiguous valid-prefix convention as DSpark acceptance/loss.
        valid = valid.int().cumprod(-1).bool()
        return self._loss_and_metrics(
            logits, targets, valid, safe, target_last_hidden_states,
        )
