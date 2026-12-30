"""Chunked frozen vocabulary projection and hard-label DFlash cross entropy."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

# Bound the transient logits and their gradients independently of anchor count.
_ROWS = 1024


def _ce_backward(log_probs, labels, grad):
    # Fuse NLL backward and log-softmax backward. The single nonzero entry
    # of each NLL gradient is -grad, so no vocabulary reduction is needed.
    # Use the native log-softmax output (including its BF16 rounding).
    cols = torch.arange(log_probs.size(1), device=log_probs.device)
    g = grad.masked_fill(labels == -100, 0).float()[:, None]
    target_grad = torch.where(cols == labels[:, None], g, 0.0)
    return (log_probs.float().exp() * g - target_grad).to(log_probs.dtype)


@lru_cache(maxsize=1)
def _cuda_ce_backward():
    return torch.compile(_ce_backward, fullgraph=True, dynamic=True)


class _FrozenLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels):
        losses = hidden.new_empty(labels.shape)
        predictions = torch.empty_like(labels)
        saved = []
        for start in range(0, hidden.size(0), _ROWS):
            s = slice(start, start + _ROWS)
            logits = F.linear(hidden[s], weight)
            # Accuracy must use logits: rounded log probabilities can tie.
            predictions[s] = logits.argmax(-1)
            log_probs = F.log_softmax(logits, dim=-1)
            losses[s] = F.nll_loss(log_probs, labels[s], reduction="none")
            saved.append(log_probs)
            del logits
        ctx.save_for_backward(weight, labels, *saved)
        ctx.mark_non_differentiable(predictions)
        return losses, predictions

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _):
        weight, labels, *chunks = ctx.saved_tensors
        backward = _cuda_ce_backward() if weight.is_cuda else _ce_backward
        dh = weight.new_empty(labels.numel(), weight.size(1))
        for i, log_probs in enumerate(chunks):
            s = slice(i * _ROWS, (i + 1) * _ROWS)
            dx = backward(log_probs, labels[s], grad[s])
            torch.mm(dx, weight, out=dh[s])
            del dx
        return dh, None, None


def linear_ce(head, hidden, labels, *, fused):
    """Return unreduced CE and top-1 ids. Keep native behavior for custom heads."""
    if (
        fused and type(head) is torch.nn.Linear and head.bias is None
        and not head.weight.requires_grad and hidden.dtype in (torch.bfloat16, torch.float32)
        and hidden.device.type in ("cpu", "cuda")
        and not torch.is_autocast_enabled(hidden.device.type)
    ):
        return _FrozenLinearCE.apply(hidden.reshape(-1, hidden.size(-1)), head.weight, labels)
    logits = head(hidden)
    flat = logits.reshape(-1, logits.size(-1))
    return F.cross_entropy(flat, labels, reduction="none"), flat.detach().argmax(-1)
