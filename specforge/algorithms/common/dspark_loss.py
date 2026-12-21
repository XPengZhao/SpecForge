"""Shared-softmax CE and probability L1 for the DSpark training objective."""

from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable


# Limit transient vocabulary-sized tensors even when B * anchors * K * V
# exceeds the signed 32-bit indexing range of individual CUDA kernels.
_ROWS = 1024


def _forward_rows(logits, p, teacher, inverse, labels, predictions):
    # p_max never underflows for finite logits. Using -log(p[label]) would
    # give inf for a sufficiently unlikely label. Recover log(sum(exp(x-m)))
    # from p_max, keeping the subtraction of large logits stable.
    # Reuse the accuracy argmax instead of two more vocabulary reductions.
    maximum = logits.gather(1, predictions[:, None]).squeeze(1).float()
    log_sum = -p.gather(1, predictions[:, None]).squeeze(1).log()
    selected = logits.gather(1, labels[:, None]).squeeze(1).float()
    ce = ((maximum - selected) + log_sum).to(logits.dtype)

    # Inductor can fold the teacher row lookup into both reductions. No
    # expanded [B, anchors, K, V] target or signed difference is retained.
    delta = p - teacher.index_select(0, inverse)
    l1 = delta.abs().sum(1)
    dot = (p * delta.sign()).sum(1)
    return ce, l1, maximum, log_sum, dot


def _backward_rows(logits, p, teacher, inverse, labels, maximum, log_sum, dot, gce, gl1):
    # d||p-q||_1/dx = p * (sign(p-q) - <p, sign(p-q)>).
    # sign(0) = 0 agrees with abs.backward, including exact teacher ties.
    sign = (p - teacher.index_select(0, inverse)).sign()
    dl1 = p * (sign - dot[:, None]) * gl1[:, None]
    if logits.dtype == torch.bfloat16:
        # Native BF16 cross_entropy saves a rounded log_softmax, whereas
        # the L1 branch uses the unrounded FP32 softmax.
        log_p = (logits.float() - maximum[:, None]) - log_sum[:, None]
        ce_p = log_p.bfloat16().float().exp()
    else:
        ce_p = p
    vocab = torch.arange(logits.size(1), device=logits.device)
    dce = (ce_p - (vocab == labels[:, None]).float()) * gce.float()[:, None]
    # Match the two separate gradient edges into the low-precision logits.
    return dce.to(logits.dtype) + dl1.to(logits.dtype)


@lru_cache(maxsize=1)
def _cuda_kernels():
    # The packed anchor count and the number of unique target rows vary on
    # every microbatch. Compile only on the opt-in CUDA path.
    options = {"emulate_precision_casts": True}
    return (
        torch.compile(_forward_rows, dynamic=True, fullgraph=True, options=options),
        torch.compile(_backward_rows, dynamic=True, fullgraph=True, options=options),
    )


class _FusedCEL1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, teacher, inverse, labels, predictions):
        forward = _cuda_kernels()[0] if logits.is_cuda else _forward_rows
        x = logits.view(-1, logits.size(-1))
        ids = labels.reshape(-1)
        rows = inverse.reshape(-1)
        p = torch.empty_like(x, dtype=torch.float32)
        ce = x.new_empty(x.size(0))
        l1, maximum, log_sum, dot = p.new_empty((4, x.size(0))).unbind()
        for start in range(0, x.size(0), _ROWS):
            s = slice(start, start + _ROWS)
            # Native FP32 softmax preserves the same sign comparisons as
            # the reference L1 even when p and the teacher are very close.
            torch.softmax(x[s].float(), dim=-1, out=p[s])
            ce[s], l1[s], maximum[s], log_sum[s], dot[s] = forward(
                x[s], p[s], teacher, rows[s], ids[s], predictions[s]
            )
        ctx.save_for_backward(logits, p, teacher, rows, ids, maximum, log_sum, dot)
        return ce.view_as(labels), l1.view_as(labels)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_ce, grad_l1):
        logits, p, teacher, rows, ids, maximum, log_sum, dot = ctx.saved_tensors
        backward = _cuda_kernels()[1] if logits.is_cuda else _backward_rows
        x = logits.view_as(p)
        grad = torch.empty_like(x)
        gce, gl1 = grad_ce.reshape(-1), grad_l1.reshape(-1)
        for start in range(0, x.size(0), _ROWS):
            s = slice(start, start + _ROWS)
            grad[s] = backward(
                x[s], p[s], teacher, rows[s], ids[s], maximum[s], log_sum[s],
                dot[s], gce[s], gl1[s],
            )
        return grad.view_as(logits), None, None, None, None


def fused_ce_l1(logits, teacher, inverse, labels, predictions=None):
    """Return per-slot CE and L1. Only the student logits are differentiable."""
    if teacher.requires_grad or teacher.dtype != torch.float32:
        raise ValueError("DSpark requires frozen FP32 teacher probabilities")
    if teacher.ndim != 2 or teacher.size(1) != logits.size(-1):
        raise ValueError("DSpark teacher and student vocabularies must match")
    if inverse.shape != logits.shape[:-1] or labels.shape != inverse.shape:
        raise ValueError("DSpark label and teacher indices must match the logit rows")
    if predictions is None:
        predictions = logits.argmax(-1)
    return _FusedCEL1.apply(logits, teacher, inverse, labels, predictions.reshape(-1))
