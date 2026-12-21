"""DSpark fused loss against PyTorch CE, softmax and autograd."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from specforge.algorithms.common.dspark_loss import fused_ce_l1
from tests.test_runtime.test_dspark_target_dedup import model


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA and Inductor"
))])
@pytest.mark.parametrize("n,vocab", [(1031, 37), (7, 151936)])
def test_shared_softmax(dtype, device, n, vocab):
    torch.manual_seed(42)
    x = torch.randn(n, vocab, device=device, dtype=dtype)
    labels = torch.randint(vocab, (n,), device=device)
    labels[0] = 1
    x[0, 0], x[0, 1] = 1000, -1000  # target probability underflows
    x[1] = 0
    teacher = torch.randn(4, vocab, device=device).softmax(-1)
    teacher[0] = x[1].float().softmax(-1)
    inverse = torch.randint(4, (n,), device=device)
    inverse[1] = 0
    x.requires_grad_()
    ce, l1 = fused_ce_l1(x, teacher, inverse, labels)
    ref_ce = F.cross_entropy(x, labels, reduction="none")
    ref_l1 = (x.float().softmax(-1) - teacher[inverse]).abs().sum(-1)
    assert torch.isfinite(ce).all()
    assert l1[1] == 0
    bf16 = dtype == torch.bfloat16
    torch.testing.assert_close(ce, ref_ce, rtol=8e-3 if bf16 else 2e-6, atol=1e-6)
    torch.testing.assert_close(l1, ref_l1, rtol=2e-6, atol=1e-6)
    weights = (torch.randn_like(ce) * .1, torch.randn_like(l1))
    weights[0][1] = 0
    grad = torch.autograd.grad((ce, l1), x, weights)[0]
    reference = torch.autograd.grad((ref_ce, ref_l1), x, weights)[0]
    assert grad[1].count_nonzero() == 0
    relative_error = (grad.float() - reference.float()).norm() / reference.float().norm()
    assert relative_error < (0.008 if bf16 else 2e-6)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("confidence", [False, True])
def test_objective_and_metrics(empty, confidence):
    torch.manual_seed(3)
    m = model(confidence=confidence)
    shape = (2, 4, 7)
    x = torch.randn(*shape, 29, requires_grad=True)
    ids = torch.randint(29, shape)
    mask = torch.arange(7) < torch.randint(8, (2, 4, 1))
    if empty:
        mask.zero_()
    labels = torch.randint(1, 11, shape)
    target = torch.randn(2, 11, 8)
    m.lm_head = torch.nn.Linear(8, 29, bias=False).requires_grad_(False)
    conf = torch.randn(*shape, requires_grad=True) if confidence else None

    def run():
        loss, acc, metrics = m._loss_and_metrics(x, ids, mask, labels, target, conf)
        inputs = (x, conf) if confidence else (x,)
        return loss, acc, metrics, torch.autograd.grad(loss, inputs)

    reference = run()
    m.fused_ce_l1 = True
    with patch.object(m, "_pos_loss", side_effect=AssertionError("dense loss invoked")):
        actual = run()
    torch.testing.assert_close(actual, reference, rtol=3e-6, atol=2e-6)


@pytest.mark.parametrize("case", ["eval", "kl", "ce", "recompute", "autocast"])
def test_reference_fallback(case):
    m = model(mode=case if case in ("ce", "kl") else "original",
              recompute=case == "recompute").train(case != "eval")
    m.fused_ce_l1 = True
    x = torch.randn(1, 2, 7, 19, requires_grad=True)
    labels = torch.ones(1, 2, 7, dtype=torch.long)
    with torch.autocast("cpu", enabled=case == "autocast"), patch(
        "specforge.algorithms.common.dspark_loss.fused_ce_l1",
        side_effect=AssertionError("unexpected fused loss"),
    ):
        loss, _, _ = m._loss_and_metrics(
            x, labels, labels.bool(), labels, torch.randn(1, 2, 8), torch.randn(1, 2, 7)
        )
    loss.backward()
    assert torch.isfinite(x.grad).all()
