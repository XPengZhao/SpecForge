"""Compare native hard-label DFlash with the opt-in training fast paths."""

from itertools import product
from unittest.mock import patch

import pytest
import torch
from torch import nn

from specforge.algorithms.common import dflash_loss
from specforge.training.profiling import ProfilingOptions, StepProfiler
from tests.test_optimizer.test_dflash_family_muon import online_dflash


def test_4b_dflash_recipe():
    from specforge.algorithms.model_providers import build_dflash_model
    from specforge.config import load_config
    from specforge.modeling.target.target_utils import TargetEmbeddingsAndHead

    cfg = load_config(
        "examples/configs/qwen3-4b-dspark-1server-dp7-disaggregated.yaml",
        [
            "model.draft_model_config=configs/qwen3-4b-dflash.json",
            "training.strategy=dflash", "training.loss_type=dflash",
            "training.dspark_backbone_muon=true", "training.dspark_pack_valid_blocks=true",
            "training.dspark_pack_mlp=true", "training.dspark_pack_attention=true",
            "training.dspark_pack_context=true", "training.dflash_fused_ce=true",
        ],
    )
    parts = online_dflash()
    with patch.object(TargetEmbeddingsAndHead, "from_pretrained", return_value=parts), \
         patch("specforge.algorithms.model_providers._device", return_value=torch.device("cpu")):
        model = build_dflash_model(cfg, parts.draft_model, None, None, None).model
    assert model.pack_mlp and model.pack_attention and model.pack_context
    assert model.pack_valid_blocks and model.fused_ce
    assert model.loss_type == "dflash" and model.loss_decay_gamma == 4.0


def inputs(device="cpu", dtype=torch.float32):
    ids = torch.randint(31, (2, 12), device=device)
    # Row 0 has just one anchor. The next token is masked but the second
    # prediction is valid. Row 1 exercises random sampling without replacement.
    mask = torch.tensor([[0,0,0,0,0,0,0,0,1,0,1,0],
                         [0,1,1,1,1,1,1,1,1,1,1,1]], device=device)
    return ids, torch.randn(2, 12, 32, device=device, dtype=dtype), mask


def run(model, args):
    torch.manual_seed(77)
    ids, context, mask = args
    context = context.detach().requires_grad_()
    result = model(ids, context, mask)
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(result[0] / 18, [context, *params])
    return result, grads


@pytest.mark.parametrize("mlp,attention,context,head,ce", product([False, True], repeat=5))
def test_dflash_packing(mlp, attention, context, head, ce):
    torch.manual_seed(73)
    model = online_dflash().float()
    model.loss_decay_gamma = 4.0
    args = inputs()
    expected = run(model, args)
    model.pack_mlp, model.pack_attention, model.pack_context = mlp, attention, context
    model.pack_valid_blocks, model.fused_ce = head, ce
    counts = {}

    def rows(name):
        def count(module, args):
            counts[name] = args[0].numel() // args[0].size(-1)
        return count

    layer = model.draft_model.layers[0]
    layer.mlp.register_forward_pre_hook(rows("mlp"))
    layer.self_attn.q_proj.register_forward_pre_hook(rows("q"))
    model.draft_model.fc.register_forward_pre_hook(rows("context"))
    with patch.object(dflash_loss, "linear_ce", wraps=dflash_loss.linear_ce) as projection:
        actual = run(model, args)
    assert projection.call_args.args[2].numel() == (7 if head else 16)
    assert counts["mlp"] == (12 if mlp else 16)
    assert counts["q"] == (12 if attention else 16)
    assert (counts["context"] < 24) == context
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("block_size", [8, 16])
def test_qwen_block_sizes(block_size):
    torch.manual_seed(73)
    model = online_dflash()
    model.block_size = model.draft_model.block_size = block_size
    model.num_anchors = 16
    model.loss_decay_gamma = 4.0
    ids = torch.randint(31, (2, 64))
    mask = torch.ones_like(ids)
    mask[0, :44] = 0
    mask[:, 48::3] = 0
    args = ids, torch.randn(2, 64, 32, dtype=torch.bfloat16), mask
    expected = run(model, args)
    model.pack_mlp = model.pack_attention = model.pack_context = True
    model.pack_valid_blocks = model.fused_ce = True
    torch.testing.assert_close(run(model, args), expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("empty", [False, True])
def test_dflash_step_and_utilization(dtype, empty, tmp_path):
    torch.manual_seed(123)
    model = online_dflash().to(dtype)
    args = inputs(dtype=dtype)
    if empty:
        # Valid input anchors, but no supervised neighbours.
        args[2].zero_()
        args[2][1, ::4] = 1
    expected = run(model, args)
    model.pack_mlp = model.pack_attention = model.pack_context = True
    model.pack_valid_blocks = model.fused_ce = True
    profiler = StepProfiler(ProfilingOptions(timing=True), output_dir=str(tmp_path))
    with profiler.activate():
        actual = run(model, args)
    torch.testing.assert_close(actual, expected)
    summary = profiler.timing_summary(1, 1, 1)
    assert summary["perf/valid_anchor_pct"] == (0 if empty else 75)
    assert summary["perf/valid_position_pct"] == (0 if empty else 58.333)
    assert "perf/loss_host_ms" in summary
    assert "perf/valid_anchor_pct" not in profiler.timing_summary(2, 1, 1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunked_head_preserves_ce_and_gradients(dtype, monkeypatch):
    torch.manual_seed(3)
    monkeypatch.setattr(dflash_loss, "_ROWS", 5)
    head = nn.Linear(16, 97, bias=False, dtype=dtype).requires_grad_(False)
    x = torch.randn(13, 16, dtype=dtype, requires_grad=True)
    labels = torch.randint(97, (13,))
    scales = torch.randn(13)
    with torch.no_grad():
        x[0].zero_()  # tied logits
        x[1].mul_(1000)  # underflow in exp before log would give infinity
    logits = head(x)
    ref = nn.functional.cross_entropy(logits, labels, reduction="none")
    ce, pred = dflash_loss.linear_ce(head, x, labels, fused=True)
    # Different GEMM row counts may change the last FP32 bit. For the
    # same projected logits CE must agree exactly, including BF16 rounding.
    chunked = torch.cat([head(chunk) for chunk in x.split(5)])
    native = nn.functional.cross_entropy(chunked, labels, reduction="none")
    torch.testing.assert_close(ce, native, atol=0, rtol=0)
    torch.testing.assert_close(ce, ref)
    assert torch.equal(pred, logits.argmax(-1))
    assert torch.isfinite(ce).all()
    torch.testing.assert_close(torch.autograd.grad(ce, x, scales),
                               torch.autograd.grad(ref, x, scales))


def test_eval_keeps_dense_path():
    model = online_dflash().float().eval()
    model.pack_valid_blocks = model.pack_mlp = model.pack_attention = True
    model.fused_ce = model.pack_context = True
    with patch.object(dflash_loss._FrozenLinearCE, "apply", side_effect=AssertionError), \
         patch("specforge.modeling.draft.dflash.ContextLayout.from_anchors", side_effect=AssertionError):
        result, _ = run(model, inputs())
    assert "accuracy_denom" in result[2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlexAttention")
def test_cuda_flex_bf16():
    model = online_dflash().cuda()
    model.attention_backend = "flex_attention"
    model.draft_model.config._attn_implementation = "flex_attention"
    args = inputs("cuda", torch.bfloat16)
    expected, before = run(model, args)
    model.pack_mlp = model.pack_attention = model.pack_context = True
    model.pack_valid_blocks = model.fused_ce = True
    actual, after = run(model, args)
    torch.testing.assert_close(actual[0], expected[0], atol=1e-3, rtol=8e-3)
    a, b = [torch.cat([g.float().flatten() for g in group]) for group in (before, after)]
    assert (a - b).norm() / a.norm() < 0.02


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_distillation_matches_dense(dtype):
    torch.manual_seed(130)
    model = online_dflash(distillation=True).to(dtype)
    model.loss_decay_gamma = 4.0
    ids, context, mask = inputs(dtype=dtype)
    teacher = torch.randn(2, 12, 16, dtype=dtype)
    # Keep a valid block in both samples to exercise batch offsets.
    mask[0, 9] = 1

    def step():
        torch.manual_seed(77)
        result = model(ids, context, mask, teacher)
        grads = torch.autograd.grad(result[0], list(model.draft_model.parameters()))
        return result, grads

    dense = step()
    model.pack_valid_blocks = True
    model.pack_context = model.pack_mlp = model.pack_attention = True
    torch.testing.assert_close(step(), dense)
    model.fused_ce_l1 = True
    result, grads = step()
    torch.testing.assert_close(result, dense[0])
    # Same relative gradient tolerance as the shared DSpark fused loss.
    actual, ref = [torch.cat([g.float().flatten() for g in group]) for group in (grads, dense[1])]
    assert (actual - ref).norm() / ref.norm() < (0.008 if dtype == torch.bfloat16 else 2e-6)
