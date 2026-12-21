"""Exercise Qwen3 DSpark training fast paths with actual draft layers."""

from itertools import product
from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers import Qwen3Config

from specforge.algorithms.common.dflash_family_model import OnlineDSparkModel
from specforge.modeling.draft.dspark import DSparkDraftModel


def make_model(backend="sdpa", head="vanilla", **options):
    config = Qwen3Config(
        hidden_size=16, intermediate_size=32, vocab_size=32, head_dim=16,
        num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=2,
        num_target_layers=8, layer_types=["full_attention"] * 2, block_size=4,
        attention_dropout=0.0, tie_word_embeddings=False,
        dflash_config=dict(
            target_layer_ids=[1, 5], mask_token_id=31, markov_rank=4,
            markov_head_type=head, enable_confidence_head=True,
            confidence_head_with_markov=True,
        ),
    )
    config._attn_implementation = backend
    return OnlineDSparkModel(
        DSparkDraftModel(config),
        nn.Linear(16, 32, bias=False).requires_grad_(False),
        nn.Embedding(32, 16).requires_grad_(False),
        mask_token_id=31, block_size=4, num_anchors=5, attention_backend=backend,
        loss_decay_gamma=4.0, **options,
    )


def run(model, ids, mask, context, teacher):
    torch.manual_seed(42)
    context = context.detach().requires_grad_()
    outputs = model(ids, context, mask, teacher)
    params = [p for p in model.parameters() if p.requires_grad]
    gradients = torch.autograd.grad(outputs[0], [context, *params])
    return outputs, gradients


@pytest.mark.parametrize("mlp,attn,markov", list(product([False, True], repeat=3)))
@pytest.mark.parametrize("pack_head", [False, True])
def test_packed_projections_and_gradients(mlp, attn, markov, pack_head):
    torch.manual_seed(11)
    m = make_model(pack_valid_blocks=pack_head, fused_ce_l1=True)
    ids = torch.randint(31, (2, 9))
    context = torch.randn(2, 9, 32)
    teacher = torch.randn(2, 9, 16)
    # Two valid anchors in sample zero, three in sample one. Some labels
    # inside kept blocks are masked but remain visible to their neighbours.
    mask = torch.tensor([[0, 1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 1, 1, 1]])
    reference = run(m, ids, mask, context, teacher)
    m.pack_mlp, m.pack_attention, m.fuse_markov_add = mlp, attn, markov
    counts = {}

    def record(name):
        def hook(module, inputs):
            x = inputs[0]
            counts.setdefault(name, []).append(x.numel() // x.size(-1))
        return hook

    for layer in m.draft_model.layers:
        layer.mlp.register_forward_pre_hook(record("mlp"))
        for key in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(layer.self_attn, key).register_forward_pre_hook(record(key))

    with patch("torch.addmm", wraps=torch.addmm) as addmm:
        actual = run(m, ids, mask, context, teacher)
    assert addmm.call_count == int(markov)
    assert counts["mlp"] == [20 if mlp else 40] * 2
    draft_rows = 20 if attn else 40
    assert counts["q_proj"] == counts["o_proj"] == [draft_rows] * 2
    assert counts["k_proj"] == counts["v_proj"] == [18, draft_rows] * 2
    torch.testing.assert_close(actual, reference, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("mask_case", ["empty", "full", "one_empty"])
def test_mask_edge_cases(backend, mask_case):
    torch.manual_seed(13)
    m = make_model(backend, pack_valid_blocks=True)
    ids = torch.randint(31, (2, 9))
    mask = torch.ones_like(ids)
    if mask_case == "empty":
        mask.zero_()
    if mask_case == "one_empty":
        mask[0] = 0
    args = ids, mask, torch.randn(2, 9, 32), torch.randn(2, 9, 16)
    expected = run(m, *args)
    m.pack_mlp = m.pack_attention = m.fuse_markov_add = True
    actual = run(m, *args)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
    assert all(torch.isfinite(g).all() for g in actual[1])


@pytest.mark.parametrize("head", ["vanilla", "gated", "rnn"])
def test_markov_fallback_and_eval(head):
    m = make_model(head=head, fuse_markov_add=True)
    draft = m.draft_model
    base = torch.randn(1, 3, 4, 32)
    args = dict(prev_token_ids=torch.randint(31, (1, 3, 4)),
                hidden_states=torch.randn(1, 3, 4, 16))
    if head == "vanilla":
        draft.eval()
    ref = draft.apply_logits_head(base, **args)
    with patch("torch.addmm", side_effect=AssertionError("unexpected addmm")):
        actual = draft.apply_logits_head(base, fuse_markov_add=True, **args)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@pytest.mark.parametrize("device,backend", [
    ("cpu", "sdpa"),
    pytest.param("cuda", "flex_attention", marks=pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
        reason="requires CUDA BF16 FlexAttention",
    )),
])
def test_bfloat16_packing(device, backend):
    torch.manual_seed(21)
    m = make_model(backend, pack_valid_blocks=True).to(device, torch.bfloat16)
    args = (
        torch.randint(31, (2, 9), device=device),
        torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 1, 1, 0, 0]], device=device),
        torch.randn(2, 9, 32, device=device, dtype=torch.bfloat16),
        torch.randn(2, 9, 16, device=device, dtype=torch.bfloat16),
    )
    (loss, _, _), grads = run(m, *args)
    m.pack_mlp = m.pack_attention = m.fuse_markov_add = True
    (new_loss, _, _), new_grads = run(m, *args)
    torch.testing.assert_close(new_loss, loss, atol=1e-3, rtol=8e-3)
    before = torch.cat([g.flatten().float() for g in grads])
    after = torch.cat([g.flatten().float() for g in new_grads])
    assert (after - before).norm() / before.norm() < 0.02
