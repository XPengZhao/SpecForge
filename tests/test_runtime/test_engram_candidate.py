"""Candidate readout: real training alignment, sparse distribution and export."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from specforge.algorithms.dspark.providers import build_draft, resume_contract
from specforge.cli import main as specforge_cli
from specforge.config.schema import TrainingConfig
from specforge.export.checkpoint_io import materialize_draft
from specforge.modeling.draft.dspark import DSparkDraftModel
from specforge.optimizer import BF16Optimizer
from specforge.training.model_loading import warm_start_draft_model
from specforge.training.strategies.base import DSparkTrainStrategy
from tests.test_runtime.test_dspark_markov_engram import config, training


def candidate_config(**overrides):
    cfg = config()
    opts = cfg.dflash_config["engram"]
    opts["readout"] = "candidate"
    opts["candidate_scorer"] = {
        **dict(candidate_count=4, projection_dim=8, hidden_dim=12,
               chunk_size=2, use_memory=True), **overrides,
    }
    return cfg


def inputs(draft, dtype=torch.float32):
    tokens = torch.tensor([[1, 3, 5, 7], [2, 4, 6, 8]])
    base = torch.randn(2, 4, 23, dtype=dtype)
    h = torch.randn(2, 4, 16, dtype=dtype)
    weight = torch.randn(23, 16, dtype=dtype, requires_grad=True)
    return base, dict(prev_token_ids=tokens, hidden_states=h,
                      engram_bucket_ids=draft.markov_head.memory.bucket_ids(tokens),
                      target_embedding_weight=weight)


@pytest.mark.parametrize("use_memory", [True, False])
def test_initialization_matches_baseline_and_rng(use_memory):
    torch.manual_seed(12)
    vanilla = DSparkDraftModel(config("vanilla"))
    rng = torch.get_rng_state()
    torch.manual_seed(12)
    draft = DSparkDraftModel(candidate_config(use_memory=use_memory))
    assert torch.equal(rng, torch.get_rng_state())
    for name, value in vanilla.state_dict().items():
        torch.testing.assert_close(draft.state_dict()[name], value, rtol=0, atol=0)
    base, kw = inputs(draft)
    expected = vanilla.apply_logits_head(base, prev_token_ids=kw["prev_token_ids"],
                                         hidden_states=kw["hidden_states"])
    torch.testing.assert_close(draft.apply_logits_head(base, **kw), expected, rtol=0, atol=0)
    assert bool(len(draft.markov_head.memory.tables)) == use_memory


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sparse_formula_full_vocabulary_and_chunked_gradients(dtype):
    draft = DSparkDraftModel(candidate_config()).to(dtype)
    m = draft.markov_head.memory
    with torch.no_grad():
        m.scorer_out.weight.normal_(std=.2)
        m.scorer_out.bias.fill_(.1)
    base, kw = inputs(draft, dtype)
    baseline = base + draft.markov_head.project_bias(
        draft.markov_head.get_prev_embeddings(kw["prev_token_ids"]))
    ids = baseline.detach().topk(4, dim=-1).indices
    h = m.hidden_proj(kw["hidden_states"])
    t = m.previous_proj(F.embedding(kw["prev_token_ids"], kw["target_embedding_weight"].detach()))
    v = m.candidate_proj(F.embedding(ids, kw["target_embedding_weight"].detach()))
    mem = m.memory_proj(m.lookup(kw["engram_bucket_ids"]))
    x = torch.cat([h.unsqueeze(-2).expand_as(v), t.unsqueeze(-2).expand_as(v),
                   v, mem.unsqueeze(-2).expand_as(v)], dim=-1)
    expected = baseline.scatter_add(-1, ids, m.scorer_out(F.silu(m.scorer_in(x))).squeeze(-1))
    actual = draft.apply_logits_head(base, **kw)
    torch.testing.assert_close(actual, expected)
    outside = torch.ones_like(actual, dtype=torch.bool).scatter_(-1, ids, False)
    torch.testing.assert_close(actual[outside], baseline[outside], rtol=0, atol=0)
    assert (actual.float().softmax(-1)[outside] > 0).all()
    actual.float().square().mean().backward()
    assert kw["target_embedding_weight"].grad is None
    for name, parameter in m.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    grads = {n: p.grad.clone() for n, p in draft.named_parameters() if p.grad is not None}
    draft.zero_grad(set_to_none=True)
    # Independent, unchunked formula above must produce the same gradients.
    expected.float().square().mean().backward()
    for name, expected_grad in grads.items():
        torch.testing.assert_close(draft.get_parameter(name).grad, expected_grad)
    draft.zero_grad(set_to_none=True)
    # eval disables activation recomputation; gradients must remain the same.
    draft.eval()
    draft.apply_logits_head(base, **kw).float().square().mean().backward()
    for name, expected_grad in grads.items():
        torch.testing.assert_close(draft.get_parameter(name).grad, expected_grad)


def test_table_lookup_is_shared_across_candidate_chunks():
    draft = DSparkDraftModel(candidate_config(chunk_size=1))
    memory = draft.markov_head.memory
    base, kw = inputs(draft)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        draft.apply_logits_head(base, **kw).square().mean().backward()
    count = sum(event.count for event in prof.key_averages()
                if event.key == "aten::embedding_dense_backward")
    # Sixteen memory tables plus W1; independent of position/chunk count.
    assert count == len(memory.tables) + 1


@pytest.mark.parametrize("sample_from_anchor", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_online_alignment_sequential_equivalence_and_no_future_tokens(sample_from_anchor, dtype):
    torch.manual_seed(13)
    cfg = candidate_config()
    cfg.sample_from_anchor = sample_from_anchor
    draft = DSparkDraftModel(cfg)
    model = training(draft).to(dtype)
    m = draft.markov_head.memory
    anchors = torch.tensor([[0, 3], [1, 8]])
    keep = torch.tensor([[True, True], [True, False]])
    model._sample_anchor_positions = lambda *args: (anchors, keep)
    ids = torch.randint(22, (2, 12))
    mask = torch.ones_like(ids)
    mask[1, 9:] = 0
    features = torch.randn(2, 12, 32, dtype=dtype)
    final = torch.randn(2, 12, 16, dtype=dtype)
    opt = BF16Optimizer(model, lr=.003, total_steps=10, warmup_ratio=0)
    loss, _, _ = model(ids, features, mask, final)
    loss.backward()
    assert m.scorer_out.weight.grad.abs().sum() > 0
    assert m.hidden_proj.weight.grad.count_nonzero() == 0
    opt.step()
    model.zero_grad(set_to_none=True)
    with patch.object(draft, "apply_logits_head", wraps=draft.apply_logits_head) as call:
        loss, _, _ = model(ids, features, mask, final)
        loss.backward()
    for name, parameter in m.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
    base, kw = call.call_args.args[0], call.call_args.kwargs
    parallel = draft.apply_logits_head(base, **kw)
    for b, n in keep.nonzero().tolist():
        anchor = anchors[b, n].item()
        for i in range(7):
            pos = anchor + i
            assert kw["prev_token_ids"][b, n, i] == ids[b, pos]
            # Reconstruct each step from ONLY the currently available prefix.
            buckets = m.bucket_ids(ids[b:b+1, :pos+1])[0, -1]
            torch.testing.assert_close(buckets, kw["engram_bucket_ids"][b, n, i])
            step = draft.markov_head.apply_step_logits(
                base[b, n, i], token_ids=ids[b, pos],
                hidden_states=kw["hidden_states"][b, n, i], bucket_ids=buckets,
                target_embedding_weight=model.embed_tokens.weight,
            )
            torch.testing.assert_close(step, parallel[b, n, i])
    changed = ids.clone()
    changed[0, 1:] = (changed[0, 1:] + 1) % 22
    with patch.object(draft, "apply_logits_head", wraps=draft.apply_logits_head) as changed_call:
        model(changed, features, mask, final)
    after = draft.apply_logits_head(*changed_call.call_args.args, **changed_call.call_args.kwargs)
    torch.testing.assert_close(after[0, 0, 0], parallel[0, 0, 0], rtol=0, atol=0)
    # A nonzero anchor has visible history; alter both future token IDs and
    # target context features at/after the anchor. Neither may change pos-0.
    changed = ids.clone()
    changed[0, 4:] = (changed[0, 4:] + 1) % 22
    changed_features = features.clone()
    changed_features[0, 3:] = torch.randn_like(changed_features[0, 3:]) * 3
    with patch.object(draft, "apply_logits_head", wraps=draft.apply_logits_head) as future_call:
        model(changed, changed_features, mask, final)
    after = draft.apply_logits_head(*future_call.call_args.args, **future_call.call_args.kwargs)
    torch.testing.assert_close(after[0, 1, 0], parallel[0, 1, 0], rtol=0, atol=0)


@pytest.mark.parametrize("hf_source", [True, False])
def test_baseline_warm_start_only_mode_and_hf_export(tmp_path, hf_source):
    vanilla = DSparkDraftModel(config("vanilla")).bfloat16()
    source = tmp_path / "source"
    source.mkdir()
    if hf_source:
        vanilla.save_pretrained(source)
    else:
        torch.save({"draft_state_dict": vanilla.state_dict()}, source / "training_state.pt")
    cfg = candidate_config()
    app = SimpleNamespace(
        model=SimpleNamespace(draft_checkpoint_path=str(source), torch_dtype="bfloat16",
                              cache_dir=None, trust_remote_code=False),
        training=TrainingConfig(strategy="dspark", dspark_train_engram_only=True,
                                attention_backend="sdpa"),
    )
    with patch("specforge.algorithms.model_providers._device", return_value="cpu"):
        draft = build_draft(app, cfg)
    assert all(p.requires_grad == n.startswith("markov_head.memory.")
               for n, p in draft.named_parameters())
    opt = BF16Optimizer(draft, lr=.001, total_steps=10, engram_table_5x_lr=True)
    assert opt.scheduler.base_lrs == pytest.approx([.001, .005])
    base, kw = inputs(draft, torch.bfloat16)
    expected = vanilla.apply_logits_head(base, prev_token_ids=kw["prev_token_ids"],
                                        hidden_states=kw["hidden_states"])
    torch.testing.assert_close(draft.apply_logits_head(base, **kw), expected, rtol=0, atol=0)
    with torch.no_grad():
        draft.markov_head.memory.scorer_out.weight.normal_(std=.2)
    expected = draft.apply_logits_head(base, **kw)
    wrapped = training(draft)
    state = {"draft_state_dict": DSparkTrainStrategy(wrapped).checkpoint_state_filter(wrapped.state_dict()),
             **copy.deepcopy(resume_contract(app, draft, wrapped))}
    assert not any("embed_tokens" in key for key in state["draft_state_dict"])
    ckpt, cfg_path, dest = tmp_path / "training_state.pt", tmp_path / "draft.json", tmp_path / "hf"
    torch.save(state, ckpt)
    cfg.to_json_file(cfg_path)
    assert specforge_cli(["export", "--to", "hf", "--checkpoint", str(ckpt),
                          "--draft-config", str(cfg_path), "--output-dir", str(dest)]) == 0
    restored = DSparkDraftModel.from_pretrained(dest, dtype=torch.bfloat16)
    torch.testing.assert_close(restored.apply_logits_head(base, **kw), expected, rtol=0, atol=0)
    warm_start_draft_model(restored, str(dest), draft_config=cfg, strategy="dspark")
    del state["draft_state_dict"]["markov_head.memory.candidate_proj.weight"]
    with pytest.raises(ValueError, match="candidate_proj"):
        materialize_draft(state, str(cfg_path))
    cfg.dflash_config["engram"]["candidate_scorer"]["candidate_count"] = 3
    cfg.to_json_file(cfg_path)
    with pytest.raises(ValueError, match="layout"):
        materialize_draft(state, str(cfg_path))


@pytest.mark.parametrize("field,value", [("candidate_count", 0), ("candidate_count", 24),
    ("projection_dim", True), ("hidden_dim", -1), ("chunk_size", 0), ("use_memory", "false")])
def test_invalid_configuration(field, value):
    with pytest.raises(ValueError):
        DSparkDraftModel(candidate_config(**{field: value}))


def test_missing_embedding_and_old_readout_rejected():
    cfg = candidate_config()
    cfg.dflash_config["engram"]["vector_gate"] = True
    with pytest.raises(ValueError, match="vector_gate"):
        DSparkDraftModel(cfg)
    draft = DSparkDraftModel(candidate_config())
    base, kw = inputs(draft)
    kw.pop("target_embedding_weight")
    with pytest.raises(ValueError, match="target input embedding"):
        draft.apply_logits_head(base, **kw)


def test_without_memory_trains_and_ignores_history():
    draft = DSparkDraftModel(candidate_config(use_memory=False))
    m = draft.markov_head.memory
    assert not len(m.tables) and m.memory_proj is None
    with torch.no_grad():
        m.scorer_out.weight.normal_(std=.2)
    base, kw = inputs(draft)
    actual = draft.apply_logits_head(base, **kw)
    kw["engram_bucket_ids"] = torch.full_like(kw["engram_bucket_ids"], -1)
    torch.testing.assert_close(draft.apply_logits_head(base, **kw), actual, rtol=0, atol=0)
    actual.square().mean().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    with pytest.raises(ValueError, match="trainable Engram tables"):
        BF16Optimizer(draft, lr=.001, engram_table_5x_lr=True)


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="requires PyTorch with Muon")
def test_muon_only_owns_backbone_and_tables_get_5x():
    draft = DSparkDraftModel(candidate_config())
    opt = BF16Optimizer(draft, lr=.001, backbone_muon=True, engram_table_5x_lr=True)
    muon = set(opt.muon.param_groups[0]["params"])
    tables = set(opt.optimizer.param_groups[1]["params"])
    for (name, p), master in zip(draft.named_parameters(), opt.fp32_params):
        assert (master in muon) == (name.startswith(("layers.", "fc.")) and p.ndim == 2)
        assert (master in tables) == name.startswith("markov_head.memory.tables.")
