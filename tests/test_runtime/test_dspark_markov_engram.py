import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen3Config

from specforge.algorithms.common.dflash_family_model import OnlineDSparkModel
from specforge.algorithms.dspark.providers import build_draft, resume_contract
from specforge.config.schema import TrainingConfig
from specforge.export.checkpoint_io import materialize_draft
from specforge.cli import main as specforge_cli
from specforge.modeling.draft.dspark import DSparkDraftModel
from specforge.modeling.draft.markov_engram import (
    _PATTERN_OFFSETS,
    EngramMemory,
    engram_weight_layout,
)
from specforge.optimizer import BF16Optimizer
from specforge.training.model_loading import warm_start_draft_model
from specforge.training.strategies.base import DSparkTrainStrategy


def config(head="engram"):
    path = (
        Path(__file__).resolve().parents[2]
        / "configs/qwen3-4b-dspark-markov-engram.json"
    )
    data = json.loads(path.read_text())
    data.update(
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        vocab_size=23,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["full_attention"],
        num_target_layers=4,
    )
    options = data["dflash_config"]
    options.update(
        markov_head_type=head, markov_rank=4, mask_token_id=22, target_layer_ids=[1, 2]
    )
    options["engram"]["bucket_counts"] = [
        31,
        37,
        41,
        43,
        47,
        53,
        59,
        61,
        67,
        71,
        73,
        79,
        83,
        89,
        97,
        101,
    ]
    options["engram"]["head_dim"] = 2
    if head == "vanilla":
        del options["engram"]
    c = Qwen3Config.from_dict(data)
    c._attn_implementation = "sdpa"
    return c


def bucket_reference(prefix, options):
    out = []
    for i, count in enumerate(options["bucket_counts"]):
        n = 2 if i < options.get("heads_per_order", 2) else 3
        if len(prefix) < n:
            out.append(-1)
            continue
        mixed = 0
        for token, multiplier in zip(
            reversed(prefix[-n:]), options["hash_multipliers"]
        ):
            mixed ^= token * multiplier
        out.append(mixed % count)
    return out


def training(draft):
    return OnlineDSparkModel(
        draft,
        torch.nn.Linear(16, 23, bias=False).requires_grad_(False),
        torch.nn.Embedding(23, 16).requires_grad_(False),
        mask_token_id=22,
        block_size=7,
        num_anchors=2,
        attention_backend="sdpa",
    )


@pytest.mark.parametrize("sample_from_anchor", [True, False])
def test_engram_training_alignment_gradient_and_no_future_leakage(sample_from_anchor):
    torch.manual_seed(11)
    c = config()
    c.sample_from_anchor = sample_from_anchor
    draft = DSparkDraftModel(c)
    model = training(draft)
    memory = draft.markov_head.memory
    assert memory.value.weight.count_nonzero() == 0
    anchors = torch.tensor([[0, 3], [1, 8]])
    keep = torch.tensor([[True, True], [True, False]])
    model._sample_anchor_positions = lambda *args: (anchors, keep)
    ids = torch.randint(22, (2, 12))
    mask = torch.ones_like(ids)
    mask[1, 9:] = 0
    features = torch.randn(2, 12, 32)
    final = torch.randn(2, 12, 16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss, _, _ = model(ids, features, mask, final)
    loss.backward()
    assert memory.value.weight.grad.abs().sum() > 0
    optimizer.step()
    optimizer.zero_grad()

    with (
        patch.object(draft, "apply_logits_head", wraps=draft.apply_logits_head) as head,
        patch.object(model.embed_tokens, "forward", wraps=model.embed_tokens.forward) as embed,
        patch.object(draft, "forward", wraps=draft.forward) as backbone,
    ):
        loss, _, stats = model(ids, features, mask, final)
        loss.backward()
    for name, param in memory.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name
    assert stats["log_window"]["denoms"]["mtp_7_accuracy"] == 3

    base = head.call_args.args[0]
    kw = head.call_args.kwargs
    width = 7 if sample_from_anchor else 8
    query_ids = embed.call_args.args[0].reshape(2, 2, width)
    torch.testing.assert_close(query_ids[:, :, 0][keep], ids.gather(1, anchors)[keep])
    assert (query_ids[:, :, 1:] == model.mask_token_id).all()
    assert base.shape == (2, 2, 7, 23)
    with torch.no_grad():
        raw = draft(**backbone.call_args.kwargs).reshape(2, 2, width, 16)
    torch.testing.assert_close(kw["hidden_states"], raw[:, :, -7:])
    parallel = draft.apply_logits_head(base, **kw)
    for b, n in keep.nonzero().tolist():
        a = anchors[b, n].item()
        for i in range(7):
            p = a + i
            prefix = ids[b, : p + 1].tolist()
            expected = torch.tensor(bucket_reference(prefix, c.dflash_config["engram"]))
            torch.testing.assert_close(kw["engram_bucket_ids"][b, n, i], expected)
            hidden = kw["hidden_states"][b, n, i]
            sequential = base[b, n, i] + draft.markov_head.compute_step_bias(
                ids[b, p],
                hidden,
                bucket_ids=expected,
            )
            torch.testing.assert_close(parallel[b, n, i], sequential)
    # Mutate the first anchor's next token and all later tokens. Its logits
    # should be unchanged even though the second packed block sees other input.
    changed = ids.clone()
    changed[0, 1:] = (ids[0, 1:] + 1) % 22
    with patch.object(
        draft, "apply_logits_head", wraps=draft.apply_logits_head
    ) as head:
        model(changed, features, mask, final)
    after = draft.apply_logits_head(*head.call_args.args, **head.call_args.kwargs)
    torch.testing.assert_close(after[0, 0, 0], parallel[0, 0, 0], rtol=0, atol=0)


@pytest.mark.parametrize("anchor_injection", [False, True])
def test_train_engram_only_from_vanilla_checkpoint(tmp_path, anchor_injection):
    source_config, draft_config = config("vanilla"), config()
    if anchor_injection:
        source_config.num_hidden_layers = draft_config.num_hidden_layers = 2
        source_config.layer_types = draft_config.layer_types = ["full_attention"] * 2
        draft_config.dflash_config["engram"]["anchor_injection_layer"] = 1
    src = DSparkDraftModel(source_config)
    torch.save({"draft_state_dict": src.state_dict()}, tmp_path / "training_state.pt")
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            draft_checkpoint_path=str(tmp_path),
            torch_dtype="float32",
            cache_dir=None,
            trust_remote_code=False,
        ),
        training=TrainingConfig(
            strategy="dspark", dspark_train_engram_only=True, attention_backend="sdpa"
        ),
    )
    with patch("specforge.algorithms.model_providers._device", return_value="cpu"):
        draft = build_draft(cfg, draft_config)
    assert {n for n, p in draft.named_parameters() if p.requires_grad} == {
        f"markov_head.memory.{n}"
        for n, _ in draft.markov_head.memory.named_parameters()
    }
    model = training(draft)
    assert resume_contract(cfg, draft, model)["dspark_train_engram_only"]
    optimizer = BF16Optimizer(model, lr=0.01, total_steps=10, warmup_ratio=0.0)
    assert set(optimizer.model_params) == set(draft.markov_head.memory.parameters())
    ids = torch.randint(22, (2, 18))
    loss, _, _ = model(
        ids, torch.randn(2, 18, 32), torch.ones_like(ids), torch.randn(2, 18, 16)
    )
    loss.backward()
    optimizer.step()
    assert draft.markov_head.memory.value.weight.count_nonzero() > 0
    if anchor_injection:
        assert draft.markov_head.memory.anchor_readout.value.weight.count_nonzero() > 0
    for name, weight in src.state_dict().items():
        torch.testing.assert_close(draft.state_dict()[name], weight, atol=0, rtol=0)


def test_backbone_muon_update_and_resume():
    import copy

    draft = DSparkDraftModel(config())
    def make_optimizer(model):
        return BF16Optimizer(model, lr=0.001, total_steps=10, engram_table_5x_lr=True,
                             backbone_muon=True, warmup_ratio=0.2)

    opt = make_optimizer(draft)
    adam = {p for group in opt.optimizer.param_groups for p in group["params"]}
    muon = set(opt.muon.param_groups[0]["params"])
    assert not adam & muon and adam | muon == set(opt.fp32_params)
    for (name, p), master in zip(draft.named_parameters(), opt.fp32_params):
        assert (master in muon) == (name.startswith(("layers.", "fc.")) and p.ndim == 2)
        p.grad = torch.randn_like(p)
    before = draft.fc.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, draft.fc.weight)
    other = copy.deepcopy(draft)
    restored = make_optimizer(other)
    with patch("specforge.optimizer.print_on_rank0"):
        restored.load_state_dict(copy.deepcopy(opt.state_dict()))
    for a, b in zip(draft.parameters(), other.parameters()):
        a.grad = torch.randn_like(a)
        b.grad = a.grad.clone()
    opt.step()
    restored.step()
    for a, b in zip(draft.parameters(), other.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_engram_table_lr_group_and_resume():
    model = DSparkDraftModel(config())

    def optimizer():
        return BF16Optimizer(model, lr=0.001, weight_decay=0.1, total_steps=10,
                             warmup_ratio=0.2, engram_table_5x_lr=True)

    opt = optimizer()
    regular, tables = opt.optimizer.param_groups
    table_params = set(model.markov_head.memory.tables.parameters())
    assert set(tables["params"]) == {
        master for p, master in zip(opt.model_params, opt.fp32_params) if p in table_params
    }
    assert (regular["weight_decay"], tables["weight_decay"]) == (0.1, 0.0)
    for _ in range(5):
        assert tables["lr"] == pytest.approx(5 * regular["lr"])
        opt.step()
    restored = optimizer()
    with patch("specforge.optimizer.print_on_rank0"):
        restored.load_state_dict(opt.state_dict())
        restored.rebase_learning_rate(0.002)
    assert restored.scheduler.base_lrs == pytest.approx([0.002, 0.01])
    restored.step()
    regular, tables = restored.optimizer.param_groups
    assert tables["lr"] == pytest.approx(5 * regular["lr"])


@pytest.mark.parametrize("hf_source", [False, True])
@pytest.mark.parametrize("sample_from_anchor", [True, False])
@pytest.mark.parametrize("vector_gate", [False, True])
@pytest.mark.parametrize("signed_sqrt_gate", [False, True])
def test_vanilla_warm_start_and_engram_hf_roundtrip(tmp_path, hf_source, sample_from_anchor, vector_gate, signed_sqrt_gate):
    vanilla = DSparkDraftModel(config("vanilla")).bfloat16()
    c = config()
    c.dflash_config["engram"]["signed_sqrt_gate"] = signed_sqrt_gate
    c.sample_from_anchor = sample_from_anchor
    if vector_gate:
        c.dflash_config["engram"]["vector_gate"] = True
    draft = DSparkDraftModel(c).bfloat16()
    src = tmp_path / "vanilla"
    src.mkdir()
    if hf_source:
        vanilla.save_pretrained(src)
    else:
        torch.save(
            {"draft_state_dict": vanilla.state_dict()}, src / "training_state.pt"
        )
    warm_start_draft_model(draft, str(src), draft_config=c, strategy="dspark")
    tokens = torch.tensor([[1, 5, 7]])
    hidden = torch.randn(1, 3, 16).bfloat16()
    base = torch.randn(1, 3, 23).bfloat16()
    buckets = draft.markov_head.memory.bucket_ids(tokens)
    kwargs = dict(prev_token_ids=tokens, hidden_states=hidden)
    torch.testing.assert_close(
        draft.apply_logits_head(base, **kwargs, engram_bucket_ids=buckets),
        vanilla.apply_logits_head(base, **kwargs),
        atol=0,
        rtol=0,
    )
    with torch.no_grad():
        draft.markov_head.memory.value.weight.normal_()
        if vector_gate:
            assert draft.markov_head.memory.vector_gate_proj.weight.count_nonzero() == 0
            assert draft.markov_head.memory.vector_gate_proj.bias.count_nonzero() == 0
            draft.markov_head.memory.vector_gate_proj.weight.normal_(std=0.1)
            draft.markov_head.memory.vector_gate_proj.bias.normal_(std=0.1)
    expected = draft.apply_logits_head(base, **kwargs, engram_bucket_ids=buckets)
    wrapped = training(draft)
    contract = resume_contract(SimpleNamespace(training=TrainingConfig(strategy="dspark")), draft, wrapped)
    weights = DSparkTrainStrategy(wrapped).checkpoint_state_filter(wrapped.state_dict())
    state = {"draft_state_dict": weights, **contract}
    ckpt = tmp_path / "training_state.pt"
    torch.save(state, ckpt)
    cfg = tmp_path / "draft.json"
    c.to_json_file(cfg)
    dest = tmp_path / "hf"
    assert (
        specforge_cli(
            [
                "export",
                "--to",
                "hf",
                "--checkpoint",
                str(ckpt),
                "--draft-config",
                str(cfg),
                "--output-dir",
                str(dest),
            ]
        )
        == 0
    )
    restored = DSparkDraftModel.from_pretrained(dest, dtype=torch.bfloat16)
    assert restored.markov_head.memory.signed_sqrt_gate is signed_sqrt_gate
    assert restored.sample_from_anchor is sample_from_anchor
    assert contract["dspark_sample_from_anchor"] is sample_from_anchor
    restored_ids = restored.markov_head.memory.bucket_ids(tokens)
    torch.testing.assert_close(restored_ids, buckets)
    torch.testing.assert_close(
        restored.apply_logits_head(base, **kwargs, engram_bucket_ids=restored_ids),
        expected,
        atol=0,
        rtol=0,
    )
    c.sample_from_anchor = not sample_from_anchor
    c.to_json_file(cfg)
    with pytest.raises(ValueError, match="sample_from_anchor"):
        materialize_draft(state, str(cfg))
    c.sample_from_anchor = sample_from_anchor
    c.dflash_config["engram"]["hash_multipliers"][0] += 2
    c.to_json_file(cfg)
    # Reload from disk: the checkpoint contract must not follow the config mutation.
    with pytest.raises(ValueError, match="hash"):
        materialize_draft(torch.load(ckpt), str(cfg))


def test_engram_checkpoint_requires_all_memory_weights_and_same_hash(tmp_path):
    cfg = config()
    draft = DSparkDraftModel(cfg)
    record = {
        "draft_state_dict": dict(draft.state_dict()),
        "dspark_engram": dict(cfg.dflash_config["engram"]),
    }
    path = tmp_path / "training_state.pt"
    cfg_path = tmp_path / "draft.json"
    cfg.to_json_file(cfg_path)
    del record["draft_state_dict"]["markov_head.memory.tables.3.weight"]
    torch.save(record, path)
    with pytest.raises(ValueError, match="tables.3.weight"):
        warm_start_draft_model(draft, str(path), draft_config=cfg, strategy="dspark")
    with pytest.raises(ValueError, match="tables.3.weight"):
        materialize_draft(record, str(cfg_path))
    record["dspark_engram"]["hash_multipliers"] = [11, 13, 17]
    torch.save(record, path)
    with pytest.raises(ValueError, match="hash"):
        warm_start_draft_model(draft, str(path), draft_config=cfg, strategy="dspark")


def test_scratch_build_matches_seeded_vanilla_and_anchor_sampling(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from specforge.algorithms import model_providers

    monkeypatch.setattr(model_providers, "_device", lambda: torch.device("cpu"))
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            draft_checkpoint_path=None,
            torch_dtype="bfloat16",
            cache_dir=None,
            trust_remote_code=False,
        ),
        training=SimpleNamespace(attention_backend="sdpa", strategy="dspark"),
    )
    torch.manual_seed(42)
    vanilla = model_providers.build_registered_draft(cfg, config("vanilla"))
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    draft = model_providers.build_registered_draft(cfg, config())
    assert torch.equal(torch.get_rng_state(), rng)
    for name, param in vanilla.named_parameters():
        torch.testing.assert_close(draft.get_parameter(name), param, atol=0, rtol=0)
    tokens = torch.tensor([[1, 3, 5, 7]])
    h = torch.randn(1, 4, 16).bfloat16()
    logits = torch.randn(1, 4, 23).bfloat16()
    args = dict(prev_token_ids=tokens, hidden_states=h)
    baseline = vanilla.apply_logits_head(logits, **args)

    def check(model):
        memory = model.markov_head.memory
        assert memory.value.weight.count_nonzero() == 0
        for table in memory.tables:
            assert 0.01 < table.weight.float().std() < 0.03
        for norm in (memory.query_norm, memory.key_norm):
            assert (norm.weight == 1).all()
        actual = model.apply_logits_head(
            logits, engram_bucket_ids=memory.bucket_ids(tokens), **args
        )
        torch.testing.assert_close(actual, baseline, atol=0, rtol=0)

    check(draft)
    vanilla.save_pretrained(tmp_path)
    cfg.model.draft_checkpoint_path = str(tmp_path)
    check(model_providers.build_registered_draft(cfg, config()))


def pattern_reference(prefix, pattern, options):
    """Brute-force bucket id for one head pattern; prefix ends with the candidate."""
    offsets = _PATTERN_OFFSETS[pattern]
    if len(prefix) <= max(offsets):
        return -1
    mixed = 0
    for offset in offsets:
        mixed ^= prefix[len(prefix) - 1 - offset] * options["hash_multipliers"][offset]
    return mixed % options["bucket_counts"]


def engram_options(**overrides):
    options = dict(
        hash_version="xor_v1",
        heads_per_order=2,
        bucket_counts=[31, 37, 41, 43],
        hash_multipliers=[73856093, 19349663, 83492791],
        head_dim=2,
    )
    options.update(overrides)
    return options


def test_engram_default_patterns_reproduce_legacy_layout():
    options = engram_options()
    memory = EngramMemory(options, 8, 4, 1e-6)
    assert memory.pattern_names == ("t-1|t", "t-1|t", "t-2|t-1|t", "t-2|t-1|t")
    ids = torch.tensor([[5, 0, 9, 9], [3, 1, 2, 7]])
    buckets = memory.bucket_ids(ids)
    for b in range(2):
        for p in range(ids.size(1)):
            expected = torch.tensor(
                bucket_reference(ids[b, : p + 1].tolist(), options)
            )
            torch.testing.assert_close(buckets[b, p], expected)


def test_engram_mixed_head_patterns_bucket_ids():
    patterns = ["t-2", "t-1", "t-2|t", "t-2|t-1", "t-1|t", "t-2|t-1|t"]
    options = engram_options(
        head_patterns=patterns, bucket_counts=[17, 19, 23, 29, 31, 37]
    )
    memory = EngramMemory(options, 8, 4, 1e-6)
    ids = torch.tensor([[5, 0, 9, 9], [3, 1, 2, 7]])
    buckets = memory.bucket_ids(ids)
    assert buckets.shape == (2, 4, 6)
    for b in range(2):
        for p in range(ids.size(1)):
            prefix = ids[b, : p + 1].tolist()
            expected = [
                pattern_reference(prefix, name, dict(options, bucket_counts=count))
                for name, count in zip(patterns, options["bucket_counts"])
            ]
            torch.testing.assert_close(buckets[b, p], torch.tensor(expected))
    # Sequence starts must yield -1 for heads whose history is unavailable,
    # while candidate-inclusive heads with full history stay valid.
    assert (buckets[0, 0] == -1).all()
    assert buckets[0, 1][4] != -1  # t-1|t needs only the previous token


def test_engram_head_pattern_validation():
    with pytest.raises(ValueError, match="Unsupported Engram head patterns"):
        EngramMemory(engram_options(head_patterns=["t-3"]), 8, 4, 1e-6)
    with pytest.raises(ValueError, match="bucket count"):
        EngramMemory(
            engram_options(
                head_patterns=["t-1|t", "t-2|t-1|t"], bucket_counts=[31, 37, 41]
            ),
            8,
            4,
            1e-6,
        )
    with pytest.raises(ValueError, match="non-empty"):
        EngramMemory(engram_options(head_patterns=[]), 8, 4, 1e-6)


def test_engram_weight_layout_tracks_head_patterns():
    legacy = engram_options()
    mixed = engram_options(
        head_patterns=["t-1|t", "t-2|t-1|t"], bucket_counts=[31, 37]
    )
    assert "head_patterns" not in engram_weight_layout(legacy)
    assert engram_weight_layout(mixed)["head_patterns"] == ["t-1|t", "t-2|t-1|t"]
    assert engram_weight_layout(legacy) != engram_weight_layout(mixed)


@pytest.mark.parametrize("pos0_no_markov", [False, True])
def test_engram_pos0_no_markov_keeps_backbone_logits(pos0_no_markov):
    torch.manual_seed(7)
    c = config()
    c.dflash_config["pos0_no_markov"] = pos0_no_markov
    draft = DSparkDraftModel(c)
    memory = draft.markov_head.memory
    assert draft.pos0_no_markov is pos0_no_markov
    bsz, blocks, block_size = 2, 3, c.block_size
    base = torch.randn(bsz, blocks, block_size, c.vocab_size)
    hidden = torch.randn(bsz, blocks, block_size, c.hidden_size)
    prev = torch.randint(0, c.vocab_size - 1, (bsz, blocks, block_size))
    buckets = torch.randint(
        0, 8, (bsz, blocks, block_size, len(memory.bucket_counts))
    )
    out = draft.apply_logits_head(
        base,
        prev_token_ids=prev,
        hidden_states=hidden,
        engram_bucket_ids=buckets,
    )
    assert out.shape == base.shape
    if pos0_no_markov:
        torch.testing.assert_close(out[..., 0, :], base[..., 0, :], rtol=0, atol=0)
        assert not torch.equal(out[..., 1:, :], base[..., 1:, :])
    else:
        assert not torch.equal(out[..., 0, :], base[..., 0, :])


@pytest.mark.parametrize("enabled", [False, True])
def test_signed_sqrt_gate_formula_and_gradients(enabled):
    options = dict(config().dflash_config["engram"], signed_sqrt_gate=enabled, value_init="random")
    memory = EngramMemory(options, 16, 4, 1e-6)
    hidden = torch.randn(1, 4, 16, requires_grad=True)
    ids = memory.bucket_ids(torch.tensor([[1, 2, 3, 4]]))
    # Include exact-zero scores to check the numerical guard in backward.
    with torch.no_grad():
        hidden[:, 0].zero_()
    rows = torch.cat([table(ids[..., i].clamp_min(0)) * (ids[..., i] >= 0).unsqueeze(-1)
                      for i, table in enumerate(memory.tables)], -1)
    q = memory.query_norm(memory.query(hidden))
    k = memory.key_norm(memory.key(rows))
    score = (q.float() * k.float()).sum(-1, keepdim=True) * memory.scale
    if enabled:
        score = score.sign() * score.abs().clamp_min(1e-6).sqrt()
    expected = score.sigmoid() * memory.value(rows)
    actual = memory(ids, hidden)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual.sum().backward()
    assert torch.isfinite(hidden.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in memory.parameters())


def test_signed_sqrt_gate_default_and_contract():
    options = config().dflash_config["engram"]
    old = EngramMemory(options, 16, 4, 1e-6)
    disabled = EngramMemory(dict(options, signed_sqrt_gate=False), 16, 4, 1e-6)
    disabled.load_state_dict(old.state_dict())
    with torch.no_grad():
        old.value.weight.normal_()
        disabled.load_state_dict(old.state_dict())
    hidden = torch.randn(1, 3, 16)
    ids = old.bucket_ids(torch.tensor([[1, 2, 3]]))
    torch.testing.assert_close(old(ids, hidden), disabled(ids, hidden), atol=0, rtol=0)
    assert engram_weight_layout(options) == engram_weight_layout(dict(options, signed_sqrt_gate=False))
    assert engram_weight_layout(options) != engram_weight_layout(dict(options, signed_sqrt_gate=True))
    with pytest.raises(ValueError, match="signed_sqrt_gate must be a boolean"):
        EngramMemory(dict(options, signed_sqrt_gate="true"), 16, 4, 1e-6)


def anchor_config(enabled=True, sample_from_anchor=True):
    c = config()
    c.num_hidden_layers = 2
    c.layer_types = ["full_attention"] * 2
    c.sample_from_anchor = sample_from_anchor
    c.dflash_config["engram"]["vector_gate"] = True
    if enabled:
        c.dflash_config["engram"]["anchor_injection_layer"] = 1
    return c


@pytest.mark.parametrize("sample_from_anchor", [True, False])
def test_anchor_injection_positions_causality_and_shared_table_gradients(
    sample_from_anchor,
):
    torch.manual_seed(51)
    draft = DSparkDraftModel(anchor_config(sample_from_anchor=sample_from_anchor))
    wrapper = training(draft)
    memory = draft.markov_head.memory
    ids = torch.randint(22, (2, 12))
    features = torch.randn(2, 12, 32)
    mask = torch.ones_like(ids)
    anchors = torch.tensor([[0, 3], [2, 3]])
    keep = torch.tensor([[True, True], [True, False]])
    wrapper._sample_anchor_positions = lambda *args: (anchors, keep)
    with patch.object(draft, "forward", wraps=draft.forward) as call:
        _, _, before = wrapper._forward_draft_blocks(ids, features, mask)
    kw = call.call_args.kwargs
    expected = memory.bucket_ids(ids)[torch.arange(2)[:, None], anchors]
    torch.testing.assert_close(kw["anchor_engram_bucket_ids"], expected)
    assert memory.anchor_readout.value.weight.count_nonzero() == 0
    # A zero-initialized injection must exactly preserve the existing backbone.
    draft.requires_anchor_engram = False
    _, _, disabled = wrapper._forward_draft_blocks(ids, features, mask)
    torch.testing.assert_close(before, disabled, atol=0, rtol=0)
    draft.requires_anchor_engram = True
    with torch.no_grad():
        memory.anchor_readout.value.weight.normal_(std=0.1)
        memory.value.weight.normal_(std=0.1)
    width = wrapper.query_block_size
    h = torch.randn(2, 2 * width, 16)
    actual = draft._prepare_layer_input(1, h, expected, keep).reshape(2, 2, width, 16)
    original = h.reshape_as(actual)
    torch.testing.assert_close(actual[:, :, 1:], original[:, :, 1:], atol=0, rtol=0)
    torch.testing.assert_close(
        actual[:, :, 0][~keep], original[:, :, 0][~keep], atol=0, rtol=0
    )
    assert not torch.equal(actual[:, :, 0][keep], original[:, :, 0][keep])
    torch.testing.assert_close(
        draft._prepare_layer_input(0, h, expected, keep), h, atol=0, rtol=0
    )
    _, _, output = wrapper._forward_draft_blocks(ids, features, mask)
    changed_ids, changed_features = ids.clone(), features.clone()
    changed_ids[:, 4:] = (changed_ids[:, 4:] + 1) % 22
    changed_features[:, 4:] = torch.randn_like(changed_features[:, 4:]) * 10
    _, _, changed = wrapper._forward_draft_blocks(changed_ids, changed_features, mask)
    valid = keep[..., None, None].expand(2, 2, 7, 16)
    torch.testing.assert_close(
        output.reshape(2, 2, 7, 16)[valid],
        changed.reshape(2, 2, 7, 16)[valid],
        atol=0,
        rtol=0,
    )
    assert not torch.equal(
        output.reshape(2, 2, 7, 16)[valid], before.reshape(2, 2, 7, 16)[valid]
    )
    # Both consumers backpropagate into the sole registered set of tables.
    table = memory.tables[0].weight
    backbone_grad = torch.autograd.grad(
        output.square().sum(), table, retain_graph=True
    )[0]
    head_loss = memory(expected, torch.randn(2, 2, 16)).square().sum()
    head_grad = torch.autograd.grad(head_loss, table, retain_graph=True)[0]
    total_grad = torch.autograd.grad(output.square().sum() + head_loss, table)[0]
    assert backbone_grad.abs().sum() > 0 and head_grad.abs().sum() > 0
    torch.testing.assert_close(total_grad, backbone_grad + head_grad)
    assert sum(isinstance(m, torch.nn.Embedding) for m in memory.modules()) == len(
        memory.tables
    )


@pytest.mark.parametrize("sample_from_anchor", [True, False])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_anchor_online_training_gradients(sample_from_anchor, checkpointing):
    draft = DSparkDraftModel(anchor_config(sample_from_anchor=sample_from_anchor))
    if checkpointing:
        draft.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    wrapper = training(draft)
    wrapper._sample_anchor_positions = lambda *args: (
        torch.tensor([[3]]),
        torch.tensor([[True]]),
    )
    ids, mask = torch.randint(22, (1, 12)), torch.ones(1, 12, dtype=torch.long)
    features, target_last = torch.randn(1, 12, 32), torch.randn(1, 12, 16)
    opt = torch.optim.AdamW(draft.parameters(), lr=0.003)
    loss, _, _ = wrapper(ids, features, mask, target_last)
    loss.backward()
    assert draft.markov_head.memory.anchor_readout.value.weight.grad.abs().sum() > 0
    opt.step()
    opt.zero_grad()
    loss, _, _ = wrapper(ids, features, mask, target_last)
    loss.backward()
    opt.step()
    opt.zero_grad()
    loss, _, _ = wrapper(ids, features, mask, target_last)
    loss.backward()
    for name, p in draft.markov_head.memory.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


@pytest.mark.parametrize("hf_source", [False, True])
def test_anchor_engram_warmstart_and_hf_export(tmp_path, hf_source):
    old = DSparkDraftModel._from_config(
        anchor_config(False), torch_dtype=torch.bfloat16
    )
    with torch.no_grad():
        old.markov_head.memory.value.weight.normal_()
    c = anchor_config()
    draft = DSparkDraftModel._from_config(c, torch_dtype=torch.bfloat16)
    src = tmp_path / "old"
    src.mkdir()
    if hf_source:
        old.save_pretrained(src)
    else:
        torch.save(
            {
                "draft_state_dict": old.state_dict(),
                "dspark_engram": old.config.dflash_config["engram"],
            },
            src / "training_state.pt",
        )
    warm_start_draft_model(draft, str(src), draft_config=c, strategy="dspark")
    assert draft.markov_head.memory.anchor_readout.value.weight.count_nonzero() == 0
    for name, weight in old.state_dict().items():
        torch.testing.assert_close(draft.state_dict()[name], weight, atol=0, rtol=0)
    with torch.no_grad():
        draft.markov_head.memory.anchor_readout.value.weight.normal_(std=0.1)
    wrapped = training(draft)
    contract = resume_contract(
        SimpleNamespace(training=TrainingConfig(strategy="dspark")), draft, wrapped
    )
    state = {"draft_state_dict": draft.state_dict(), **contract}
    ckpt, cfg, dest = tmp_path / "state.pt", tmp_path / "draft.json", tmp_path / "hf"
    torch.save(state, ckpt)
    c.to_json_file(cfg)
    assert (
        specforge_cli(
            [
                "export",
                "--to",
                "hf",
                "--checkpoint",
                str(ckpt),
                "--draft-config",
                str(cfg),
                "--output-dir",
                str(dest),
            ]
        )
        == 0
    )
    restored = DSparkDraftModel.from_pretrained(dest, dtype=torch.bfloat16)
    assert restored.requires_anchor_engram
    assert restored.markov_head.memory.anchor_injection_layer == 1
    kw = dict(
        position_ids=torch.arange(12).unsqueeze(0),
        noise_embedding=torch.randn(1, 7, 16).bfloat16(),
        target_hidden=torch.randn(1, 5, 32).bfloat16(),
        anchor_engram_bucket_ids=draft.markov_head.memory.bucket_ids(
            torch.tensor([[1, 2, 3]])
        )[:, -1:],
        anchor_engram_keep_mask=torch.ones(1, 1, dtype=torch.bool),
    )
    torch.testing.assert_close(restored(**kw), draft(**kw), atol=0, rtol=0)
    for name, weight in draft.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], weight, atol=0, rtol=0)
    # Exact resume/export must not silently remove injection from a trained model.
    with pytest.raises(ValueError, match="disagree"):
        anchor_config(False).to_json_file(tmp_path / "wrong.json")
        materialize_draft(state, str(tmp_path / "wrong.json"))


@pytest.mark.parametrize("layer", [-1, True, 2, "1"])
def test_anchor_engram_rejects_invalid_layer(layer):
    c = anchor_config()
    c.dflash_config["engram"]["anchor_injection_layer"] = layer
    with pytest.raises(ValueError, match="anchor_injection_layer"):
        DSparkDraftModel(c)
