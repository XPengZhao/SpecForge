import hashlib
import importlib.util
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import pytest
from tests.test_runtime.test_dspark_markov_engram import config, training
from specforge.algorithms.dspark.providers import build_draft, resume_contract
from specforge.config.schema import TrainingConfig
from specforge.modeling.draft.dspark import DSparkDraftModel
from specforge.export.checkpoint_io import materialize_draft


def fixture(tmp_path):
    spec = importlib.util.spec_from_file_location('builder', Path(__file__).parents[2] / 'scripts/build_cstm_table.py')
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    rows = [dict(input_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], loss_mask=[0, 0] + [1]*10)] * 2
    with sqlite3.connect(':memory:') as db:
        builder.count_transitions(rows, db, 23)
        table = builder.select_table(db, 30, 2, 2, 23)
    path = tmp_path / 'table.pt'
    torch.save(table, path)
    c = config('vanilla')
    c.dflash_config.update(markov_head_type='cstm', cstm=dict(lookup_version='exact_radix_v1', entry_counts=[len(table['keys2']), len(table['keys3'])], candidate_count=2, query_rank=4, table_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    baseline = DSparkDraftModel(config('vanilla'))
    checkpoint = tmp_path / 'baseline'
    checkpoint.mkdir()
    torch.save(dict(draft_state_dict=baseline.state_dict()), checkpoint / 'training_state.pt')
    cfg = SimpleNamespace(model=SimpleNamespace(draft_checkpoint_path=str(checkpoint), cstm_table_path=str(path), torch_dtype='float32', cache_dir=None, trust_remote_code=False), training=TrainingConfig(strategy='dspark', dspark_train_cstm_only=True, attention_backend='sdpa'))
    with patch('specforge.algorithms.model_providers._device', return_value='cpu'):
        draft = build_draft(cfg, c)
    return draft, baseline, cfg, table


@pytest.mark.parametrize('sample_from_anchor', [True, False])
def test_causal_training_and_export(tmp_path, sample_from_anchor):
    draft, baseline, cfg, table = fixture(tmp_path)
    draft.sample_from_anchor = sample_from_anchor
    draft.config.sample_from_anchor = sample_from_anchor
    memory = draft.markov_head.memory
    ids = torch.arange(1, 13)[None]
    entries = memory.bucket_ids(ids)
    assert entries[0, 0] == 0
    assert entries[0, 1] == 1
    assert entries[0, 2] == 1 + len(table['keys2'])
    for i in range(12):
        assert memory.bucket_ids(ids[:, :i+1])[0, -1] == entries[0, i]
    assert memory.bucket_ids(torch.tensor([[20, 21, 22]])).count_nonzero() == 0
    h, logits = torch.randn(1, 12, 16), torch.randn(1, 12, 23)
    base = baseline.apply_logits_head(logits, prev_token_ids=ids, hidden_states=h)
    actual = draft.apply_logits_head(logits, prev_token_ids=ids, hidden_states=h, engram_bucket_ids=entries)
    torch.testing.assert_close(base, actual, rtol=0, atol=0)
    assert all(p.requires_grad == n.startswith('markov_head.memory.') for n,p in draft.named_parameters())
    model = training(draft)
    model._sample_anchor_positions = lambda *args: (torch.tensor([[2]]), torch.tensor([[True]]))
    features, final = torch.randn(1,12,32), torch.randn(1,12,16)
    opt = torch.optim.AdamW(memory.parameters(), lr=.01)
    for step in range(2):
        with patch.object(draft, 'apply_logits_head', wraps=draft.apply_logits_head) as call:
            loss, _, _ = model(ids, features, torch.ones_like(ids), final)
        torch.testing.assert_close(call.call_args.kwargs['engram_bucket_ids'], entries[:,2:9].unsqueeze(1))
        loss.backward()
        assert memory.weights.weight.grad.abs().sum() > 0
        assert memory.bias.weight.grad.abs().sum() > 0
        if step:
            assert memory.query.weight.grad.abs().sum() > 0
        opt.step()
        opt.zero_grad()
    for name, weight in baseline.state_dict().items():
        torch.testing.assert_close(draft.state_dict()[name], weight, rtol=0, atol=0)
    cpath = tmp_path / 'config.json'
    draft.config.to_json_file(cpath)
    state = dict(draft_state_dict=draft.state_dict(), **resume_contract(cfg, draft, model))
    restored = materialize_draft(state, str(cpath))
    dest = tmp_path / 'hf'
    restored.save_pretrained(dest)
    restored = DSparkDraftModel.from_pretrained(dest)
    for name, value in draft.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value.to(restored.state_dict()[name].dtype), rtol=0, atol=0)
    fixed = draft.config.to_dict()
    fixed['dflash_config']['cstm'] = {k: v for k, v in state['dspark_cstm'].items()
                                     if k not in ('entry_counts', 'table_sha256')}
    fixed_path = tmp_path / 'fixed.json'
    import json
    fixed_path.write_text(json.dumps(fixed))
    assert materialize_draft(state, str(fixed_path)).config.dflash_config['cstm'] == state['dspark_cstm']
    state['dspark_cstm'] = dict(state['dspark_cstm'], table_sha256='wrong')
    with pytest.raises(ValueError, match='CSTM'):
        materialize_draft(state, str(cpath))


def test_sparse_correction_and_table_validation(tmp_path):
    from specforge.training.cstm_table import load_cstm_table
    draft, _, _, table = fixture(tmp_path)
    memory = draft.markov_head.memory
    ids = torch.tensor([[1, 2, 3]])
    entries = memory.bucket_ids(ids)
    with torch.no_grad():
        memory.bias.weight.fill_(2)
    logits = torch.zeros(1, 3, 23)
    out = memory(entries, torch.randn(1, 3, 16), logits)
    expected = torch.zeros_like(logits)
    expected[0, 1, 3] = 2
    expected[0, 2, 4] = 2
    torch.testing.assert_close(out, expected)
    path = tmp_path / 'bad.pt'
    torch.save(dict(table, vocab_size=24), path)
    with pytest.raises(ValueError, match='SHA-256'):
        load_cstm_table(draft, path)
    draft.config.dflash_config['cstm']['table_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='vocabulary'):
        load_cstm_table(draft, path)
    table['token_ids'][1].fill_(-1)
    torch.save(table, path)
    draft.config.dflash_config['cstm']['table_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='at least one candidate'):
        load_cstm_table(draft, path)


def test_no_future_tokens_in_cstm_logits(tmp_path):
    draft, _, _, _ = fixture(tmp_path)
    with torch.no_grad():
        draft.markov_head.memory.weights.weight.normal_()
        draft.markov_head.memory.bias.weight.normal_()
    model = training(draft)
    model._sample_anchor_positions = lambda *args: (torch.tensor([[2]]), torch.tensor([[True]]))
    ids = torch.arange(1, 13)[None]
    features, final = torch.randn(1, 12, 32), torch.randn(1, 12, 16)
    outputs = []
    for tokens in (ids, torch.cat([ids[:, :3], (ids[:, 3:] + 1) % 22], dim=1)):
        with patch.object(draft, 'apply_logits_head', wraps=draft.apply_logits_head) as call:
            model(tokens, features, torch.ones_like(ids), final)
        outputs.append(draft.apply_logits_head(*call.call_args.args, **call.call_args.kwargs))
    torch.testing.assert_close(outputs[0][:, :, 0], outputs[1][:, :, 0], rtol=0, atol=0)


def test_stage_owned_head_does_not_require_top_level_markov(tmp_path):
    draft, _, cfg, _ = fixture(tmp_path)
    model = training(draft)
    stage_owned = SimpleNamespace(config=draft.config, target_layer_ids=draft.target_layer_ids,
                                  layers=draft.layers)
    # DeepSeek/GLM own their head in final_stage, not on the draft root.
    assert 'dspark_cstm' not in resume_contract(cfg, stage_owned, model)
    cfg.training.dspark_train_cstm_only = False
    cfg.model.cstm_table_path = None
    with patch('specforge.algorithms.model_providers.build_registered_draft', return_value=stage_owned):
        assert build_draft(cfg, draft.config) is stage_owned


def test_candidate_statistics_mask_order_and_fallback():
    from specforge.training.cstm_builder import count_transitions, select_table
    from specforge.modeling.draft.markov_cstm import CSTM
    rows = [dict(input_ids=[1, 2, 3, 4], loss_mask=[0, 0, 0, 1]),
            dict(input_ids=[9, 2, 3, 5], loss_mask=[0, 0, 0, 1]),
            dict(input_ids=[1, 2, 3, 4], loss_mask=[0, 0, 0, 1])]
    with sqlite3.connect(':memory:') as db:
        count_transitions(rows, db, 23)
        table = select_table(db, 1, 2, 1, 23)
    assert table['keys2'].tolist() == [2 * 23 + 3]
    assert table['keys3'].tolist() == [1 * 23**2 + 2 * 23 + 3]
    assert table['token_ids'].tolist() == [[-1, -1], [4, 5], [4, -1]]
    memory = CSTM(dict(entry_counts=[1, 1], candidate_count=2, query_rank=4,
                       lookup_version='exact_radix_v1'), 16, 23, 1e-6)
    for name in ('keys2', 'keys3', 'token_ids'):
        getattr(memory, name).copy_(table[name])
    assert memory.bucket_ids(torch.tensor([[1, 2, 3], [9, 2, 3]])).tolist() == [[0, 0, 2], [0, 0, 1]]


def test_hf_baseline_warmstart_retains_zero_cstm(tmp_path):
    from specforge.training.model_loading import warm_start_draft_model
    draft, baseline, _, _ = fixture(tmp_path)
    path = tmp_path / 'baseline-hf'
    baseline.save_pretrained(path)
    warm_start_draft_model(draft, str(path), draft_config=draft.config, strategy='dspark')
    assert draft.markov_head.memory.weights.weight.count_nonzero() == 0
    assert draft.markov_head.memory.bias.weight.count_nonzero() == 0
    for name, value in baseline.state_dict().items():
        torch.testing.assert_close(draft.state_dict()[name], value.to(torch.bfloat16).float(), rtol=0, atol=0)
