import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from specforge.application import resolve_run
from specforge.config import load_config
from specforge.training.cstm_preparation import prepare_cstm_run, cached_table
from tests.test_runtime.test_dspark_markov_engram import config


class Tokenizer:
    special_tokens_map = {}
    chat_template = 'qwen'

    def get_vocab(self):
        return {str(i): i for i in range(23)}


def make_run(tmp_path):
    recipe = config('vanilla').to_dict()
    recipe['dflash_config'].update(markov_head_type='cstm', cstm=dict(
        lookup_version='exact_radix_v1', candidate_count=2, query_rank=4,
        entries_per_order=30, min_count=2))
    path = tmp_path / 'draft.json'
    path.write_text(json.dumps(recipe))
    data = tmp_path / 'train.jsonl'
    row = dict(input_ids=list(range(1,13)), loss_mask=[0,0]+[1]*10)
    data.write_text((json.dumps(row)+'\n')*2)
    overrides = ['model.draft_block_size=4', f'model.draft_model_config={path}',f'data.train_data_path={data}',
                 f'data.cache_dir={tmp_path / "cache"}']
    cfg = load_config('examples/configs/qwen3-4b-dspark-1server-dp7-disaggregated.yaml', overrides)
    return cfg, overrides


def test_auto_cache_invalidation_and_resume(tmp_path):
    cfg, overrides = make_run(tmp_path)
    original = cfg.model_copy(deep=True)
    algorithm = resolve_run(cfg).algorithm
    with patch('specforge.training.assembly._load_text_tokenizer', return_value=Tokenizer()):
        prepared = prepare_cstm_run(cfg, algorithm)
        path = Path(cfg.model.cstm_table_path)
        assert path.is_file()
        assert cfg.data.cache_key.startswith('cstm-prompts-')
        resolved = json.loads(Path(cfg.model.draft_model_config).read_text())
        options = resolved['dflash_config']['cstm']
        assert options['entry_counts'] == [10, 9]
        # Child processes receive exactly the same paths and preprocessing identity.
        child = load_config('examples/configs/qwen3-4b-dspark-1server-dp7-disaggregated.yaml', overrides+prepared)
        assert child.model.cstm_table_path == str(path)
        assert child.data.cache_key == cfg.data.cache_key
        assert prepare_cstm_run(child, algorithm) == []
        with patch('specforge.training.assembly._prepare_prompts', side_effect=AssertionError('cache miss')):
            again = original.model_copy(deep=True)
            prepare_cstm_run(again, algorithm)
            assert again.model.cstm_table_path == str(path)
        data = Path(original.data.train_data_path)
        data.write_text(data.read_text().replace('12', '13'))
        changed = original.model_copy(deep=True)
        prepare_cstm_run(changed, algorithm)
        assert changed.model.cstm_table_path != str(path)
        changed = original.model_copy(deep=True)
        changed.data.max_prompts = 1
        # A changed preprocessing cap changes the cache identity even on the same file.
        with pytest.raises(ValueError, match='no n-grams'):
            prepare_cstm_run(changed, algorithm)
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    torch.save(dict(dspark_cstm=options, draft_state_dict={}), checkpoint/'training_state.pt')
    resumed = original.model_copy(deep=True)
    resumed.training.resume_from = str(checkpoint)
    data.unlink()
    path.unlink()
    with patch('specforge.training.assembly._load_text_tokenizer', side_effect=AssertionError('resume tokenized')):
        prepare_cstm_run(resumed, algorithm)
    assert resumed.model.cstm_table_path is None
    assert json.loads(Path(resumed.model.draft_model_config).read_text())['dflash_config']['cstm'] == options


def test_single_builder_and_failed_build_retry(tmp_path):
    options = dict(candidate_count=2, entries_per_order=10, min_count=1)
    rows = [dict(input_ids=[1,2,3,4], loss_mask=[0,0,1,1])]
    calls = []
    def factory():
        calls.append(1)
        return rows
    with ThreadPoolExecutor(2) as pool:
        paths = list(pool.map(lambda _: cached_table(factory, tmp_path/'shared', options, 23), range(2)))
    assert paths[0] == paths[1]
    assert len(calls) == 1
    def fail():
        raise RuntimeError('interrupted')
    with pytest.raises(RuntimeError, match='interrupted'):
        cached_table(fail, tmp_path/'retry', options, 23)
    assert not (tmp_path/'retry'/'candidates.pt').exists()
    assert cached_table(factory, tmp_path/'retry', options, 23).exists()
