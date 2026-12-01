import random
import sqlite3

import pytest

from specforge.training.cstm_builder import count_transitions, count_transitions_parallel, select_table


def records():
    rng = random.Random(41)
    rows = [dict(input_ids=[rng.randrange(11) for _ in range(size)],
                 loss_mask=[rng.randrange(2) for _ in range(size)]) for size in range(1, 50)]
    # Counts span batches, with ties and candidates that are locally rare.
    rows += [dict(input_ids=[1, 2, 3, token], loss_mask=[0, 0, 0, 1])
             for token in [4, 5, 6, 4, 5, 6, 7, 7] * 4]
    rows += [dict(input_ids=[], loss_mask=[])]
    return rows


@pytest.mark.parametrize('workers', [1, 2, 3])
def test_parallel_matches_all_counts_and_candidates(tmp_path, workers):
    import torch
    with sqlite3.connect(':memory:') as serial, sqlite3.connect(':memory:') as parallel:
        count_transitions(records(), serial, 11)
        count_transitions_parallel(iter(records()), parallel, 11, num_proc=workers,
                                   batch_size=3, work_dir=tmp_path)
        query = 'SELECT n,key,token,count FROM transitions ORDER BY n,key,token'
        assert serial.execute(query).fetchall() == parallel.execute(query).fetchall()
        for capacity, k, min_count in [(1, 1, 1), (5, 2, 2), (1000, 4, 1), (5, 8, 1000)]:
            expected = select_table(serial, capacity, k, min_count, 11)
            actual = select_table(parallel, capacity, k, min_count, 11)
            for name in ('keys2', 'keys3', 'token_ids'):
                assert torch.equal(actual[name], expected[name])
    assert not list(tmp_path.glob('cstm-shards-*'))


def test_parallel_empty_and_worker_error_cleanup(tmp_path):
    with sqlite3.connect(':memory:') as db:
        count_transitions_parallel([], db, 11, num_proc=2, work_dir=tmp_path)
        assert db.execute('SELECT COUNT(*) FROM transitions').fetchone()[0] == 0
    with sqlite3.connect(':memory:') as db:
        with pytest.raises(ValueError, match='Invalid tokenized row'):
            count_transitions_parallel([dict(input_ids=[99], loss_mask=[1])], db, 11,
                                       num_proc=2, work_dir=tmp_path)
        assert db.execute('SELECT COUNT(*) FROM transitions').fetchone()[0] == 0
    assert not list(tmp_path.glob('cstm-shards-*'))
