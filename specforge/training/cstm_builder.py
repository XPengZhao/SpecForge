"""Deterministic, disk-backed CSTM candidate statistics."""

from collections import Counter

import numpy as np

_SCHEMA = "CREATE TABLE IF NOT EXISTS transitions (n INTEGER, key INTEGER, token INTEGER, count INTEGER, PRIMARY KEY(n,key,token)) WITHOUT ROWID"


def count_transitions(rows, connection, vocab_size):
    connection.execute(_SCHEMA)
    _accumulate(rows, connection, vocab_size, progress=True)


def _accumulate(rows, connection, vocab_size, *, progress=False):
    counts = Counter()
    for index, row in enumerate(rows, 1):
        ids = np.asarray(row["input_ids"]).reshape(-1).tolist()
        mask = np.asarray(row["loss_mask"]).reshape(-1).tolist()
        if len(ids) != len(mask) or any(t < 0 or t >= vocab_size for t in ids):
            raise ValueError(f"Invalid tokenized row {index}")
        for position, token in enumerate(ids):
            if not mask[position]:
                continue
            for order in (2, 3):
                if position >= order:
                    key = 0
                    for previous in ids[position - order:position]:
                        key = key * vocab_size + previous
                    counts[order, key, token] += 1
        if index % 256 == 0:
            flush_counts(connection, counts)
        if progress and index % 10000 == 0:
            print(f"Counted {index:,} rows", flush=True)
    flush_counts(connection, counts)


def flush_counts(connection, counts):
    connection.executemany(
        "INSERT INTO transitions VALUES(?,?,?,?) ON CONFLICT(n,key,token) DO UPDATE SET count=count+excluded.count",
        ((*key, count) for key, count in counts.items()),
    )
    connection.commit()
    counts.clear()


def select_table(connection, capacity, k, min_count, vocab_size):
    import torch

    all_keys, all_candidates = [], []
    for order in (2, 3):
        connection.execute("DROP TABLE IF EXISTS selected")
        connection.execute(
            "CREATE TEMP TABLE selected AS SELECT key, SUM(count) AS frequency FROM transitions "
            "WHERE n=? GROUP BY key HAVING SUM(count)>=? ORDER BY frequency DESC,key LIMIT ?",
            (order, min_count, capacity),
        )
        connection.execute("CREATE UNIQUE INDEX selected_key ON selected(key)")
        rows = connection.execute(
            "SELECT key,token FROM (SELECT t.key,t.token,ROW_NUMBER() OVER "
            "(PARTITION BY t.key ORDER BY t.count DESC,t.token) AS rank "
            "FROM transitions t JOIN selected s ON t.key=s.key WHERE t.n=?) "
            "WHERE rank<=? ORDER BY key,rank", (order, k),
        )
        keys, candidates = [], []
        for key, token in rows:
            if not keys or keys[-1] != key:
                keys.append(key)
                candidates.append([])
            candidates[-1].append(token)
        all_keys.append(torch.tensor(keys, dtype=torch.int64))
        all_candidates.extend([row + [-1] * (k - len(row)) for row in candidates])
    return dict(
        vocab_size=vocab_size, keys2=all_keys[0], keys3=all_keys[1],
        token_ids=torch.tensor([[-1] * k] + all_candidates, dtype=torch.int32),
    )


def _count_shard_batch(rows, directory, vocab_size):
    import os
    import sqlite3
    from pathlib import Path

    path = str(Path(directory) / f"worker-{os.getpid()}.sqlite")
    with sqlite3.connect(path) as connection:
        connection.execute(_SCHEMA)
        _accumulate(rows, connection, vocab_size)
    return path, len(rows)


def count_transitions_parallel(rows, connection, vocab_size, *, num_proc=16, batch_size=256, work_dir=None):
    """Bounded dispatch; each worker writes its own DB, then sum exact counts.

    No local pruning: min_count, capacity and candidate Top-K are applied only
    after all shards are merged by select_table, preserving serial tie breaks.
    """
    import multiprocessing
    import tempfile
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from itertools import islice

    if num_proc < 1 or batch_size < 1:
        raise ValueError("CSTM counting workers and batch_size must be positive")
    if num_proc == 1:
        return count_transitions(rows, connection, vocab_size)
    connection.execute(_SCHEMA)
    connection.commit()
    iterator = iter(rows)
    with tempfile.TemporaryDirectory(prefix="cstm-shards-", dir=work_dir) as directory:
        paths, completed, logged = set(), 0, 0
        print(f"CSTM: counting with {num_proc} processes", flush=True)
        with ProcessPoolExecutor(max_workers=num_proc, mp_context=multiprocessing.get_context("spawn")) as pool:
            pending = set()
            exhausted = False
            try:
                while pending or not exhausted:
                    while not exhausted and len(pending) < 2 * num_proc:
                        batch = list(islice(iterator, batch_size))
                        if not batch:
                            exhausted = True
                            break
                        pending.add(pool.submit(_count_shard_batch, batch, directory, vocab_size))
                    if not pending:
                        break
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        path, size = future.result()
                        paths.add(path)
                        completed += size
                    if completed - logged >= 10000:
                        print(f"Counted {completed:,} rows ({num_proc} processes)", flush=True)
                        logged = completed
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
        print(f"Counted {completed:,} rows; merging {len(paths)} shards", flush=True)
        for index, path in enumerate(sorted(paths), 1):
            connection.execute("ATTACH DATABASE ? AS shard", (path,))
            try:
                connection.execute(
                    "INSERT INTO transitions SELECT n,key,token,count FROM shard.transitions WHERE true "
                    "ON CONFLICT(n,key,token) DO UPDATE SET count=transitions.count+excluded.count"
                )
                connection.commit()
            finally:
                connection.execute("DETACH DATABASE shard")
            print(f"CSTM: merged {index}/{len(paths)} shards", flush=True)
