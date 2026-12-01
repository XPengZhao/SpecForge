"""Deterministic, disk-backed CSTM candidate statistics."""

from collections import Counter

import torch


def count_transitions(rows, connection, vocab_size):
    connection.execute("CREATE TABLE transitions (n INTEGER, key INTEGER, token INTEGER, count INTEGER, PRIMARY KEY(n,key,token)) WITHOUT ROWID")
    counts = Counter()
    for index, row in enumerate(rows, 1):
        ids = torch.as_tensor(row["input_ids"]).reshape(-1).tolist()
        mask = torch.as_tensor(row["loss_mask"]).reshape(-1).tolist()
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
        if index % 10000 == 0:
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
