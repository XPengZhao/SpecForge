"""Disk-backed full-corpus DSpark prompt preparation and indexed replay."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from bisect import bisect_right
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .preparation_progress import preparation_stage
from .prompt_stream import IndexedPrompts
from .prompt_builder import _iter_records, resolve_training_files, source_cache_key

# The row index stores cumulative ends, so no padding or per-row objects survive.
_COLUMNS = {"ends": "<i8", "ids": "<i4", "mask": "i1"}
_BATCH = 256
_WORKER_OPTIONS = None


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _tokenizer_key(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        vocab = tokenizer.get_vocab()
    else:
        vocab = json.loads(backend.to_str())
        # These change on each encode. The parser sets truncation explicitly.
        vocab.pop("truncation", None)
        vocab.pop("padding", None)
    return _digest(
        [
            type(tokenizer).__module__,
            type(tokenizer).__qualname__,
            vocab,
            getattr(tokenizer, "chat_template", None),
            getattr(tokenizer, "special_tokens_map", None),
            getattr(tokenizer, "truncation_side", None),
            getattr(tokenizer, "init_kwargs", None),
        ]
    )


class _Shard:
    def __init__(self, directory):
        meta = json.loads((directory / "manifest.json").read_text())
        self.count = meta["count"]
        self.fingerprint = meta["fingerprint"]
        for name, dtype in _COLUMNS.items():
            path = directory / name
            length = self.count if name == "ends" else meta["tokens"]
            if path.stat().st_size != length * np.dtype(dtype).itemsize:
                raise ValueError(f"Incomplete prompt cache {path}")
            column = np.memmap(path, dtype=dtype, mode="r") if length else np.empty(0, dtype)
            setattr(self, name, column)
        if self.count and self.ends[-1] != len(self.ids):
            raise ValueError(f"Invalid prompt offsets in {directory}")

    def payload(self, row):
        start = int(self.ends[row - 1]) if row else 0
        stop = int(self.ends[row])
        if not 0 <= start < stop <= len(self.ids):
            raise ValueError("Invalid cached prompt boundaries")
        return {
            "input_ids": self.ids[start:stop].tolist(),
            "loss_mask": self.mask[start:stop].tolist(),
        }


class CachedPrompts(IndexedPrompts):
    """Only materialize Python lists for the current capture window."""

    def __init__(self, shards):
        self.shards = shards
        self.ends = np.cumsum([s.count for s in shards], dtype=np.int64).tolist()
        self.fingerprint = _digest([(s.count, s.fingerprint) for s in shards])
        self.ordered = False

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        part = bisect_right(self.ends, index)
        row = index - (self.ends[part - 1] if part else 0)
        item = {"payload": self.shards[part].payload(row)}
        if self.ordered:
            item["task_id"] = self.task_id(index)
        return item


def _init_worker(options):
    global _WORKER_OPTIONS
    import torch

    torch.set_num_threads(1)
    _WORKER_OPTIONS = options


def _encode(batch, options=None):
    from .preprocessing import preprocess_text_batch

    minimum, kwargs = options or _WORKER_OPTIONS
    # Arrow batches cross the process boundary without pickling Python token lists.
    result = preprocess_text_batch(batch.to_pydict(), **kwargs)
    ids, masks, lengths = [], [], []
    for tokens, mask in zip(result["input_ids"], result["loss_mask"], strict=True):
        tokens = np.asarray(tokens).reshape(-1)
        mask = np.asarray(mask).reshape(-1)
        if not len(tokens) or tokens.size != mask.size or len(tokens) > kwargs["max_length"]:
            raise ValueError("Invalid tokenized prompt length")
        if tokens.dtype.kind not in "iu" or tokens.min() < 0 or tokens.max() > 2147483647:
            raise ValueError("Expected nonnegative int32 token IDs")
        if mask.dtype.kind not in "biu" or mask.min() < 0 or mask.max() > 1:
            raise ValueError("Expected a binary loss mask")
        if mask.sum() >= minimum:
            ids.append(tokens)
            masks.append(mask)
            lengths.append(len(tokens))
    return (
        np.cumsum(lengths, dtype="<i8"),
        np.concatenate(ids, dtype="<i4", casting="unsafe") if ids else np.empty(0, "<i4"),
        np.concatenate(masks, dtype="i1", casting="unsafe") if masks else np.empty(0, "i1"),
    )


def _encoded_batches(dataset, pool, workers, options):
    pending = deque()
    for batch in dataset.with_format("arrow").iter(batch_size=_BATCH):
        if pool is None:
            yield _encode(batch, options)
        else:
            pending.append(pool.submit(_encode, batch.combine_chunks()))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
    for future in pending:
        yield future.result()


def _write(directory, batches):
    count = tokens = 0
    digests = [hashlib.sha256() for _ in _COLUMNS]
    with ExitStack() as stack:
        streams = [stack.enter_context((directory / key).open("wb")) for key in _COLUMNS]
        for ends, ids, masks in batches:
            ends += tokens
            for stream, digest, column in zip(streams, digests, (ends, ids, masks)):
                stream.write(column)
                digest.update(column)
            count += len(ends)
            tokens += len(ids)
    meta = dict(count=count, tokens=tokens, fingerprint=_digest([h.hexdigest() for h in digests]))
    (directory / "manifest.json").write_text(json.dumps(meta))
    return count


def _source_key(path, namespace):
    stat = path.stat()
    return _digest([namespace, str(path), stat.st_size, stat.st_mtime_ns])


def _legacy_batches(root, key, workers, minimum, maximum):
    """Read HF Arrow streams only, never unpickle a .pkl file."""
    from datasets import Dataset

    files = (
        [root / f"{key}.pkl"]
        if workers == 1
        else [root / f"{key}_{i:05d}_of_{workers:05d}.pkl" for i in range(workers)]
    )
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(
                f"Missing legacy shard {file}. Check original inputs and worker count."
            )
    for file in files:
        dataset = Dataset.from_file(str(file)).select_columns(["input_ids", "loss_mask"])
        for batch in dataset.with_format("arrow").iter(batch_size=_BATCH):
            # Old preprocessing wrote one nested [1, length] list per example.
            def unpack(name):
                column = batch[name].combine_chunks()
                if column.null_count or not np.all(column.value_lengths().to_numpy() == 1):
                    raise ValueError(f"Malformed legacy {name} in {file}")
                rows = column.flatten()
                values = rows.flatten()
                if rows.null_count or values.null_count:
                    raise ValueError(f"Null legacy {name} in {file}")
                return rows.value_lengths().to_numpy(), values.to_numpy(zero_copy_only=False)

            lengths, ids = unpack("input_ids")
            mask_lengths, masks = unpack("loss_mask")
            if (
                not np.array_equal(lengths, mask_lengths)
                or lengths.min() < 1
                or lengths.max() > maximum
                or ids.dtype.kind not in "iu"
                or ids.min() < 0
                or ids.max() > 2147483647
                or masks.dtype.kind not in "iub"
                or masks.min() < 0
                or masks.max() > 1
            ):
                raise ValueError(f"Invalid legacy prompts in {file}")
            starts = np.cumsum(lengths) - lengths
            keep = np.add.reduceat(masks, starts, dtype=np.int64) >= minimum
            if not keep.all():
                selected = np.repeat(keep, lengths)
                ids, masks = ids[selected], masks[selected]
            yield np.cumsum(lengths[keep], dtype="<i8"), ids.astype("<i4"), masks.astype("i1")


def _build_shard(root, key, path, namespace, batches):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / "shard"
        staging.mkdir()
        count = _write(staging, batches)
        if key != _source_key(path, namespace):
            raise RuntimeError(f"Input changed during preprocessing: {path}")
        staging.rename(root / key)
        return count


def _load_source(source):
    from datasets import load_dataset

    with preparation_stage("load_dataset", path=str(source)):
        dataset = load_dataset("json", data_files=str(source), split="train")
        return dataset.shuffle(seed=42)


def _cache_sources(sources, root, namespace, options, workers, legacy_key, multiple):
    import fcntl

    minimum, kwargs = options
    pool = None
    next_dataset = None
    with ExitStack() as stack:
        # At most one extra raw dataset open. Warm runs start no threads or workers.
        loader = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        for index, source in enumerate(sources):
            key = _source_key(source, namespace)
            directory = root / key
            with preparation_stage("prompt_cache", path=str(source), key=key) as summary:
                with (root / f"{key}.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if key != _source_key(source, namespace):
                        raise RuntimeError(f"Input changed while waiting for cache: {source}")
                    summary["hit"] = directory.exists()
                    if not summary["hit"] and legacy_key:
                        original_key = (
                            source_cache_key(legacy_key, str(source)) if multiple else legacy_key
                        )
                        with preparation_stage("import_legacy", workers=workers) as progress:
                            batches = _legacy_batches(
                                root.parent, original_key, workers, minimum, kwargs["max_length"]
                            )
                            progress["kept"] = _build_shard(root, key, source, namespace, batches)
                    elif not summary["hit"]:
                        if next_dataset is not None and next_dataset[0] == key:
                            dataset = next_dataset[1].result()
                        else:
                            dataset = _load_source(source)
                        next_dataset = None
                        for upcoming in sources[index + 1 :]:
                            upcoming_key = _source_key(upcoming, namespace)
                            if not (root / upcoming_key).exists():
                                next_dataset = (upcoming_key, loader.submit(_load_source, upcoming))
                                break
                        if workers > 1 and pool is None:
                            os.environ["TOKENIZERS_PARALLELISM"] = "false"
                            pool = stack.enter_context(
                                ProcessPoolExecutor(
                                    max_workers=workers,
                                    mp_context=get_context("spawn"),
                                    initializer=_init_worker,
                                    initargs=(options,),
                                )
                            )
                        with preparation_stage(
                            "tokenize_and_filter", samples=len(dataset), workers=workers
                        ) as progress:
                            batches = _encoded_batches(dataset, pool, workers, options)
                            progress["kept"] = _build_shard(root, key, source, namespace, batches)
                        del dataset
                    shard = _Shard(directory)
                    summary["samples"] = shard.count
            yield shard


def prepare_cached_prompts(
    path, tokenizer, *, data, min_loss_tokens, target_model, legacy_key=None
):
    """Reuse independent shards. Keep capped or pre-tokenized inputs on their old path."""
    from .template import TEMPLATE_REGISTRY

    sources = [Path(name) for name in resolve_training_files(path)]
    for source in sources:
        first = next(_iter_records(str(source)), None)
        if first is None or {"input_ids", "loss_mask"}.intersection(first[1]):
            return None

    template = TEMPLATE_REGISTRY.get(data.chat_template)
    namespace = _digest(
        [
            "online-text-v1",
            data.cache_key,
            target_model,
            _tokenizer_key(tokenizer),
            data.chat_template,
            template.model_dump(),
            data.max_length,
            data.is_preformatted,
            data.train_only_last_turn,
            min_loss_tokens,
            42,
        ]
    )
    options = (
        min_loss_tokens,
        dict(
            tokenizer=tokenizer,
            template=template,
            max_length=data.max_length,
            is_preformatted=data.is_preformatted,
            train_only_last_turn=data.train_only_last_turn,
        ),
    )
    root = Path(data.cache_dir) / "online-prompts"
    root.mkdir(parents=True, exist_ok=True)
    multiple = isinstance(path, (list, tuple)) or Path(path).expanduser().is_dir()
    return CachedPrompts(
        list(
            _cache_sources(
                sources,
                root,
                namespace,
                options,
                data.build_dataset_num_proc,
                legacy_key,
                multiple,
            )
        )
    )
