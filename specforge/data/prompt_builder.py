"""Build text prompt tasks for the built-in online training providers.

Pre-tokenized JSONL files stay on a standard-library-only fast path. Raw
conversation files load Hugging Face ``datasets`` and the existing Eagle3
preprocessor lazily so importing this module does not initialize either stack.
Other modalities own prompt preparation through ``ServerInputAdapter``.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from .preparation_progress import preparation_rows, preparation_stage

PromptTaskDict = dict[str, Any]


def resolve_training_files(path):
    """Resolve explicit files or dataset directories, preserving source order."""
    entries = path if isinstance(path, (list, tuple)) else [path]
    if not entries:
        raise ValueError("Training source list is empty")
    files = []
    for entry in entries:
        if not os.fspath(entry).strip():
            raise ValueError("Training source path is empty")
        source = Path(entry).expanduser()
        if source.is_dir():
            candidates = [source / "data/train.jsonl", source / "train.jsonl"]
            source = next((p for p in candidates if p.is_file()), None)
            if source is None:
                raise ValueError(f"No data/train.jsonl or train.jsonl in {entry}")
        if not source.is_file():
            raise FileNotFoundError(source)
        resolved = str(source.resolve())
        if resolved in files:
            raise ValueError(f"Duplicate training file: {resolved}")
        files.append(resolved)
    return files


def prepare_prompt_tasks(
    path: str | os.PathLike[str] | list[str],
    tokenizer: Any,
    *,
    chat_template: str | None,
    max_length: int,
    is_preformatted: bool,
    train_only_last_turn: bool,
    cache_dir: str | None,
    cache_key: str | None,
    num_proc: int | None,
    prompt_build_num_proc: int = 1,
    min_loss_tokens: int = 1,
    max_prompts: int | None = None,
) -> list[PromptTaskDict]:
    """Prepare runtime prompt dictionaries from files or dataset directories.

    Each returned item has the control-plane shape
    ``{"payload": {"input_ids": [...], "loss_mask": [...]}}`` and contains no
    tensors. Files whose first record contains ``input_ids`` and ``loss_mask``
    are treated as pre-tokenized. Other files are treated as raw conversation
    data and processed through :func:`build_eagle3_dataset`.

    ``max_prompts`` caps accepted prompts; ``None`` and ``0`` mean no cap.
    """

    _validate_options(
        max_length=max_length,
        min_loss_tokens=min_loss_tokens,
        max_prompts=max_prompts,
        cache_dir=cache_dir,
        cache_key=cache_key,
    )
    if prompt_build_num_proc < 1:
        raise ValueError("prompt_build_num_proc must be positive")
    files = resolve_training_files(path)
    multiple_sources = isinstance(path, (list, tuple)) or Path(path).expanduser().is_dir()
    if multiple_sources:
        tasks = []
        for source in files:
            remaining = None if max_prompts in (None, 0) else max_prompts - len(tasks)
            if remaining == 0:
                break
            stat = os.stat(source)
            identity = [cache_key, source, stat.st_size, stat.st_mtime_ns]
            source_key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
            tasks.extend(prepare_prompt_tasks(
                source, tokenizer, chat_template=chat_template, max_length=max_length,
                is_preformatted=is_preformatted, train_only_last_turn=train_only_last_turn,
                cache_dir=cache_dir, cache_key=source_key if cache_key is not None else None,
                num_proc=num_proc, prompt_build_num_proc=prompt_build_num_proc,
                min_loss_tokens=min_loss_tokens, max_prompts=remaining,
            ))
        return tasks
    path_string = os.path.expanduser(os.fspath(path))
    with preparation_stage("inspect_input", path=path_string) as summary:
        first_record = next(_iter_records(path_string), None)
        summary["format"] = (
            "empty"
            if first_record is None
            else "tokenized" if "input_ids" in first_record[1] else "raw"
        )
    if first_record is None:
        return []

    _, record = first_record
    has_input_ids = "input_ids" in record
    has_loss_mask = "loss_mask" in record
    if has_input_ids != has_loss_mask:
        missing = "loss_mask" if has_input_ids else "input_ids"
        raise ValueError(
            f"pre-tokenized prompt record must contain both input_ids and "
            f"loss_mask; missing {missing} in {path_string!r}"
        )

    limit = None if max_prompts in (None, 0) else max_prompts
    if has_input_ids:
        rows = (
            (record, f"{path_string}:{line_number}")
            for line_number, record in _iter_records(path_string)
        )
        return _materialize_prompt_tasks(
            rows,
            max_length=max_length,
            min_loss_tokens=min_loss_tokens,
            limit=limit,
        )

    return _prepare_raw_prompts(
        path_string,
        tokenizer,
        chat_template=chat_template,
        max_length=max_length,
        is_preformatted=is_preformatted,
        train_only_last_turn=train_only_last_turn,
        cache_dir=cache_dir,
        cache_key=cache_key,
        num_proc=num_proc,
        min_loss_tokens=min_loss_tokens,
        limit=limit,
        prompt_build_num_proc=prompt_build_num_proc,
    )


def _prepare_raw_prompts(
    path: str,
    tokenizer: Any,
    *,
    chat_template: str | None,
    max_length: int,
    is_preformatted: bool,
    train_only_last_turn: bool,
    cache_dir: str | None,
    cache_key: str | None,
    num_proc: int | None,
    min_loss_tokens: int,
    limit: int | None,
    prompt_build_num_proc: int,
) -> list[PromptTaskDict]:
    with preparation_stage("load_preprocessing_dependencies"):
        try:
            from datasets import load_dataset
        except (
            ImportError
        ) as exc:  # pragma: no cover - package dependency in production
            raise ImportError(
                "preparing raw conversation prompts requires the 'datasets' package"
            ) from exc
        from .preprocessing import build_eagle3_dataset

    with preparation_stage("load_dataset", path=path) as summary:
        dataset = load_dataset("json", data_files=path, split="train")
        summary["samples"] = len(dataset)
    if limit is not None and limit < len(dataset):
        with preparation_stage("select_subset", max_prompts=limit) as summary:
            dataset = dataset.select(range(limit))
            summary["samples"] = len(dataset)

    processed_dataset = build_eagle3_dataset(
        dataset=dataset,
        tokenizer=tokenizer,
        chat_template=chat_template,
        max_length=max_length,
        num_proc=num_proc,
        cache_dir=cache_dir,
        cache_key=cache_key,
        is_preformatted=is_preformatted,
        train_only_last_turn=train_only_last_turn,
        minimum_valid_tokens=min_loss_tokens,
    )
    # Task payloads carry compact numpy arrays; restrict columns before
    # iteration to avoid materializing unused attention masks.
    processed_dataset = processed_dataset.with_format(
        "numpy", columns=["input_ids", "loss_mask"]
    )
    if prompt_build_num_proc > 1:
        return _materialize_dataset_parallel(
            processed_dataset,
            workers=prompt_build_num_proc,
            max_length=max_length,
            min_loss_tokens=min_loss_tokens,
            limit=limit,
        )
    rows = (
        (record, f"processed dataset row {index}")
        for index, record in enumerate(processed_dataset)
    )
    return _materialize_prompt_tasks(
        rows,
        max_length=max_length,
        min_loss_tokens=min_loss_tokens,
        limit=limit,
        total=len(processed_dataset),
    )


def _materialize_prompt_tasks(
    rows: Iterable[tuple[Mapping[str, Any], str]],
    *,
    max_length: int,
    min_loss_tokens: int,
    limit: int | None,
    total: int | None = None,
) -> list[PromptTaskDict]:
    with preparation_stage(
        "materialize_tasks", total=total, max_prompts=limit
    ) as summary:
        tasks = (
            _prompt_result(record, source, max_length, min_loss_tokens)
            for record, source in rows
        )
        return _collect_prompt_tasks(tasks, total=total, limit=limit, summary=summary)


def _collect_prompt_tasks(tasks, *, total, limit, summary):
    """Apply the same ordered filtering, cap and progress to either producer."""
    prompts = []
    summary.update(scanned=0, accepted=0, skipped=0)
    with preparation_rows(tasks, total=total) as progress:
        for task in progress:
            summary["scanned"] += 1
            if isinstance(task, ValueError):
                raise task
            if task is None:
                summary["skipped"] += 1
                continue
            prompts.append(task)
            summary["accepted"] = len(prompts)
            if limit is not None and len(prompts) >= limit:
                break
    return prompts


def _prompt_result(record, source, max_length, min_loss_tokens):
    try:
        return _prompt_task(
            record, source, max_length=max_length, min_loss_tokens=min_loss_tokens
        )
    except ValueError as exc:
        # Surface errors only when their row is consumed, preserving the cap
        # even when parallel workers have already processed later rows.
        return exc


def _prompt_task(record, source, *, max_length, min_loss_tokens):
    if "input_ids" not in record or "loss_mask" not in record:
        raise ValueError(f"{source} must contain both input_ids and loss_mask")

    input_ids = _normalize_integer_array(
        record["input_ids"], field="input_ids", source=source, binary=False
    )
    loss_mask = _normalize_integer_array(
        record["loss_mask"], field="loss_mask", source=source, binary=True
    )
    if len(input_ids) != len(loss_mask):
        raise ValueError(
            f"{source} has mismatched input_ids/loss_mask lengths: "
            f"{len(input_ids)} != {len(loss_mask)}"
        )
    if not len(input_ids):
        raise ValueError(f"{source} contains an empty token sequence")

    input_ids = input_ids[:max_length]
    loss_mask = loss_mask[:max_length]
    if int(loss_mask.sum()) < min_loss_tokens:
        return None

    # Compact numpy payloads: multiprocessing pickles them as raw buffers
    # (microseconds) instead of millions of boxed Python integers, and the
    # task list occupies ~10x less host memory. Consumers convert to lists
    # at the JSON boundary.
    return {"payload": {"input_ids": input_ids, "loss_mask": loss_mask}}


def _normalize_integer_array(
    value: Any,
    *,
    field: str,
    source: str,
    binary: bool,
) -> "np.ndarray":
    """Validate before narrowing; keep the common Arrow/NumPy path vectorized."""
    if isinstance(value, np.ndarray) and value.dtype.kind in "iub":
        arr = value
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr.reshape(-1)
        if arr.ndim != 1:
            raise ValueError(f"{source} field {field} must be one-dimensional")
        if not binary and arr.dtype.kind == "b":
            raise ValueError(f"{source} field {field} must be an integer, got bool")
        if binary:
            bad = (arr != 0) & (arr != 1)
            if bad.any():
                index = int(np.flatnonzero(bad)[0])
                raise ValueError(
                    f"{source} field {field}[{index}] must be 0 or 1, got "
                    f"{int(arr[index])}"
                )
    else:
        # Validate lists before NumPy can coerce mixed values (e.g. True to 1).
        arr = np.asarray(_normalize_integer_sequence(
            value, field=field, source=source, binary=binary
        ))
    if not binary and arr.size:
        bounds = np.iinfo(np.int32)
        if int(arr.min()) < bounds.min or int(arr.max()) > bounds.max:
            raise ValueError(f"{source} field {field} contains a token ID outside int32 range")
    return arr.astype(np.int8 if binary else np.int32, copy=False)


def _normalize_integer_sequence(
    value: Any,
    *,
    field: str,
    source: str,
    binary: bool,
) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{source} field {field} must be a sequence")

    sequence = list(value)
    if len(sequence) == 1 and _is_sequence(sequence[0]):
        sequence = list(sequence[0])
    if any(_is_sequence(item) for item in sequence):
        raise ValueError(f"{source} field {field} must be one-dimensional")

    normalized: list[int] = []
    for index, item in enumerate(sequence):
        is_invalid_token_id = field == "input_ids" and isinstance(item, bool)
        if not isinstance(item, Integral) or is_invalid_token_id:
            raise ValueError(
                f"{source} field {field}[{index}] must be an integer, got "
                f"{type(item).__name__}"
            )
        integer = int(item)
        if binary and integer not in (0, 1):
            raise ValueError(
                f"{source} field {field}[{index}] must be 0 or 1, got {integer}"
            )
        normalized.append(integer)
    return normalized


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _iter_records(path: str) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield objects from a JSON array or newline-delimited JSON file."""
    with open(path, encoding="utf-8") as stream:
        first_character = ""
        while True:
            character = stream.read(1)
            if not character or not character.isspace():
                first_character = character
                break
        stream.seek(0)
        if first_character == "[":
            try:
                records = json.load(stream)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON array in {path!r}") from exc
            if not isinstance(records, list):
                raise ValueError(f"JSON data in {path!r} must be an array of objects")
            for index, record in enumerate(records, start=1):
                if not isinstance(record, dict):
                    raise ValueError(
                        f"JSON record {index} in {path!r} must be an object"
                    )
                yield index, record
            return

        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {path!r} at line {line_number}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"JSON record in {path!r} at line {line_number} must be an object"
                )
            yield line_number, record


def _validate_options(
    *,
    max_length: int,
    min_loss_tokens: int,
    max_prompts: int | None,
    cache_dir: str | None,
    cache_key: str | None,
) -> None:
    if (
        not isinstance(max_length, int)
        or isinstance(max_length, bool)
        or max_length < 1
    ):
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")
    if (
        not isinstance(min_loss_tokens, int)
        or isinstance(min_loss_tokens, bool)
        or min_loss_tokens < 0
    ):
        raise ValueError(
            f"min_loss_tokens must be a non-negative integer, got {min_loss_tokens!r}"
        )
    if max_prompts is not None and (
        not isinstance(max_prompts, int)
        or isinstance(max_prompts, bool)
        or max_prompts < 0
    ):
        raise ValueError(
            f"max_prompts must be a non-negative integer or None, got {max_prompts!r}"
        )
    if (cache_dir is None) != (cache_key is None):
        raise ValueError("cache_dir and cache_key must be provided together")


# Each spawned worker opens its own view of the Arrow-backed dataset. Only
# bounded batches of tasks cross IPC; the parent never sends token lists.
_TASK_DATASET = None


def _init_task_worker(dataset):
    global _TASK_DATASET
    # Keep the logical Arrow view, including filter/select indices and format.
    _TASK_DATASET = dataset


def _build_task_batch(bounds, max_length, min_loss_tokens):
    start, stop = bounds
    batch = _TASK_DATASET[start:stop]
    return [
        _prompt_result(
            {key: values[offset] for key, values in batch.items()},
            f"processed dataset row {start + offset}",
            max_length,
            min_loss_tokens,
        )
        for offset in range(stop - start)
    ]


def _materialize_dataset_parallel(
    dataset, *, workers, max_length, min_loss_tokens, limit
):
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    total = len(dataset)
    if not total:
        return []
    batch_size = 64
    workers = min(workers, (total + batch_size - 1) // batch_size)
    with preparation_stage(
        "materialize_tasks", total=total, workers=workers
    ) as summary:
        # Spawn avoids inheriting tokenizer threads or an initialized CUDA runtime.
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=_init_task_worker,
            initargs=(dataset,),
        ) as pool:
            bounds = iter(
                (i, min(i + batch_size, total)) for i in range(0, total, batch_size)
            )
            pending = deque()

            def submit_next():
                bound = next(bounds, None)
                if bound is not None:
                    pending.append(
                        pool.submit(
                            _build_task_batch, bound, max_length, min_loss_tokens
                        )
                    )

            for _ in range(2 * workers):
                submit_next()

            def ordered_tasks():
                while pending:
                    batch = pending.popleft().result()
                    yield from batch
                    submit_next()

            try:
                return _collect_prompt_tasks(
                    ordered_tasks(), total=total, limit=limit, summary=summary
                )
            finally:
                for future in pending:
                    future.cancel()


__all__ = ["PromptTaskDict", "prepare_prompt_tasks"]
