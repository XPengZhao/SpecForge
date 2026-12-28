"""Freeze tokenized assistant-turn prefixes for a DSpark SWE-bench sweep."""

import argparse
import hashlib
import json
import os
import random
import tempfile
from array import array
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from importlib.metadata import version
from bisect import bisect_left
from pathlib import Path


def histories(row):
    messages = row.get("messages") or row.get("conversations")
    if not isinstance(messages, list) or not messages:
        raise ValueError("expected a nonempty messages or conversations array")
    history = []
    tools = row.get("tools")
    for turn, message in enumerate(messages):
        role = message.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"unsupported role {role!r}")
        if role == "assistant":
            if history and history[-1]["role"] in ("user", "tool"):
                yield turn, history, tools
            # OpenAI stores function arguments as JSON strings; Qwen expects objects.
            for call in message.get("tool_calls") or []:
                function = call["function"]
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = json.loads(function["arguments"])
        history.append(message)


def render(tokenizer, history, tools, tokenize):
    return tokenizer.apply_chat_template(
        history, tools=tools, tokenize=tokenize, add_generation_prompt=True,
        enable_thinking=False, return_dict=False,
    )


def prefixes(row, tokenizer):
    for turn, history, tools in histories(row):
        yield turn, render(tokenizer, history, tools, True)


def tokenizer_settings(tokenizer, cache_dir):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return False, None
    state = backend.to_str()
    config = json.loads(state)
    # Qwen's isolated special token is a hard BPE boundary. Other tokenizers
    # (e.g. those adding a leading space per encode) need whole-prompt encoding.
    marker = "<|im_end|>"
    split = (
        type(tokenizer).__name__ in ("Qwen2TokenizerFast", "Qwen2Tokenizer", "Qwen3Tokenizer")
        and config["model"]["type"] == "BPE"
        and not getattr(tokenizer, "split_special_tokens", False)
        and not getattr(tokenizer, "add_prefix_space", False)
        and any(t["content"] == marker and t["special"] and not any(
            t[k] for k in ("normalized", "single_word", "lstrip", "rstrip")
        ) for t in config["added_tokens"])
        and not any(marker in t["content"] and t["content"] != marker for t in config["added_tokens"])
    )
    if not cache_dir:
        return split, None
    key = json.dumps(["v1", type(tokenizer).__name__, state, tokenizer.chat_template,
                      tokenizer.special_tokens_map, split, version("transformers"),
                      version("tokenizers"), version("jinja2")], sort_keys=True)
    directory = Path(cache_dir) / hashlib.sha256(key.encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    return split, directory


def encode_row(row, tokenizer, split):
    # Re-render each history: Qwen may change earlier reasoning/tool turns.
    # Store each distinct fragment once, including in the worker IPC payload.
    blocks, turns, indices = [], [], {}
    marker = "<|im_end|>"
    for turn, history, tools in histories(row):
        if not split:
            turns.append((turn, [len(blocks)]))
            blocks.append(render(tokenizer, history, tools, True))
            continue
        text = render(tokenizer, history, tools, False)
        parts = text.split(marker)
        refs = []
        for i, part in enumerate(parts):
            if i < len(parts) - 1:
                part += marker
            if not part:
                continue
            if part not in indices:
                indices[part] = len(blocks)
                blocks.append(tokenizer.encode(part, add_special_tokens=False))
            refs.append(indices[part])
        turns.append((turn, refs))
    return row.get("instance_id"), blocks, turns


def init_worker(tokenizer, split, directory):
    global _worker
    _worker = tokenizer, split, directory


def process_row(raw, settings=None):
    tokenizer, split, directory = settings or _worker
    if directory:
        path = directory / (hashlib.sha256(raw).hexdigest() + ".json")
        if path.exists():
            return json.loads(path.read_bytes()), True
    result = encode_row(json.loads(raw), tokenizer, split)
    if directory:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp.write(json.dumps(result, separators=(",", ":")).encode())
        os.replace(tmp.name, path)
    return result, False


def rows(args, tokenizer):
    from tqdm import tqdm

    workers = getattr(args, "workers", 1)
    settings = (tokenizer, *tokenizer_settings(tokenizer, getattr(args, "cache_dir", None)))
    with ExitStack() as stack:
        stream = stack.enter_context(args.source.open("rb"))
        total = sum(bool(raw.strip()) for raw in stream)
        stream.seek(0)
        workers = min(workers, max(1, total))
        print(f"SWE-bench: workers={workers}, incremental={settings[1]}, cache={settings[2]}", flush=True)
        pool = None
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=workers, initializer=init_worker, initargs=settings))
        progress = stack.enter_context(tqdm(total=total, desc="SWE-bench", unit="traj", mininterval=1))
        # Bound queued data, but consume in source order for deterministic sampling.
        source = ((i, raw) for i, raw in enumerate(stream, 1) if raw.strip())
        pending = deque()
        hits = 0
        while True:
            while len(pending) < 2 * workers:
                item = next(source, None)
                if item is None:
                    break
                line, raw = item
                pending.append((line, pool.submit(process_row, raw) if pool else raw))
            if not pending:
                break
            line, job = pending.popleft()
            try:
                result, hit = job.result() if pool else process_row(job, settings)
            except Exception as exc:
                raise ValueError(f"{args.source}:{line}: {exc}") from exc
            hits += hit
            yield line, result
            progress.set_postfix(cached=hits, refresh=False)
            progress.update()
        print(f"Cache hits: {hits}/{total}", flush=True)


def prepare(args, tokenizer):
    limit = args.max_model_len - args.max_tokens
    bounds = sorted({min(n, limit) for n in args.bounds})
    samples = [[] for _ in bounds]
    counts = [0] * len(bounds)
    rng = random.Random(args.seed)
    seen = set()
    overflow = 0
    stats_only = getattr(args, "stats_only", False)
    for line, (instance_id, blocks, turns) in rows(args, tokenizer):
        packed = [array("I", ids).tobytes() for ids in blocks]
        for turn, refs in turns:
            length = sum(len(blocks[i]) for i in refs)
            bucket = bisect_left(bounds, length)
            if bucket == len(bounds):
                overflow += 1
                continue
            data = b"".join(packed[i] for i in refs)
            digest = hashlib.sha256(data).digest()
            if digest in seen:
                continue
            seen.add(digest)
            counts[bucket] += 1
            if stats_only:
                continue
            sample = samples[bucket]
            slot = len(sample) if len(sample) < args.size else rng.randrange(counts[bucket])
            if slot >= args.size:
                continue
            task = dict(task_id=f"swe-{line}-{turn}", instance_id=instance_id,
                        source_line=line, turn=turn, prompt_sha256=None, prompt=data)
            if slot == len(sample):
                sample.append(task)
            else:
                sample[slot] = task

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for low, high, sample, count in zip([0] + bounds, bounds, samples, counts):
        name = f"swebench-{low + 1}-{high}"
        if stats_only:
            print(f"{name}: {count} unique prefixes", flush=True)
            manifest.append(dict(name=name, min_prompt_tokens=low + 1, max_prompt_tokens=high, eligible=count))
            continue
        print(f"{name}: selected {len(sample)}/{count} unique prefixes", flush=True)
        if not sample:
            continue
        path = args.output / f"{name}.jsonl"
        with path.open("x") as stream:
            for task in sorted(sample, key=lambda t: (t["source_line"], t["turn"])):
                # Keep the original public JSON hash and field order.
                task["prompt"] = array("I", task["prompt"]).tolist()
                task["prompt_sha256"] = hashlib.sha256(json.dumps(task["prompt"]).encode()).hexdigest()
                stream.write(json.dumps(task) + "\n")
        manifest.append(dict(name=name, min_prompt_tokens=low + 1, max_prompt_tokens=high,
                             num_prompts=len(sample), eligible=count))
    print(f"Skipped {overflow} over-length prefixes (maximum {bounds[-1]} tokens)")
    if stats_only:
        (args.output / "swebench-stats.json").write_text(json.dumps(manifest, indent=2))
        return manifest
    if not manifest:
        raise ValueError("No eligible SWE-bench assistant turns within the context budget")
    (args.output / "swebench.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("target")
    parser.add_argument("--bounds", type=int, nargs="+", required=True)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/specforge/swebench")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--stats-only", action="store_true", help="Only count unique prefixes per bucket")
    args = parser.parse_args()
    if args.workers < 1 or args.size < 1 or min(args.bounds) < 1 or args.max_model_len <= args.max_tokens:
        parser.error("Expected positive workers, sample size, bounds and prompt budget")
    if args.no_cache:
        args.cache_dir = None
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    prepare(args, AutoTokenizer.from_pretrained(args.target))
