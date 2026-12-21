"""Freeze tokenized assistant-turn prefixes for a DSpark SWE-bench sweep."""

import argparse
import hashlib
import json
import random
from bisect import bisect_left
from pathlib import Path


def prefixes(row, tokenizer):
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
                ids = tokenizer.apply_chat_template(
                    history, tools=tools, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_dict=False,
                )
                yield turn, ids
            # OpenAI stores function arguments as JSON strings; Qwen expects objects.
            for call in message.get("tool_calls") or []:
                function = call["function"]
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = json.loads(function["arguments"])
        history.append(message)


def prepare(args, tokenizer):
    limit = args.max_model_len - args.max_tokens
    bounds = sorted({min(n, limit) for n in args.bounds})
    samples = [[] for _ in bounds]
    counts = [0] * len(bounds)
    rng = random.Random(args.seed)
    seen = set()
    overflow = 0
    with args.source.open() as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
                for turn, ids in prefixes(row, tokenizer):
                    bucket = bisect_left(bounds, len(ids))
                    if bucket == len(bounds):
                        overflow += 1
                        continue
                    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    counts[bucket] += 1
                    sample = samples[bucket]
                    slot = len(sample) if len(sample) < args.size else rng.randrange(counts[bucket])
                    if slot >= args.size:
                        continue
                    task = dict(task_id=f"swe-{line}-{turn}", instance_id=row.get("instance_id"),
                                source_line=line, turn=turn, prompt_sha256=digest, prompt=ids)
                    if slot == len(sample):
                        sample.append(task)
                    else:
                        sample[slot] = task
            except Exception as exc:
                raise ValueError(f"{args.source}:{line}: {exc}") from exc

    manifest = []
    for low, high, sample, count in zip([0] + bounds, bounds, samples, counts):
        name = f"swebench-{low + 1}-{high}"
        print(f"{name}: selected {len(sample)}/{count} unique prefixes", flush=True)
        if not sample:
            continue
        path = args.output / f"{name}.jsonl"
        with path.open("x") as stream:
            for task in sorted(sample, key=lambda t: (t["source_line"], t["turn"])):
                stream.write(json.dumps(task) + "\n")
        manifest.append(dict(name=name, min_prompt_tokens=low + 1, max_prompt_tokens=high,
                             num_prompts=len(sample), eligible=count))
    print(f"Skipped {overflow} over-length prefixes (maximum {bounds[-1]} tokens)")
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
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    prepare(args, AutoTokenizer.from_pretrained(args.target))
