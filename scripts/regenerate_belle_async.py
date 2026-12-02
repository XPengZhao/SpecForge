"""Regenerate every assistant turn with bounded asynchronous DP workers."""
import argparse
import asyncio
import hashlib
import json
import time
from datetime import timedelta
from pathlib import Path

import aiohttp

from regenerate_train_data import normalize_regen_input, validate_regen_input


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="qwen3-4b")
    p.add_argument("--dp", type=int, default=8)
    p.add_argument("--per-rank", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=4096)
    a = p.parse_args()
    if min(a.dp, a.per_rank, a.max_tokens) < 1:
        p.error("DP, concurrency and max-tokens must be positive")
    return a


async def regenerate(session, args, row, rank):
    history = []
    for message in row["conversations"]:
        if message["role"] == "assistant":
            continue
        history.append(message)
        if message["role"] != "user":
            continue
        payload = dict(model=args.model, messages=history, temperature=1,
                       top_p=1, top_k=-1, max_tokens=args.max_tokens,
                       chat_template_kwargs={"enable_thinking": False})
        for attempt in range(3):
            try:
                async with session.post(
                    args.url.rstrip("/") + "/v1/chat/completions",
                    json=payload, headers={"X-data-parallel-rank": str(rank)},
                ) as response:
                    text = await response.text()
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status}: {text[:500]}")
                    result = json.loads(text)
                choice = result["choices"][0]
                content = choice["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Empty assistant response")
                if choice.get("finish_reason") != "stop":
                    raise ValueError(f"Incomplete response: {choice.get('finish_reason')}")
                break
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, RuntimeError):
                if attempt == 2:
                    raise
                await asyncio.sleep(2 ** attempt)
        history.append(dict(role="assistant", content=content))
    return {**row, "conversations": history}


async def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total = 0
    print("Checking input fingerprint...", flush=True)
    with args.data.open("rb") as source:
        for raw in source:
            digest.update(raw)
            total += bool(raw.strip())
    manifest = dict(input_sha256=digest.hexdigest(), model=args.model,
                    max_tokens=args.max_tokens, temperature=1, top_p=1,
                    top_k=-1, enable_thinking=False, policy="regenerate_all_turns_v1")
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Input or generation settings changed; use a fresh output directory")
    else:
        if (args.out / "train.jsonl").exists():
            raise ValueError("Existing train.jsonl has no manifest")
        manifest_path.write_text(json.dumps(manifest, indent=2))
    output = args.out / "train.jsonl"
    completed = set()
    if output.exists():
        with output.open("rb+") as stream:
            while True:
                offset = stream.tell()
                raw = stream.readline()
                if not raw:
                    break
                try:
                    record = json.loads(raw)
                except ValueError:
                    if stream.read(1):
                        raise ValueError("Corrupt output before end of file")
                    stream.truncate(offset)
                    break
                line = record["source_line_number"]
                if line in completed:
                    raise ValueError(f"Duplicate completed source line {line}")
                completed.add(line)
                if not raw.endswith(b"\n"):
                    stream.write(b"\n")
    queue = asyncio.Queue(maxsize=args.dp * args.per_rank)
    successes = errors = 0
    started = time.monotonic()

    async def produce():
        with args.data.open() as source:
            for line, raw in enumerate(source, 1):
                if raw.strip() and line not in completed:
                    await queue.put((line, raw))
        for _ in range(args.dp * args.per_rank):
            await queue.put(None)

    with output.open("a") as good, (args.out / "errors.jsonl").open("a") as bad:
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=args.dp * args.per_rank),
            timeout=aiohttp.ClientTimeout(total=1800),
        ) as session:
            async def worker(rank):
                nonlocal successes, errors
                while True:
                    item = await queue.get()
                    if item is None:
                        return
                    line, raw = item
                    try:
                        row = normalize_regen_input(json.loads(raw))
                        reason = validate_regen_input(row)
                        if reason:
                            raise ValueError(reason)
                        result = await regenerate(session, args, row, rank)
                        result["source_line_number"] = line
                    except Exception as exc:
                        bad.write(json.dumps(dict(source_line_number=line, error=str(exc))) + "\n")
                        bad.flush()
                        errors += 1
                    else:
                        good.write(json.dumps(result, ensure_ascii=False) + "\n")
                        good.flush()
                        successes += 1

            async def progress():
                while True:
                    done = len(completed) + successes
                    processed = successes + errors
                    elapsed = max(time.monotonic() - started, 1)
                    remaining = max(total - len(completed) - processed, 0)
                    eta = "estimating"
                    if remaining == 0:
                        eta = "0:00:00"
                    elif processed:
                        eta = str(timedelta(seconds=round(remaining * elapsed / processed)))
                    print(f"Success {done:,}/{total:,}; errors {errors:,}; "
                          f"{successes/elapsed:.2f} conversations/s; "
                          f"remaining {remaining:,}; ETA {eta}",
                          flush=True)
                    await asyncio.sleep(30)

            reporter = asyncio.create_task(progress())
            jobs = [asyncio.create_task(produce())]
            jobs += [asyncio.create_task(worker(rank)) for rank in range(args.dp)
                     for _ in range(args.per_rank)]
            try:
                await asyncio.gather(*jobs)
            finally:
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
                reporter.cancel()
                await asyncio.gather(reporter, return_exceptions=True)
    print(f"Completed {len(completed)+successes:,}/{total:,}; failed {errors:,}", flush=True)
    if errors:
        raise RuntimeError("Some conversations failed; rerun to retry unfinished rows")


if __name__ == "__main__":
    asyncio.run(run(options()))
