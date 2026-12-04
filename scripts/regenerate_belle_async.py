"""Regenerate every assistant turn with bounded asynchronous DP workers."""
import argparse
import asyncio
import hashlib
import json
import time
from contextlib import ExitStack
from datetime import timedelta
import math
import os
import tempfile
from pathlib import Path

import aiohttp

if __package__:
    from .regenerate_train_data import normalize_regen_input, validate_regen_input
else:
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
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--first-round", type=int,
                   help="Write numbered round directories, starting with this round")
    a = p.parse_args()
    if min(a.dp, a.per_rank, a.max_tokens, a.rounds) < 1:
        p.error("DP, concurrency and max-tokens must be positive")
    if a.first_round is not None and a.first_round < 1:
        p.error("first-round must be positive")
    return a


async def stream_completion(response, ready):
    pieces = []
    finish = None
    async for raw in response.content:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        if chunk.get("error"):
            raise RuntimeError(f"Stream error: {chunk['error']}")
        for choice in chunk.get("choices", []):
            content = choice.get("delta", {}).get("content")
            if content:
                pieces.append(content)
                # The first generated token establishes that prefill finished.
                ready.set()
            finish = choice.get("finish_reason") or finish
    return {"choices": [{"message": {"content": "".join(pieces)},
                         "finish_reason": finish}]}


async def regenerate(session, args, row, rank, ready=None):
    history = []
    first_response = True
    for message in row["conversations"]:
        if message["role"] == "assistant":
            continue
        history.append(message)
        if message["role"] != "user":
            continue
        payload = dict(model=args.model, messages=history, temperature=1,
                       top_p=1, top_k=-1, max_tokens=args.max_tokens,
                       chat_template_kwargs={"enable_thinking": False})
        streaming = ready is not None and first_response
        if streaming:
            payload["stream"] = True
        for attempt in range(3):
            try:
                async with session.post(
                    args.url.rstrip("/") + "/v1/chat/completions",
                    json=payload, headers={"X-data-parallel-rank": str(rank)},
                ) as response:
                    if response.status != 200:
                        text = await response.text()
                        raise RuntimeError(f"HTTP {response.status}: {text[:500]}")
                    if streaming:
                        result = await stream_completion(response, ready)
                    else:
                        result = await response.json()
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
        first_response = False
    return {**row, "conversations": history}


def prepare_output(directory, manifest):
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    output = directory / "train.jsonl"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f"Input or generation settings changed: {manifest_path}")
    else:
        if output.exists():
            raise ValueError(f"Existing output has no manifest: {output}")
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as temp:
            json.dump(manifest, temp, indent=2)
        os.replace(temp.name, manifest_path)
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
    return output, completed


async def run(args):
    rounds = getattr(args, "rounds", 1)
    first = getattr(args, "first_round", None)
    numbered = rounds > 1 or first is not None
    directories = ([args.out / f"round-{i:02d}"
                    for i in range(first or 1, (first or 1) + rounds)]
                   if numbered else [args.out])
    digest = hashlib.sha256()
    selected_lines = set()
    print("Checking input fingerprint...", flush=True)
    with args.data.open("rb") as source:
        for line, raw in enumerate(source, 1):
            digest.update(raw)
            if raw.strip():
                selected_lines.add(line)
    manifest = dict(input_sha256=digest.hexdigest(), model=args.model,
                    max_tokens=args.max_tokens, temperature=1, top_p=1,
                    top_k=-1, enable_thinking=False, policy="regenerate_all_turns_v1")
    outputs, completed = [], []
    for directory in directories:
        output, done = prepare_output(directory, manifest)
        if not done.issubset(selected_lines):
            raise ValueError(f"Unexpected completed source lines in {output}")
        outputs.append(output)
        completed.append(done)
    resumed = sum(len(done) for done in completed)
    total = len(selected_lines) * rounds
    # A group holds all unfinished trajectories of one source conversation.
    # Fixed rank workers bind that whole group to one DP replica. Semaphores
    # cap active trajectories even when per-rank capacity is not a multiple
    # of the number of rounds.
    groups_per_rank = math.ceil(args.per_rank / rounds)
    worker_count = args.dp * groups_per_rank
    queue = asyncio.Queue(maxsize=worker_count)
    successes = errors = 0
    started = time.monotonic()

    async def produce():
        with args.data.open() as source:
            for line, raw in enumerate(source, 1):
                if raw.strip():
                    missing = [i for i, done in enumerate(completed) if line not in done]
                    if missing:
                        await queue.put((line, raw, missing))
        for _ in range(worker_count):
            await queue.put(None)

    with ExitStack() as stack:
        good = [stack.enter_context(p.open("a", encoding="utf-8")) for p in outputs]
        bad = [stack.enter_context((p / "errors.jsonl").open("a", encoding="utf-8"))
               for p in directories]
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=args.dp * args.per_rank),
            timeout=aiohttp.ClientTimeout(total=1800),
        ) as session:
            slots = [asyncio.Semaphore(args.per_rank) for _ in range(args.dp)]

            def record_error(index, line, exc):
                nonlocal errors
                bad[index].write(json.dumps(dict(source_line_number=line, error=str(exc))) + "\n")
                bad[index].flush()
                errors += 1

            async def trajectory(row, line, index, rank, ready, leader):
                nonlocal successes
                if not leader:
                    await ready.wait()
                try:
                    async with slots[rank]:
                        try:
                            result = await regenerate(session, args, row, rank,
                                                      ready=ready if leader else None)
                            result["source_line_number"] = line
                        except Exception as exc:
                            record_error(index, line, exc)
                        else:
                            good[index].write(json.dumps(result, ensure_ascii=False) + "\n")
                            good[index].flush()
                            successes += 1
                finally:
                    # A failed leader must not strand the other trajectories.
                    if leader:
                        ready.set()

            async def worker(rank):
                while True:
                    item = await queue.get()
                    if item is None:
                        return
                    line, raw, missing = item
                    try:
                        row = normalize_regen_input(json.loads(raw))
                        reason = validate_regen_input(row)
                        if reason:
                            raise ValueError(reason)
                    except Exception as exc:
                        for index in missing:
                            record_error(index, line, exc)
                        continue
                    ready = asyncio.Event()
                    children = [asyncio.create_task(trajectory(
                        row, line, index, rank, ready, index == missing[0]
                    )) for index in missing]
                    try:
                        await asyncio.gather(*children)
                    finally:
                        for child in children:
                            child.cancel()
                        await asyncio.gather(*children, return_exceptions=True)

            async def progress():
                while True:
                    processed = successes + errors
                    elapsed = max(time.monotonic() - started, 1)
                    remaining = max(total - resumed - processed, 0)
                    eta = "estimating"
                    if remaining == 0:
                        eta = "0:00:00"
                    elif processed:
                        eta = str(timedelta(seconds=round(remaining * elapsed / processed)))
                    print(f"Success {resumed + successes:,}/{total:,}; errors {errors:,}; "
                          f"{successes/elapsed:.2f} trajectories/s; "
                          f"remaining {remaining:,}; ETA {eta}", flush=True)
                    await asyncio.sleep(30)

            reporter = asyncio.create_task(progress())
            jobs = [asyncio.create_task(produce())]
            jobs += [asyncio.create_task(worker(rank)) for rank in range(args.dp)
                     for _ in range(groups_per_rank)]
            try:
                await asyncio.gather(*jobs)
            finally:
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
                reporter.cancel()
                await asyncio.gather(reporter, return_exceptions=True)
    print(f"Completed {resumed+successes:,}/{total:,}; failed {errors:,}", flush=True)
    if errors:
        raise RuntimeError("Some conversations failed; rerun to retry unfinished rows")


if __name__ == "__main__":
    asyncio.run(run(options()))
