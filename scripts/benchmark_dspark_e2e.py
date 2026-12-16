"""Closed-loop streaming benchmark for Qwen3 AR, DSpark and DSpark-Engram."""

import argparse
import asyncio
import csv
import json
import os
import random
import time
from contextlib import suppress
from pathlib import Path
from statistics import median

import aiohttp
import numpy as np

if __package__:
    from . import eval_humaneval_vllm as humaneval
    from . import eval_math500_vllm as math500
    from .eval_regen_vllm import extract_prompt
    from .sweep_dspark_checkpoints import DATASETS, DRAFT_TOKENS, MODES, serving
else:
    import eval_humaneval_vllm as humaneval
    import eval_math500_vllm as math500
    from eval_regen_vllm import extract_prompt
    from sweep_dspark_checkpoints import DATASETS, DRAFT_TOKENS, MODES, serving


def conversation(name, row):
    followup = None
    if name in ("regen", "belle"):
        return extract_prompt(row), None
    if name.startswith("mtbench"):
        text, followup = row["turns"]
        if not isinstance(followup, str) or not followup.strip():
            raise ValueError("Empty second turn")
    elif name == "gsm8k":
        text = f"Question: {row['question']}\nAnswer:"
    elif name in ("aime", "math500"):
        text = (
            row["Problem" if name == "aime" else "problem"] + "\n" + math500.INSTRUCTION
        )
    elif name == "humaneval":
        text = humaneval.INSTRUCTION + "\n```python\n" + row["prompt"].strip() + "\n```"
    else:
        text = row["prompt"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty user message")
    return [{"role": "user", "content": text}], followup


def load_data(args, name):
    path = args.data_dir / ("gsm8k/test.jsonl" if name == "gsm8k" else name + ".jsonl")
    if name == "belle" and args.belle_path:
        path = args.belle_path
    # Reservoir sampling bounds memory for large local conversation files.
    rng = random.Random(args.seed)
    items = []
    eligible = skipped = 0
    with path.open() as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = conversation(name, json.loads(line))
            except (TypeError, ValueError, KeyError) as exc:
                if name != "regen":
                    raise ValueError(f"Invalid {name} sample at {path}:{i}") from exc
                skipped += 1
                continue
            eligible += 1
            if not args.sessions or eligible <= args.sessions:
                items.append(item)
            else:
                j = rng.randrange(eligible)
                if j < args.sessions:
                    items[j] = item
    if not items:
        raise ValueError(f"No usable samples in {path}")
    rng.shuffle(items)
    count = args.sessions or len(items)
    print(f"{name}: {eligible} valid, {skipped} skipped, {count} sessions per run")
    if count < args.concurrency:
        raise ValueError(f"Use --sessions >= {args.concurrency} to reach concurrency")
    return [items[i % len(items)] for i in range(count)]


class SteadyWindow:
    """Snapshot the shared SSE token counter at two session completions."""

    def __init__(self, sessions, concurrency):
        if sessions < 2 * concurrency:
            raise ValueError("Steady TPS requires at least 2 sessions per worker")
        self.start_at = concurrency
        # After N-C replacements, the next completion leaves a worker idle.
        self.stop_at = sessions - concurrency + 1
        self.completed = self.tokens = 0

    def session_done(self):
        self.completed += 1
        if self.completed == self.start_at:
            self.start = time.perf_counter()
            self.initial = self.tokens
        elif self.completed == self.stop_at:
            self.seconds = time.perf_counter() - self.start
            self.count = self.tokens - self.initial

    def metrics(self):
        if self.seconds <= 0 or self.count <= 0:
            raise ValueError("Empty steady window. Increase --sessions.")
        return dict(
            steady_seconds=self.seconds,
            steady_output_tokens=self.count,
            steady_output_tps=self.count / self.seconds,
        )


async def request(session, args, messages, seed, speculative, window=None):
    payload = dict(
        model="qwen3-4b",
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
        chat_template_kwargs={"enable_thinking": False},
        temperature=float(MODES[args.mode][0]),
        top_p=1.0,
        top_k=-1,
        min_p=0,
        seed=seed,
        max_tokens=args.max_tokens,
        ignore_eos=args.ignore_eos,
    )
    if window is not None:
        payload["stream_options"]["continuous_usage_stats"] = True
    received = 0
    start = time.perf_counter()
    chunks, times = [], []
    usage = spec = finish = None
    async with session.post("/v1/chat/completions", json=payload) as response:
        if response.status != 200:
            raise RuntimeError(
                f"HTTP {response.status}: {(await response.text())[:500]}"
            )
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            if "error" in event:
                raise RuntimeError(event["error"])
            if window is not None and event.get("choices"):
                cumulative = (event.get("usage") or {}).get("completion_tokens")
                if cumulative is None or cumulative < received:
                    raise RuntimeError("Missing or invalid continuous_usage_stats")
                window.tokens += cumulative - received
                received = cumulative
            if event.get("usage"):
                usage = event["usage"]
                spec = (event.get("metrics") or {}).get("speculative_decoding")
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                content = choice["delta"].get("content")
                if content:
                    times.append((time.perf_counter() - start) * 1000)
                    chunks.append(content)
        else:
            raise RuntimeError("Truncated SSE response")
    elapsed = (time.perf_counter() - start) * 1000
    if not usage or not times or finish not in ("stop", "length"):
        raise RuntimeError(
            f"Missing usage, empty output or invalid finish reason: {finish}"
        )
    tokens = usage["completion_tokens"]
    if window is not None and received != tokens:
        raise RuntimeError("Streaming token count differs from final usage")
    if tokens < 1:
        raise ValueError("Invalid completion token count")
    row = dict(
        prompt_tokens=usage["prompt_tokens"],
        tokens=tokens,
        finish=finish,
        ttft=times[0],
        e2el=elapsed,
        itl=[b - a for a, b in zip(times, times[1:])],
        tpot=(elapsed - times[0]) / (tokens - 1) if tokens > 1 else None,
    )
    if speculative:
        if spec is None:
            raise RuntimeError(
                "Missing per-request speculative metrics. Check vLLM version."
            )
        steps, accepted = spec["num_spec_steps"], spec["num_accepted_draft_tokens"]
        if not 0 <= accepted <= steps * DRAFT_TOKENS:
            raise ValueError("Invalid speculative counters")
        row.update(steps=steps, accepted=accepted)
    return "".join(chunks), row


async def batch(session, args, tasks, concurrency, speculative, seed, window=None):
    pending = iter(enumerate(tasks))
    rows = []

    async def worker():
        for i, (messages, followup) in pending:
            history = list(messages)
            for turn in range(1, 3 if followup else 2):
                text, row = await request(
                    session, args, history, seed + 2 * i + turn - 1, speculative, window
                )
                rows.append(dict(index=i, turn=turn, **row))
                if turn == 1 and followup:
                    history.extend(
                        [
                            dict(role="assistant", content=text),
                            dict(role="user", content=followup),
                        ]
                    )

            if window is not None:
                window.session_done()

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return rows, time.perf_counter() - start


def summarize(rows, seconds):
    tokens = sum(r["tokens"] for r in rows)
    result = dict(
        requests=len(rows),
        seconds=seconds,
        output_tokens=tokens,
        input_tokens=sum(r["prompt_tokens"] for r in rows),
        length_fraction=sum(r["finish"] == "length" for r in rows) / len(rows),
        output_tps=tokens / seconds,
        request_tps=len(rows) / seconds,
    )
    if "steps" in rows[0]:
        steps = sum(r["steps"] for r in rows)
        result["mal"] = 1 + sum(r["accepted"] for r in rows) / steps if steps else None
    for key in ("ttft", "tpot", "e2el", "itl"):
        values = (
            [x for r in rows for x in r[key]]
            if key == "itl"
            else [r[key] for r in rows if r[key] is not None]
        )
        result[f"mean_{key}_ms"] = float(np.mean(values)) if values else None
        for p in (50, 95, 99):
            result[f"p{p}_{key}_ms"] = (
                float(np.percentile(values, p)) if values else None
            )
    return result


def remaining_runs(args, variant):
    path = args.output / "runs.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["variant"] != variant:
                continue
            key = row["dataset"], row["concurrency"], row["repeat"]
            if key in done:
                raise ValueError(f"Duplicate result for {variant} {key}")
            done.add(key)
    return {
        (name, c, r)
        for name in args.datasets
        for c in args.concurrencies
        for r in range(1, args.repeats + 1)
    } - done


async def measure(args, data, variant, memory, pending):
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(
        f"http://127.0.0.1:{args.port}",
        timeout=timeout,
        # Retire idle sockets before vLLM's default five-second idle timeout.
        connector=aiohttp.TCPConnector(limit=args.concurrency, keepalive_timeout=1),
    ) as session:
        for name, tasks in data.items():
            for c in args.concurrencies:
                repeats = sorted(r for n, k, r in pending if (n, k) == (name, c))
                if not repeats:
                    continue
                prefix = args.output / variant / f"{name}-c{c}"
                print(f"{variant} {name} concurrency={c} warming up", flush=True)
                warm = [tasks[i % len(tasks)] for i in range(args.warmup or c)]
                await batch(
                    session, args, warm, c, variant != "ar", args.seed + 10000000
                )
                for number in repeats:
                    repeat = number - 1
                    print(
                        f"{variant} {name} C={c} starting {number}/{args.repeats}",
                        flush=True,
                    )
                    samples = []

                    async def monitor():
                        while memory:
                            samples.append(memory())
                            await asyncio.sleep(0.2)

                    window = SteadyWindow(len(tasks), c) if args.steady_state else None
                    sampler = asyncio.create_task(monitor())
                    try:
                        rows, seconds = await batch(
                            session,
                            args,
                            tasks,
                            c,
                            variant != "ar",
                            args.seed + repeat * 2 * len(tasks),
                            window,
                        )
                    finally:
                        sampler.cancel()
                        with suppress(asyncio.CancelledError):
                            await sampler
                    result = dict(
                        dataset=name,
                        concurrency=c,
                        variant=variant,
                        repeat=repeat + 1,
                        **summarize(rows, seconds),
                    )
                    if samples:
                        result["peak_gpu_mib"] = max(samples)
                    if window is not None:
                        result.update(window.metrics())
                        print(
                            f"  Steady {result['steady_output_tps']:.2f} tok/s "
                            f"({window.count} tokens in {window.seconds:.2f} s)"
                        )
                    with Path(f"{prefix}-r{repeat + 1}.jsonl").open("w") as out:
                        for row in rows:
                            out.write(json.dumps(row) + "\n")
                    with (args.output / "runs.jsonl").open("a") as out:
                        out.write(json.dumps(result) + "\n")
                    print(
                        f"  {repeat + 1}/{args.repeats}  {result['output_tps']:.2f} tok/s  "
                        f"TPOT {result['mean_tpot_ms']} ms  MAL {result.get('mal')}",
                        flush=True,
                    )


def report(root):
    groups = {}
    for line in (root / "runs.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = (row.pop("dataset"), row.pop("concurrency"), row.pop("variant"))
        row.pop("repeat")
        groups.setdefault(key, []).append(row)
    table = {}
    for (name, c, variant), rows in groups.items():
        point = dict(dataset=name, concurrency=c, variant=variant, repeats=len(rows))
        for field in rows[0]:
            values = [r[field] for r in rows]
            point[field] = median(values) if None not in values else None
        table[name, c, variant] = point
    for (name, c, variant), point in table.items():
        for ref in ("ar", "markov"):
            base = table.get((name, c, ref))
            if base and base["repeats"] == point["repeats"]:
                point[f"vs_{ref}_pct"] = 100 * (
                    point["output_tps"] / base["output_tps"] - 1
                )
                if "steady_output_tps" in point and "steady_output_tps" in base:
                    point[f"steady_vs_{ref}_pct"] = 100 * (
                        point["steady_output_tps"] / base["steady_output_tps"] - 1
                    )
        gain = point.get("vs_markov_pct")
        if variant == "engram" and gain is not None:
            print(f"{name} C={c} Engram vs Markov {gain:+.2f}%")
            if "steady_vs_markov_pct" in point:
                print(
                    f"  Steady Engram vs Markov {point['steady_vs_markov_pct']:+.2f}%"
                )
    with (root / "summary.csv").open("w") as out:
        writer = csv.DictWriter(
            out, fieldnames=list(dict.fromkeys(k for p in table.values() for k in p))
        )
        writer.writeheader()
        writer.writerows(table.values())
    try:
        from matplotlib.figure import Figure
    except ImportError:
        print("Install matplotlib and rerun --report DIR for plots")
        return
    for name in sorted({key[0] for key in table}):
        steady = all(
            "steady_output_tps" in p for (n, _, _), p in table.items() if n == name
        )
        prefix = "steady_" if steady else ""
        fig = Figure(figsize=(13, 4), layout="constrained")
        axes = fig.subplots(1, 3)
        for variant in ("ar", "markov", "engram"):
            points = sorted(
                (c, p) for (n, c, v), p in table.items() if n == name and v == variant
            )
            for ax, field, title in zip(
                axes,
                (prefix + "output_tps", "mean_tpot_ms", prefix + "vs_markov_pct"),
                (
                    "Steady output (tok/s)" if steady else "Output (tok/s)",
                    "Mean TPOT (ms)",
                    "Steady vs Markov (%)" if steady else "Throughput vs Markov (%)",
                ),
            ):
                pairs = [(c, p[field]) for c, p in points if p.get(field) is not None]
                if pairs:
                    ax.plot(*zip(*pairs), marker="o", label=variant)
                ax.set(title=title, xlabel="Concurrency", xscale="log")
                ax.grid(alpha=0.2)
        for ax in axes:
            ticks = sorted({c for n, c, v in table if n == name})
            ax.set_xticks(ticks, labels=list(map(str, ticks)))
            ax.minorticks_off()
            if ax.lines:
                ax.legend()
        fig.suptitle(name)
        fig.savefig(root / f"{name}.svg")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--resume", action="store_true", help="Skip completed runs in --output"
    )
    p.add_argument(
        "--report", type=Path, help="Regenerate CSV and plots from runs.jsonl"
    )
    p.add_argument("--vllm-dir", type=Path, default=Path.home() / "vllm")
    for key in ("target", "markov", "engram", "belle-path", "output"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--data-dir", type=Path, default=Path("datasets"))
    p.add_argument(
        "--datasets", nargs="+", choices=(*DATASETS, "custom"), default=["mtbench-zh"]
    )
    p.add_argument(
        "--variants",
        nargs="+",
        choices=("ar", "markov", "engram"),
        default=["ar", "markov", "engram"],
    )
    p.add_argument("--concurrencies", nargs="+", type=int, default=[32])
    p.add_argument(
        "--sessions", type=int, default=0, help="0 uses all, repeats short datasets"
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="Warmup sessions per point, 0 uses concurrency",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--steady-state",
        action="store_true",
        help="Also measure streaming output TPS after fill and before drain",
    )
    p.add_argument("--mode", choices=MODES, default="probabilistic")
    p.add_argument("--ignore-eos", action="store_true")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--port", type=int, default=11443)
    p.add_argument("--startup-timeout", type=int, default=900)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument(
        "--nvml-index",
        type=int,
        help="Physical device index for optional memory sampling",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate local datasets without starting vLLM",
    )
    args = p.parse_args()
    if args.report:
        return report(args.report)
    for values in (args.variants, args.datasets, args.concurrencies):
        if len(values) != len(set(values)):
            p.error("Duplicate variants, datasets or concurrency values")
    if (
        min(
            *args.concurrencies,
            args.repeats,
            args.timeout,
            args.startup_timeout,
            args.max_tokens,
        )
        <= 0
        or min(args.sessions, args.warmup) < 0
    ):
        p.error("Invalid counts or timeout")
    if not 0 < args.port < 65536 or args.max_tokens >= args.max_model_len:
        p.error("Invalid port or token budget")
    args.concurrency = max(args.concurrencies)
    args.per_request_mal = True
    data = {name: load_data(args, name) for name in args.datasets}
    if args.steady_state and any(
        len(tasks) < 2 * args.concurrency for tasks in data.values()
    ):
        p.error(f"--steady-state requires --sessions >= {2 * args.concurrency}")
    if args.dry_run:
        return
    checkpoints = dict(ar=None, markov=args.markov, engram=args.engram)
    if (
        not args.output
        or not args.target
        or any(not checkpoints[v] for v in args.variants if v != "ar")
    ):
        p.error("Provide --output, --target and each selected draft checkpoint")
    if args.engram and args.markov and args.engram.resolve() == args.markov.resolve():
        p.error("Markov and Engram need distinct checkpoints")
    memory = None
    if args.nvml_index is not None:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(args.nvml_index)

        def memory():
            return pynvml.nvmlDeviceGetMemoryInfo(handle).used / 2**20

    config = dict(vars(args), gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    config.pop("resume")
    config_path = args.output / "config.json"
    encoded = json.dumps(config, default=str, indent=2)
    if args.resume:
        if not config_path.is_file():
            p.error("--resume needs the original output directory with config.json")
        old = json.loads(config_path.read_text())
        old.setdefault("steady_state", False)
        changed = [k for k, v in json.loads(encoded).items() if old.get(k) != v]
        if changed:
            p.error("Resume configuration mismatch: " + ", ".join(changed))
    else:
        if args.output.exists():
            p.error("Choose a new --output directory or add --resume")
        args.output.mkdir(parents=True)
        config_path.write_text(encoded)
    for variant in args.variants:
        directory = args.output / variant
        directory.mkdir(exist_ok=True)
        for attempt in range(2):
            pending = remaining_runs(args, variant)
            if not pending:
                break
            log = directory / "serve.log"
            print(
                f"Starting {variant}, {len(pending)} runs left, log in {log}",
                flush=True,
            )
            with serving(
                args, checkpoints[variant], args.mode, directory, benchmark=True
            ) as server:
                try:
                    asyncio.run(measure(args, data, variant, memory, pending))
                    break
                except aiohttp.ClientConnectionError as exc:
                    code = server.poll()
                    print(
                        f"{type(exc).__name__}: {exc}. Server poll={code}, see {log}",
                        flush=True,
                    )
                    if attempt or code is not None:
                        raise
                    print(
                        "Restarting once and repeating the interrupted run after warmup.",
                        flush=True,
                    )
        report(args.output)


if __name__ == "__main__":
    main()
