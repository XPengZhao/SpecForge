"""Replay training prompts against one managed SGLang Teacher, without trainers."""

from __future__ import annotations

import argparse
import json
import signal
import socket
import statistics
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from specforge.algorithms.builtin import builtin_algorithm_registry
from specforge.config import load_config
from specforge.inference.adapters.server_capture import (
    ServerCaptureSchema,
    _capture_result_for_task,
    _default_post,
    _flatten_list_wrappers,
)
from specforge.launch_plan import (
    _spawn_service,
    _stop_services,
    _wait_for_service,
    managed_local_services,
)
from specforge.runtime.contracts import PromptTask

MODES = ("prefill", "capture", "mooncake")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-c",
        "--config",
        default="examples/configs/qwen3-8b-dspark-1server-dp7-disaggregated.yaml",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--data", required=True, help="Shuffled training JSONL or dataset directory"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument(
        "--prefill-tokens", nargs="+", type=int, default=[16384, 32768, 65536]
    )
    parser.add_argument(
        "--lease", type=int, default=512, help="Samples per HTTP request"
    )
    parser.add_argument("--max-running-requests", type=int, default=512)
    parser.add_argument(
        "--mem-fraction-static", type=float, help="Override server GPU memory fraction"
    )
    parser.add_argument("--warmup", type=int, default=1, help="Untimed leases per case")
    parser.add_argument(
        "--batches", type=int, default=3, help="Measured leases per case"
    )
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Additional training config override, repeatable",
    )
    args = parser.parse_args(argv)
    if (
        min(
            args.lease,
            args.max_running_requests,
            args.warmup,
            args.batches,
            args.timeout,
            *args.prefill_tokens,
        )
        < 1
    ):
        parser.error("all sizes, timeouts and counts must be positive")
    if args.mem_fraction_static is not None and not 0 < args.mem_fraction_static < 1:
        parser.error("--mem-fraction-static must be between zero and one")
    if len(set(args.prefill_tokens)) != len(args.prefill_tokens):
        parser.error("duplicate prefill budget")
    return args


def prepare(cfg, algorithm, count):
    from specforge.training.assembly import _load_input_tools, _prepare_prompts
    from specforge.training.model_loading import resolve_draft_config

    draft = resolve_draft_config(cfg, provider=algorithm.providers.model.draft_config)
    prompts = _prepare_prompts(
        cfg, _load_input_tools(cfg, algorithm), algorithm=algorithm, draft_config=draft
    )
    if len(prompts) < count:
        raise ValueError(
            f"Need {count} valid prompts after filtering, got {len(prompts)}"
        )
    return [row["payload"] for row in prompts[:count]]


@contextmanager
def running(services, ports):
    # Do not accidentally benchmark an already-running server via its health URL.
    for port in ports:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
    started = []
    try:
        for spec in services:
            Path(spec.log_path).parent.mkdir(parents=True, exist_ok=True)
            print(f"Starting {spec.command.label} -> {spec.log_path}", flush=True)
            child = _spawn_service(spec, popen=subprocess.Popen)
            started.append((spec, child))
            _wait_for_service(spec, child, started)
        yield
    finally:
        _stop_services(started, grace_s=5)


def request_body(mode, schema, tasks):
    body = {
        "input_ids": [task.payload["input_ids"] for task in tasks],
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 1},
    }
    if mode != "prefill":
        # The patched server captures and stages both tensors whenever spec_capture
        # is non-null. With no output names the sink performs zero Mooncake puts.
        if mode == "capture":
            schema = ServerCaptureSchema(None, None, ())
        body["spec_capture"] = [
            schema.payload(task, store_id="teacher-bench", sample_id=task.task_id)
            for task in tasks
        ]
    return body


def validate(body, response):
    rows = _flatten_list_wrappers(response)
    if len(rows) != len(body["input_ids"]):
        raise RuntimeError(
            f"Expected {len(body['input_ids'])} responses, received {len(rows)}"
        )
    for i, (ids, row) in enumerate(zip(body["input_ids"], rows)):
        meta = row["meta_info"]
        reason = meta.get("finish_reason") or {}
        if reason.get("type") == "abort" or meta.get("prompt_tokens") != len(ids):
            raise RuntimeError(f"Aborted or truncated prompt {i}: {reason}")
        if "spec_capture" not in body:
            continue
        spec = body["spec_capture"][i]
        sid = spec["sample_id"]
        result = _capture_result_for_task(
            meta.get("spec_capture"), task_id=sid, expected_sample_id=sid
        )
        if not result or result.get("error") or result.get("sample_id") != sid:
            raise RuntimeError(f"Invalid capture for {sid}: {result}")
        expected = set(spec["features"].values()) | {
            x["name"] for x in spec["passthrough"]
        }
        features = result["features"]
        if set(features) != expected or any(
            f["shape"][:2] != [1, len(ids)] for f in features.values()
        ):
            raise RuntimeError(f"Missing or malformed features for {sid}: {features}")


def measure(args, url, mode, budget, schema, tasks, log):
    times = []
    tokens = 0
    for index in range(args.warmup + args.batches):
        batch = tasks[index * args.lease : (index + 1) * args.lease]
        n = sum(len(t.payload["input_ids"]) for t in batch)
        start = time.perf_counter()
        body = request_body(mode, schema, batch)
        response = _default_post(url, json_body=body, timeout=args.timeout)
        seconds = time.perf_counter() - start
        validate(body, response)
        warmup = index < args.warmup
        if not warmup:
            times.append(seconds)
            tokens += n
        record = dict(
            mode=mode,
            max_prefill_tokens=budget,
            batch=index,
            warmup=warmup,
            samples=len(batch),
            tokens=n,
            seconds=seconds,
        )
        print(json.dumps(record), file=log, flush=True)
        print(
            f"{mode:9} {budget:6} {'warmup' if warmup else 'batch '} {index:2} "
            f"{seconds:.2f}s  {n / seconds:.0f} tok/s  {len(batch) / seconds:.2f} samples/s",
            flush=True,
        )
    seconds = sum(times)
    samples = args.lease * len(times)
    return dict(
        mode=mode,
        max_prefill_tokens=budget,
        samples=samples,
        tokens=tokens,
        seconds=seconds,
        median_batch_s=statistics.median(times),
        tokens_per_s=tokens / seconds,
        samples_per_s=samples / seconds,
    )


def check_capacity(cfg, algorithm, schema, payloads, capacity):
    """Estimate pinned storage for the entire replay, including warmup."""
    from specforge.training.capture_contract import resolve_server_capture_contract

    contract = resolve_server_capture_contract(cfg, algorithm=algorithm)
    width = (len(contract.aux_layer_ids) if schema.aux_feature else 0) + int(
        bool(schema.last_hidden_feature)
    )
    scalar_bytes = 4 if cfg.model.torch_dtype == "float32" else 2
    tokens = sum(len(p["input_ids"]) for p in payloads)
    required = tokens * (
        width * contract.target_hidden_size * scalar_bytes + len(schema.passthrough) * 8
    )
    print(
        f"Estimated retained features including warmup: {required / 2**30:.1f} GiB",
        flush=True,
    )
    if required >= capacity:
        raise ValueError(
            "Mooncake segment too small for retained features. Reduce --batches or --lease, "
            "or increase deployment.disaggregated.managed_local.mooncake.global_segment_size_bytes"
        )


def run(args):
    count = (args.warmup + args.batches) * args.lease
    cfg = load_config(
        args.config,
        [
            *args.set,
            f"model.target_model_path={args.model}",
            f"data.train_data_path={args.data}",
            f"model.sglang_max_running_requests={args.max_running_requests}",
            f"data.max_prompts={count * 2}",
        ],
    )
    deployment = cfg.deployment.disaggregated
    stack = deployment and deployment.managed_local
    if (
        not stack
        or len(stack.capture_servers) != 1
        or cfg.model.input_modality != "text"
    ):
        raise ValueError("Benchmark requires one managed_local text capture server")
    server = stack.capture_servers[0]
    if args.mem_fraction_static is not None:
        server.mem_fraction_static = args.mem_fraction_static
    cake = stack.mooncake
    algorithm = builtin_algorithm_registry().resolve(cfg.training.strategy)
    layout = algorithm.providers.server_streaming_for("text").layout
    schema = ServerCaptureSchema(
        layout.aux_feature,
        layout.last_hidden_feature,
        layout.passthrough,
        layout.attention_mask_feature,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {k: v for k, v in vars(args).items() if k != "set"}
    settings.update(
        capture_server={
            **server.model_dump(),
            "mem_fraction_static": server.mem_fraction_static
            or cfg.model.sglang_mem_fraction_static,
        },
        segment_bytes=cake.global_segment_size_bytes,
        max_length=cfg.data.max_length,
        dtype=cfg.model.torch_dtype,
        draft=cfg.model.draft_model_config,
        attention_backend=server.attention_backend
        or cfg.model.sglang_attention_backend,
    )
    (args.output / "settings.json").write_text(
        json.dumps(settings, default=str, indent=2)
    )
    payloads = prepare(cfg, algorithm, count)
    if "mooncake" in args.modes:
        check_capacity(cfg, algorithm, schema, payloads, cake.global_segment_size_bytes)
    tasks = [
        PromptTask(str(i), "teacher-bench", "train", payload, cfg.data.max_length)
        for i, payload in enumerate(payloads)
    ]
    url = f"http://127.0.0.1:{server.port}/generate"
    results = []
    with (args.output / "batches.jsonl").open("x") as log:
        for budget in args.prefill_tokens:
            cfg.model.sglang_max_prefill_tokens = budget
            for capture in (False, True):
                modes = [
                    m for m in MODES if m in args.modes and (m != "prefill") == capture
                ]
                if not modes:
                    continue
                label = "capture" if capture else "prefill"
                deployment.control_dir = str(args.output / f"{budget}-{label}")
                services = managed_local_services(
                    cfg, algorithm=algorithm, capture=capture
                )
                ports = [server.port]
                if "mooncake" in modes:
                    ports.extend([cake.rpc_port, cake.metadata_port, cake.metrics_port])
                else:
                    services = [s for s in services if s.command.label != "mooncake"]
                # Each budget owns a fresh master. Unique keys stay pinned until
                # shutdown, avoiding artificial delete/replace costs in the timer.
                with running(services, ports):
                    for mode in modes:
                        results.append(
                            measure(args, url, mode, budget, schema, tasks, log)
                        )
                        (args.output / "summary.json").write_text(
                            json.dumps(results, indent=2)
                        )
    print_results(results, args.output)


def print_results(results, output):
    print("\nmax_prefill_tokens  mode        tokens/s  samples/s  median batch")
    for row in results:
        print(
            f"{row['max_prefill_tokens']:18}  {row['mode']:9}  {row['tokens_per_s']:8.0f}  "
            f"{row['samples_per_s']:9.2f}  {row['median_batch_s']:10.2f}s"
        )
    full = [r for r in results if r["mode"] == "mooncake"]
    if full:
        best = max(full, key=lambda r: (r["samples_per_s"], -r["max_prefill_tokens"]))
        print(
            f"Fastest measured full path: {best['samples_per_s']:.2f} samples/s "
            f"at model.sglang_max_prefill_tokens={best['max_prefill_tokens']}"
        )
    print(f"Results: {output}/summary.json")


def main():
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    run(parse_args())


if __name__ == "__main__":
    main()
