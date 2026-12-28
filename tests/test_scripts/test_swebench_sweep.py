import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp import web

from scripts.eval_regen_vllm import evaluate, parse_args
from scripts.swebench_prefixes import prepare
from scripts.sweep_dspark_checkpoints import read_metrics


class Tokenizer:
    def apply_chat_template(self, history, **kwargs):
        assert kwargs["add_generation_prompt"] and not kwargs["enable_thinking"]
        if history[-1]["role"] == "tool":
            assert history[-2]["tool_calls"][0]["function"]["arguments"] == {}
        return list("".join(m["content"] or "" for m in history).encode())


def test_frozen_prefixes(tmp_path):
    args = SimpleNamespace(source=tmp_path / "input", output=tmp_path, bounds=[2, 5, 8],
                           max_model_len=7, max_tokens=3, size=2, seed=42)
    row = {"messages": [
        {"role": "user", "content": "ab"},
        {"role": "assistant", "content": None, "tool_calls": [{"function": {"arguments": "{}"}}]},
        {"role": "tool", "content": "cd"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "e"},
        {"role": "assistant", "content": "not included"},
    ]}
    args.source.write_text((json.dumps(row) + "\n") * 2)
    manifest = prepare(args, Tokenizer())
    assert [m["name"] for m in manifest] == ["swebench-1-2", "swebench-3-4"]
    for bucket, expected in zip(manifest, [b"ab", b"abcd"]):
        assert bucket["eligible"] == bucket["num_prompts"] == 1
        task = json.loads((tmp_path / (bucket["name"] + ".jsonl")).read_text())
        assert task["prompt"] == list(expected)


def test_sampling(tmp_path):
    args = SimpleNamespace(source=tmp_path / "input", output=tmp_path, bounds=[10],
                           max_model_len=20, max_tokens=5, size=3, seed=42)
    args.source.write_text("".join(json.dumps({"messages": [
        {"role": "user", "content": str(i)}, {"role": "assistant", "content": "x"}
    ]}) + "\n" for i in range(20)))
    assert prepare(args, Tokenizer())[0]["num_prompts"] == 3
    args.output = tmp_path / "rerun"
    args.output.mkdir()
    prepare(args, Tokenizer())
    assert (tmp_path / "swebench-1-10.jsonl").read_bytes() == (args.output / "swebench-1-10.jsonl").read_bytes()


@pytest.mark.parametrize("mismatch", [False, True])
def test_swebench_counters(tmp_path, mismatch):
    async def run():
        requests = []

        async def completion(request):
            requests.append(await request.json())
            return web.json_response(dict(
                choices=[dict(text="answer", finish_reason="stop")],
                usage=dict(prompt_tokens=3 + int(mismatch), completion_tokens=2),
                metrics=dict(speculative_decoding=dict(num_spec_steps=1, num_accepted_draft_tokens=1)),
            ))

        async def metrics(request):
            n = len(requests)
            return web.Response(text=(
                f"vllm:spec_decode_num_drafts_total {n}\n"
                f"vllm:spec_decode_num_draft_tokens_total {7*n}\n"
                f"vllm:spec_decode_num_accepted_tokens_total {n}\n"
                f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="0"}} {n}\n'
            ))

        app = web.Application()
        app.router.add_post("/v1/completions", completion)
        app.router.add_get("/metrics", metrics)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            args = parse_args(["--dataset", "swebench", "--port", str(runner.addresses[0][1]),
                               "--metrics-wait-seconds", "0", "--data-path", "unused",
                               "--output-dir", str(tmp_path / "results")])
            status = await evaluate(args, [dict(task_id="test", prompt=[1, 2, 3])])
            assert status == int(mismatch)
            assert requests[0]["prompt"] == [1, 2, 3]
            assert not requests[0]["add_special_tokens"]
            if not mismatch:
                result = read_metrics("swebench", tmp_path, per_request=True)
                assert result["mal"] == result["mal_per_request"] == 2
                assert result["pos-1"] == 1
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_sweep_reuses_buckets(tmp_path, monkeypatch):
    import sys
    from contextlib import nullcontext
    from scripts import sweep_dspark_checkpoints as sweep

    for name in ("markov-step46336", "engram-step46336"):
        path = tmp_path / name
        path.mkdir()
        (path / "config.json").write_text("{}")
    (tmp_path / "swebench.jsonl").touch()
    monkeypatch.setattr(sys, "argv", ["sweep", "--datasets", "swebench", "--data-dir", str(tmp_path),
                                     "--model-root", str(tmp_path), "--output-root", str(tmp_path),
                                     "--modes", "greedy"])
    monkeypatch.setattr(sweep, "serving", lambda *args: nullcontext(SimpleNamespace(poll=lambda: None)))
    prepared = []
    paths = []

    def freeze(args, root):
        prepared.append(root)
        return [dict(name=f"swebench-{i}-{i}", min_prompt_tokens=i, max_prompt_tokens=i,
                     num_prompts=1) for i in (1, 2)]

    def measure(args, mode, dataset, out, *, frozen_path):
        paths.append(frozen_path)
        return dict(mal=2)

    monkeypatch.setattr(sweep, "prepare_swebench", freeze)
    monkeypatch.setattr(sweep, "run_dataset", measure)
    assert sweep.main() == 0
    assert len(prepared) == 1 and paths[:2] == paths[2:]
    rows = [json.loads(line) for line in (prepared[0] / "summary.jsonl").read_text().splitlines()]
    assert [row["max_prompt_tokens"] for row in rows] == [1, 2, 1, 2]


def test_stats_and_parallel_sampling(tmp_path):
    source = tmp_path / "data"
    source.write_text("\n" + "".join(json.dumps({"messages": [
        {"role": "user", "content": str(i)}, {"role": "assistant", "content": "x"}
    ]}) + "\n" for i in [*range(24), 0, 100]))
    args = SimpleNamespace(source=source, output=tmp_path / "stats", bounds=[1, 2, 5],
                           max_model_len=4, max_tokens=2, size=3, seed=42, workers=2, stats_only=True)
    stats = prepare(args, Tokenizer())
    assert [b["eligible"] for b in stats] == [10, 14]
    assert not list(args.output.glob("*.jsonl"))
    args.stats_only = False
    args.output = tmp_path / "parallel"
    prepare(args, Tokenizer())
    args.workers = 1
    args.output = tmp_path / "serial"
    prepare(args, Tokenizer())
    for path in args.output.iterdir():
        assert path.read_bytes() == (tmp_path / "parallel" / path.name).read_bytes()


def test_incremental_reuses_fragments_and_cache(tmp_path):
    from scripts.swebench_prefixes import prefixes, process_row

    class ChatTokenizer:
        calls = 0

        def apply_chat_template(self, history, tokenize, **kwargs):
            text = "".join(m["content"] + "<|im_end|>" for m in history) + "assistant"
            return list(text.encode()) if tokenize else text

        def encode(self, part, add_special_tokens):
            assert not add_special_tokens
            self.calls += 1
            return list(part.encode())

    tokenizer = ChatTokenizer()
    row = {"messages": [
        {"role": "user", "content": "问"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "b"},
        {"role": "assistant", "content": "c"},
    ]}
    raw = json.dumps(row).encode()
    (_, blocks, turns), hit = process_row(raw, (tokenizer, True, tmp_path))
    assert not hit and tokenizer.calls == 4
    actual = [(turn, [x for i in refs for x in blocks[i]]) for turn, refs in turns]
    assert actual == list(prefixes(row, tokenizer))
    assert process_row(raw, (tokenizer, True, tmp_path))[1]
    assert tokenizer.calls == 4
    assert not process_row(raw + b" ", (tokenizer, True, tmp_path))[1]
