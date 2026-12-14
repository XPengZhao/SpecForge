import asyncio
import json
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import regenerate_belle_async as rollout


class RegenLauncher(unittest.TestCase):
    def preview(self, script="run_regen_dp8.sh", **settings):
        path = Path(__file__).resolve().parents[2] / "scripts" / script
        return subprocess.check_output(
            ["bash", str(path)], text=True,
            env={"HOME": "/home/test", "DRY_RUN": "1", **settings},
        )

    def test_two_host_regen(self):
        for first, suffix in [("1", "r01-r05"), ("6", "r06-r10")]:
            output = self.preview(
                MODEL="/models/Qwen3-8B", FIRST_ROUND=first, ROUNDS="5",
                DATA="/data/train.jsonl", OUT=f"/out/{suffix}",
            )
            self.assertIn(f"FIRST_ROUND={first} ROUNDS=5", output)
            self.assertIn(f"Input=/data/train.jsonl Output=/out/{suffix}", output)
            self.assertIn("Served model=qwen3-8b", output)

    def test_legacy_defaults(self):
        output = self.preview("run_belle_regen_dp8.sh")
        self.assertIn("Served model=qwen3-4b", output)
        self.assertIn("Output=/home/test/datasets/belle-qwen3-4b-t1", output)

    def test_8b_presets(self):
        for dataset, source, prefix in [
            ("belle", "train_3.5M_CN/train_3.5M_CN.jsonl", "belle"),
            ("perfectblend", "cache/dataset/perfectblend_train.jsonl", "open-perfectblend"),
        ]:
            with self.subTest(dataset=dataset):
                output = self.preview(DATASET=dataset, MODEL="/models/Qwen3-8B/")
                self.assertIn("Served model=qwen3-8b", output)
                self.assertIn(f"{source} Output=/home/test/datasets/{prefix}-qwen3-8b-t1", output)


class GroupedRollouts(unittest.IsolatedAsyncioTestCase):
    async def test_affinity_prefill_release_caps_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "input.jsonl"
            rows = [
                {"id": str(i), "conversations": [
                    {"from": "human", "value": f"q{i}"},
                    {"from": "assistant", "value": "old"},
                    {"from": "human", "value": "followup"},
                    {"from": "assistant", "value": "old2"},
                ]} for i in range(5)
            ]
            data.write_text("".join(json.dumps(row) + "\n" for row in rows))
            args = SimpleNamespace(data=data, out=root / "out", url="http://fake",
                                   model="qwen3-8b", dp=2, per_rank=2, max_tokens=100,
                                   rounds=3, first_round=1)
            calls = []
            ranks = {}
            active = Counter()
            peak = Counter()
            followers = {}
            session_test = self

            class Response:
                status = 200

                def __init__(self, payload, rank):
                    self.payload, self.rank = payload, rank
                    self.prompt = payload["messages"][0]["content"]

                async def __aenter__(self):
                    active[self.rank] += 1
                    peak[self.rank] = max(peak[self.rank], active[self.rank])
                    await asyncio.sleep(0)
                    return self

                async def __aexit__(self, *args):
                    active[self.rank] -= 1

                @property
                def content(self):
                    async def chunks():
                        # Ignore empty role deltas: no prefill-ready signal yet.
                        yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
                        yield b'data: {"choices":[{"delta":{"content":"new"}}]}\n'
                        # Followers must start before this first response finishes.
                        await asyncio.wait_for(followers[self.prompt].wait(), 2)
                        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n'
                        yield b'data: [DONE]\n'
                    return chunks()

                async def json(self):
                    if len(self.payload["messages"]) == 1:
                        followers[self.prompt].set()
                    else:
                        session_test.assertEqual(self.payload["messages"][1]["content"], "new")
                    return {"choices": [{"message": {"content": "new"}, "finish_reason": "stop"}]}

            class Session:
                def __init__(self, **kwargs):
                    pass

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    pass

                def post(self, url, *, json, headers):
                    session_test.assertEqual(json["model"], args.model)
                    rank = int(headers["X-data-parallel-rank"])
                    prompt = json["messages"][0]["content"]
                    session_test.assertEqual(ranks.setdefault(prompt, rank), rank)
                    followers.setdefault(prompt, asyncio.Event())
                    calls.append((prompt, rank))
                    return Response(json, rank)

            with patch.object(rollout.aiohttp, "ClientSession", Session):
                await asyncio.wait_for(rollout.run(args), 10)
                self.assertEqual(len(calls), 5 * 3 * 2)
                self.assertTrue(all(n <= 2 for n in peak.values()))
                for i in range(1, 4):
                    path = args.out / f"round-{i:02d}" / "train.jsonl"
                    manifest = json.loads(path.with_name("manifest.json").read_text())
                    self.assertEqual(manifest["model"], args.model)
                    saved = [json.loads(line) for line in path.read_text().splitlines()]
                    self.assertEqual({r["id"] for r in saved}, {str(i) for i in range(5)})
                    self.assertTrue(all(r["conversations"][1]["content"] == "new" for r in saved))
                await rollout.run(args)
                self.assertEqual(len(calls), 30)
                # Round 1 is complete; round 2 warms the cache for missing round 3.
                for i in (2, 3):
                    path = args.out / f"round-{i:02d}" / "train.jsonl"
                    saved = [json.loads(line) for line in path.read_text().splitlines()]
                    path.write_text("".join(json.dumps(r) + "\n" for r in saved
                                            if r["source_line_number"] != 1))
                ranks.clear()
                followers.clear()
                await asyncio.wait_for(rollout.run(args), 10)
                self.assertEqual(len(calls), 34)
                args.model = "qwen3-4b"
                with self.assertRaisesRegex(ValueError, "generation settings changed"):
                    await rollout.run(args)

    async def test_leader_failure_unblocks_followers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "input"
            data.write_text('{"id":"x","conversations":[{"role":"user","content":"q"}]}\n')
            args = SimpleNamespace(data=data, out=root / "out", url="unused",
                                   model="test", dp=1, per_rank=1, max_tokens=10,
                                   rounds=2, first_round=1)

            async def generate(session, args, row, rank, ready=None):
                if ready is not None:
                    raise RuntimeError("leader failed before first token")
                return row

            with patch.object(rollout, "regenerate", generate):
                with self.assertRaisesRegex(RuntimeError, "Some conversations failed"):
                    await asyncio.wait_for(rollout.run(args), 3)
            saved = args.out / "round-02" / "train.jsonl"
            self.assertEqual(json.loads(saved.read_text())["id"], "x")

    def test_tail_recovery_and_manifest_compatibility(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"policy": "test"}
            path, done = rollout.prepare_output(root, manifest)
            path.write_text('{"source_line_number":1}\n{"partial":')
            path, done = rollout.prepare_output(root, manifest)
            self.assertEqual(done, {1})
            self.assertEqual(path.read_text(), '{"source_line_number":1}\n')
            with self.assertRaises(ValueError):
                rollout.prepare_output(root, {"policy": "changed"})
