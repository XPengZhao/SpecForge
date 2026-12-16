import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts.benchmark_dspark_e2e import (
    DATASETS,
    SteadyWindow,
    batch,
    conversation,
    remaining_runs,
    summarize,
)


class ServingBenchmarkTest(unittest.IsolatedAsyncioTestCase):
    def test_steady_window_counts_only_arrivals_between_fill_and_drain(self):
        # C=2, N=6. One long request crosses both boundaries.
        window = SteadyWindow(6, 2)
        with patch(
            "scripts.benchmark_dspark_e2e.time.perf_counter", side_effect=[1, 3]
        ):
            for total in [10, 25, 36, 55, 65, 90]:
                window.tokens = total
                window.session_done()
        self.assertEqual(
            window.metrics(),
            dict(steady_output_tokens=40, steady_seconds=2, steady_output_tps=20),
        )
        with self.assertRaises(ValueError):
            SteadyWindow(3, 2)

    def test_resume_preserves_original_repeat_numbers_and_other_variants(self):
        with TemporaryDirectory() as root:
            args = SimpleNamespace(
                output=Path(root),
                datasets=["mtbench-zh"],
                repeats=3,
                concurrencies=[1, 8, 16, 32],
            )
            rows = [
                dict(dataset="mtbench-zh", concurrency=c, repeat=r, variant="markov")
                for c in args.concurrencies
                for r in range(1, 4)
                if c < 32 or r == 1
            ]
            (args.output / "runs.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            self.assertEqual(
                remaining_runs(args, "markov"),
                {("mtbench-zh", 32, 2), ("mtbench-zh", 32, 3)},
            )
            self.assertEqual(len(remaining_runs(args, "engram")), 12)

    def test_eval_formats_do_not_leak_reference_answer(self):
        row = dict(
            turns=["Hello", "More"],
            prompt="Hello",
            question="Hello",
            problem="Hello",
            Problem="Hello",
            messages=[
                dict(role="user", content="Hello"),
                dict(role="assistant", content="Gold"),
            ],
        )
        for name in (*DATASETS, "custom"):
            with self.subTest(dataset=name):
                history, followup = conversation(name, row)
                self.assertIn("Hello", history[-1]["content"])
                self.assertNotIn("Gold", str(history))
                self.assertEqual(
                    followup, "More" if name.startswith("mtbench") else None
                )

    async def test_streaming_two_turns_and_weighted_mal(self):
        session = MagicMock()
        args = SimpleNamespace(mode="probabilistic", max_tokens=64, ignore_eos=False)

        async def lines(steps, accepted, continuous):
            for part, total in (("", 0), ("A", 1), ("BC", 4)):
                choice = dict(
                    delta=dict(content=part),
                    finish_reason="stop" if part == "BC" else None,
                )
                event = dict(choices=[choice])
                if continuous:
                    event["usage"] = dict(prompt_tokens=5, completion_tokens=total)
                yield b"data: " + json.dumps(event).encode()
            usage = dict(prompt_tokens=5, completion_tokens=4)
            spec = dict(num_spec_steps=steps, num_accepted_draft_tokens=accepted)
            yield (
                b"data: "
                + json.dumps(
                    dict(
                        choices=[], usage=usage, metrics=dict(speculative_decoding=spec)
                    )
                ).encode()
            )
            yield b"data: [DONE]"

        def post(path, json):
            response = MagicMock()
            response.status = 200
            second = len(json["messages"]) == 3
            continuous = json["stream_options"].get("continuous_usage_stats")
            response.content = (
                lines(3, 0, continuous) if second else lines(1, 2, continuous)
            )
            response.__aenter__.return_value = response
            return response

        session.post.side_effect = post
        task = conversation("mtbench-zh", {"turns": ["Hello", "More"]})
        rows, _ = await batch(session, args, [task], 1, True, 42)
        messages = session.post.call_args.kwargs["json"]["messages"]
        self.assertEqual(messages[1], dict(role="assistant", content="ABC"))
        self.assertEqual(len(rows[0]["itl"]), 1)
        result = summarize(rows, 2)
        self.assertEqual(result["output_tps"], 4)
        self.assertEqual(result["mal"], 1.5)
        self.assertEqual(result["request_tps"], 1)

        window = SteadyWindow(3, 1)
        rows, _ = await batch(session, args, [task] * 3, 1, True, 42, window)
        self.assertEqual(window.tokens, 24)
        self.assertEqual(window.metrics()["steady_output_tokens"], 16)
        self.assertEqual(len(rows), 6)
