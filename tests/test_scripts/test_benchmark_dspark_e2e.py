import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from scripts.benchmark_dspark_e2e import DATASETS, batch, conversation, summarize


class ServingBenchmarkTest(unittest.IsolatedAsyncioTestCase):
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

        async def lines(steps, accepted):
            for part in ("", "A", "BC"):
                choice = dict(
                    delta=dict(content=part),
                    finish_reason="stop" if part == "BC" else None,
                )
                yield b"data: " + json.dumps(dict(choices=[choice])).encode()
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
            response.content = lines(3, 0) if second else lines(1, 2)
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
