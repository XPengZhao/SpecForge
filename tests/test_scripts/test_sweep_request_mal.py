import json
import tempfile
import unittest
from pathlib import Path

from scripts.sweep_dspark_checkpoints import DATASETS, read_metrics


class RequestMALTest(unittest.TestCase):
    def test_response_formats(self):
        for dataset in DATASETS:
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rows = []
                for steps, accepted in [(1, 1), (3, 15), (0, 0)]:
                    spec = dict(num_spec_steps=steps, num_accepted_draft_tokens=accepted)
                    body = dict(metrics=dict(speculative_decoding=spec))
                    if dataset == "gsm8k":
                        row = dict(response=body)
                    elif dataset in ("aime", "math500"):
                        row = body
                    else:
                        row = dict(raw_response=json.dumps(body))
                    rows.append(json.dumps(row) + "\n")
                if dataset in ("aime", "math500"):
                    spec = dict(mal=5, draft_token_acceptance_rate=16 / 28,
                                position_labels=[], continuous_acceptance=[],
                                counter_deltas=dict(drafts=4, accepted=16))
                    (root / f"{dataset}.json").write_text(json.dumps(dict(spec_decode=spec)))
                    (root / f"{dataset}.responses.jsonl").write_text("".join(rows))
                else:
                    acc = dict(rounds=4, accepted=16, mal=5, acceptance_rate=16 / 28, positions=[])
                    (root / "acceptance.json").write_text(json.dumps(acc))
                    if dataset == "gsm8k":
                        (root / "gsm8k.json").write_text(
                            '{"diagnostics":{"request_errors":0},"num_shots":0}')
                    if dataset.startswith("mtbench"):
                        (root / "turn1.responses.jsonl").write_text(rows[0])
                        (root / "turn2.responses.jsonl").write_text("".join(rows[1:]))
                    else:
                        (root / "responses.jsonl").write_text("".join(rows))
                self.assertNotIn("mal_per_request", read_metrics(dataset, root))
                result = read_metrics(dataset, root, per_request=True)
                self.assertEqual(result["mal"], 5)
                self.assertEqual(result["mal_per_request"], 4)
                self.assertEqual(result["mal_request_count"], 2)
                self.assertEqual(result["zero_round_requests"], 1)

    def test_incomplete_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "acceptance.json").write_text(
                '{"rounds":4,"accepted":16,"mal":5,"acceptance_rate":0.57,"positions":[]}')
            path = root / "responses.jsonl"
            path.write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "Missing metrics"):
                read_metrics("regen", root, per_request=True)
            path.write_text('{"metrics":{"speculative_decoding":{"num_spec_steps":1,'
                            '"num_accepted_draft_tokens":1}}}\n')
            with self.assertRaisesRegex(ValueError, "!= server"):
                read_metrics("regen", root, per_request=True)
