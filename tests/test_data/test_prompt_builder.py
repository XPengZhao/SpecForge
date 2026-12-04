import hashlib
import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from specforge.data.prompt_builder import prepare_prompt_tasks


class _FakeDataset:
    def __init__(self, rows):
        self.rows = list(rows)

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)

    def with_format(self, *args, **kwargs):
        return self

    def select(self, indices):
        return _FakeDataset(self.rows[index] for index in indices)


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")


class TestPreparePromptTasks(unittest.TestCase):
    def test_json_array_is_accepted(self):
        records = [
            {"input_ids": [1, 2], "loss_mask": [0, 1]},
            {"input_ids": [3, 4], "loss_mask": [1, 1]},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "prompts.json")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(records, stream, indent=2)
            prompts = prepare_prompt_tasks(
                path,
                tokenizer=None,
                chat_template=None,
                max_length=8,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=None,
                cache_key=None,
                num_proc=1,
            )

        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[1]["payload"]["input_ids"].tolist(), [3, 4])

    def test_pre_tokenized_path_truncates_filters_and_caps(self):
        records = [
            {"input_ids": [[1, 2, 3, 4]], "loss_mask": [[0, 1, 1, 1]]},
            {"input_ids": [5, 6], "loss_mask": [0, 0]},
            {"input_ids": [7, 8], "loss_mask": [1, 1]},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "prompts.jsonl")
            _write_jsonl(path, records)

            prompts = prepare_prompt_tasks(
                path,
                tokenizer=object(),
                chat_template=None,
                max_length=3,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=None,
                cache_key=None,
                num_proc=1,
                min_loss_tokens=2,
                max_prompts=2,
            )

        self.assertEqual(
            [
                {
                    "payload": {
                        "input_ids": task["payload"]["input_ids"].tolist(),
                        "loss_mask": task["payload"]["loss_mask"].tolist(),
                    }
                }
                for task in prompts
            ],
            [
                {"payload": {"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]}},
                {"payload": {"input_ids": [7, 8], "loss_mask": [1, 1]}},
            ],
        )

    def test_raw_conversations_use_lazy_dataset_preprocessing(self):
        raw_rows = [
            {"conversations": [{"role": "user", "content": "one"}]},
            {"conversations": [{"role": "user", "content": "two"}]},
        ]
        loaded_dataset = _FakeDataset(raw_rows)
        processed_dataset = _FakeDataset(
            [
                {
                    "input_ids": [[10, 11, 12]],
                    "loss_mask": [[0, 1, 1]],
                    "attention_mask": [[1, 1, 1]],
                }
            ]
        )
        load_calls = []
        build_calls = []

        def fake_load_dataset(*args, **kwargs):
            load_calls.append((args, kwargs))
            return loaded_dataset

        def fake_build_eagle3_dataset(**kwargs):
            build_calls.append(kwargs)
            return processed_dataset

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.load_dataset = fake_load_dataset
        fake_preprocessing = types.ModuleType("specforge.data.preprocessing")
        fake_preprocessing.build_eagle3_dataset = fake_build_eagle3_dataset

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "raw.jsonl")
            _write_jsonl(path, raw_rows)
            with patch.dict(
                sys.modules,
                {
                    "datasets": fake_datasets,
                    "specforge.data.preprocessing": fake_preprocessing,
                },
            ):
                prompts = prepare_prompt_tasks(
                    path,
                    tokenizer="tokenizer",
                    chat_template="text-template",
                    max_length=128,
                    is_preformatted=False,
                    train_only_last_turn=True,
                    cache_dir=tmp_dir,
                    cache_key="cache-key",
                    num_proc=3,
                    min_loss_tokens=2,
                    max_prompts=1,
                )

        self.assertEqual(
            [
                {
                    "payload": {
                        "input_ids": task["payload"]["input_ids"].tolist(),
                        "loss_mask": task["payload"]["loss_mask"].tolist(),
                    }
                }
                for task in prompts
            ],
            [
                {
                    "payload": {
                        "input_ids": [10, 11, 12],
                        "loss_mask": [0, 1, 1],
                    }
                }
            ],
        )
        self.assertEqual(
            load_calls,
            [(("json",), {"data_files": path, "split": "train"})],
        )
        self.assertEqual(len(build_calls), 1)
        self.assertEqual(len(build_calls[0]["dataset"]), 1)
        self.assertEqual(build_calls[0]["tokenizer"], "tokenizer")
        self.assertEqual(build_calls[0]["chat_template"], "text-template")
        self.assertEqual(build_calls[0]["minimum_valid_tokens"], 2)
        self.assertTrue(build_calls[0]["train_only_last_turn"])

    def test_rejects_incomplete_or_mismatched_token_records(self):
        cases = [
            ({"input_ids": [1, 2]}, "missing loss_mask"),
            (
                {"input_ids": [1, 2], "loss_mask": [1]},
                "mismatched input_ids/loss_mask lengths",
            ),
        ]
        for record, expected_message in cases:
            with self.subTest(record=record):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    path = os.path.join(tmp_dir, "invalid.jsonl")
                    _write_jsonl(path, [record])
                    with self.assertRaisesRegex(ValueError, expected_message):
                        prepare_prompt_tasks(
                            path,
                            tokenizer=None,
                            chat_template=None,
                            max_length=8,
                            is_preformatted=False,
                            train_only_last_turn=False,
                            cache_dir=None,
                            cache_key=None,
                            num_proc=1,
                        )

    def test_rejects_partial_cache_configuration(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "prompts.jsonl")
            _write_jsonl(path, [{"input_ids": [1], "loss_mask": [1]}])
            with self.assertRaisesRegex(
                ValueError, "cache_dir and cache_key must be provided together"
            ):
                prepare_prompt_tasks(
                    path,
                    tokenizer=None,
                    chat_template=None,
                    max_length=8,
                    is_preformatted=False,
                    train_only_last_turn=False,
                    cache_dir=tmp_dir,
                    cache_key=None,
                    num_proc=1,
                )



    def test_prompt_hash_matches_legacy_json(self):
        from specforge.data.prompt_builder import _prompt_task
        from specforge.training.online_resume import prompt_plan

        payload = {"input_ids": [123, 456], "loss_mask": [0, 1]}
        legacy = {"task_id": "样本", "payload": payload}
        task = _prompt_task(payload, "row", max_length=2, min_loss_tokens=1)
        task["task_id"] = legacy["task_id"]
        encoded = json.dumps(legacy, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        plan = prompt_plan([task], version=1, seed=42, epochs=1, dp_size=7, batch_size=4, accumulation_steps=18)
        self.assertEqual(plan["sha256"], hashlib.sha256((encoded + "\n").encode()).hexdigest())

    def test_validation_precedes_narrowing(self):
        import numpy as np
        from specforge.data.prompt_builder import _prompt_task

        for ids, mask in [
            ([True, 1], [0, 1]), ([1], [1.9]), ([1], np.array([0.9])),
            ([1], np.array([257])), ([2**32 + 1], [1]),
            (np.array([2**63], dtype=np.uint64), [1]),
        ]:
            with self.subTest(ids=ids, mask=mask), self.assertRaises(ValueError):
                _prompt_task({"input_ids": ids, "loss_mask": mask}, "row", max_length=2, min_loss_tokens=0)

    def test_parallel_workers_preserve_filtered_arrow_view(self):
        import numpy as np
        try:
            import datasets
        except ImportError:
            self.skipTest("datasets package not installed")
        if not hasattr(datasets, "Dataset"):
            self.skipTest("datasets package not installed")

        # More than 64 retained rows forces two spawn workers. Dropping the
        # first row shifts every logical index, including the last task.
        ids = [[i] for i in range(100)]
        table = datasets.Dataset.from_dict({"input_ids": ids, "loss_mask": [[int(i > 0)] for i in range(100)]})
        with tempfile.TemporaryDirectory() as tmp_dir:
            physical = table.map(lambda row: row, cache_file_name=os.path.join(tmp_dir, "cache-key.pkl"))
            filtered = physical.filter(lambda row: row["loss_mask"][0] == 1)
            path = os.path.join(tmp_dir, "raw.jsonl")
            _write_jsonl(path, [{"conversations": [{"role": "user", "content": "test"}]}])
            preprocessing = types.ModuleType("specforge.data.preprocessing")
            preprocessing.build_eagle3_dataset = lambda **kwargs: filtered
            options = dict(tokenizer="tokenizer", chat_template="t", max_length=8,
                           is_preformatted=False, train_only_last_turn=False, cache_dir=tmp_dir,
                           cache_key="cache-key", num_proc=1, min_loss_tokens=1)
            with patch.dict(sys.modules, {"specforge.data.preprocessing": preprocessing}), patch.object(
                datasets, "load_dataset", return_value=table
            ):
                serial = prepare_prompt_tasks(path, prompt_build_num_proc=1, **options)
                parallel = prepare_prompt_tasks(path, prompt_build_num_proc=2, **options)
        for tasks in [serial, parallel]:
            self.assertEqual([t["payload"]["input_ids"].tolist() for t in tasks], ids[1:])
            for task in tasks:
                self.assertEqual(task["payload"]["loss_mask"].tolist(), [1])
                self.assertEqual(task["payload"]["input_ids"].dtype, np.int32)
                self.assertEqual(task["payload"]["loss_mask"].dtype, np.int8)


class TestMultipleTrainingSources(unittest.TestCase):
    def test_directories_global_limit_and_duplicates(self):
        from pathlib import Path
        from specforge.data.prompt_builder import resolve_training_files

        options = dict(tokenizer=None, chat_template=None, max_length=20,
                       is_preformatted=False, train_only_last_turn=False,
                       cache_dir=None, cache_key=None, num_proc=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a", root / "b"
            (a / "data").mkdir(parents=True)
            b.mkdir()
            _write_jsonl(a / "data/train.jsonl", [
                {"input_ids": [1, 2], "loss_mask": [0, 1]},
                {"input_ids": [3, 4], "loss_mask": [0, 1]},
            ])
            _write_jsonl(b / "train.jsonl", [
                {"input_ids": [5, 6], "loss_mask": [0, 1]},
                {"input_ids": [7, 8], "loss_mask": [0, 1]},
            ])
            tasks = prepare_prompt_tasks([str(a), str(b)], max_prompts=3, **options)
            self.assertEqual(len(tasks), 3)
            self.assertEqual(list(tasks[-1]["payload"]["input_ids"]), [5, 6])
            self.assertEqual(len(prepare_prompt_tasks([str(a), str(b)], **options)), 4)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                resolve_training_files([str(a), str(a / "data/train.jsonl")])
            with self.assertRaises(ValueError):
                resolve_training_files([])
            with self.assertRaises(ValueError):
                resolve_training_files([""])

    def test_raw_sources_have_distinct_refreshable_caches(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / "a.jsonl", Path(tmp) / "b.jsonl"]
            for path in paths:
                _write_jsonl(path, [{"conversations": []}])
            kwargs = dict(tokenizer=None, chat_template="qwen", max_length=20,
                          is_preformatted=False, train_only_last_turn=False,
                          cache_dir=tmp, cache_key="fixed", num_proc=1)
            with patch("specforge.data.prompt_builder._prepare_raw_prompts",
                       return_value=[{"payload": {}}]) as prepare:
                result = prepare_prompt_tasks([str(p) for p in paths], **kwargs)
                self.assertEqual(len(result), 2)
                keys = [call.kwargs["cache_key"] for call in prepare.call_args_list]
                self.assertNotEqual(keys[0], keys[1])
                with paths[0].open("a") as out:
                    out.write('\n')
                prepare.reset_mock()
                prepare_prompt_tasks([str(p) for p in paths], **kwargs)
                self.assertNotEqual(prepare.call_args_list[0].kwargs["cache_key"], keys[0])
                self.assertEqual(prepare.call_args_list[1].kwargs["cache_key"], keys[1])


if __name__ == "__main__":
    unittest.main()
