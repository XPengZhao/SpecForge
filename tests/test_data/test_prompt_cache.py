"""Exercise actual Hugging Face Arrow inputs without downloading a model."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from specforge.data.prompt_cache import prepare_cached_prompts
from specforge.data.prompt_builder import prepare_prompt_tasks
from specforge.launch import _epoch_online_prompts
from specforge.training.online_resume import prompt_plan


def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"[UNK]": 0, "[PAD]": 1, "answer": 2, "user": 3}
    vocab.update({str(i): i + 4 for i in range(1000)})
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    tok.chat_template = (
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content "
        "+ '<|im_end|>\\n' }}{% endfor %}"
    )
    return tok


def source(path, size):
    with path.open("w") as out:
        for i in range(size):
            turns = [{"role": "user", "content": str(i)}]
            if i % 5:
                turns += [{"role": "assistant", "content": f"answer {i}"}]
            print(json.dumps({"conversations": turns}), file=out)
    return str(path)


def options(tmp_path, workers=1):
    return SimpleNamespace(
        chat_template="qwen",
        max_length=64,
        train_only_last_turn=False,
        is_preformatted=False,
        cache_dir=str(tmp_path / "cache"),
        build_dataset_num_proc=workers,
        cache_key=None,
    )


def prepare(paths, data, minimum=2):
    return prepare_cached_prompts(
        paths,
        tokenizer(),
        data=data,
        min_loss_tokens=minimum,
        target_model="target",
    )


def test_cache_matches_original_and_hot_path_skips_preprocessing(tmp_path):
    paths = [source(tmp_path / f"{i}.jsonl", n) for i, n in enumerate([523, 1, 8])]
    data = options(tmp_path, workers=2)
    old = prepare_prompt_tasks(
        paths,
        tokenizer(),
        max_length=64,
        min_loss_tokens=2,
        is_preformatted=False,
        train_only_last_turn=False,
        chat_template="qwen",
        num_proc=1,
        cache_dir=None,
        cache_key=None,
    )
    cached = prepare(paths, data)
    assert cached[:] == old and len(old) == 424
    assert cached.shards[0].ids.dtype.name == "int32"
    assert cached.shards[0].mask.dtype.name == "int8"
    data.build_dataset_num_proc = 1
    with patch("datasets.load_dataset", side_effect=AssertionError("cold path")):
        hot = prepare(paths, data)
    assert hot[:] == old
    assert hot.fingerprint == cached.fingerprint
    hot.ordered = True
    for index, prompt in enumerate(old):
        prompt["task_id"] = f"prompt{index:012d}"
    for epoch, count in [(0, 1), (0, 2), (1, 2)]:
        assert list(_epoch_online_prompts(hot, epoch, count, seed=42)) == (
            _epoch_online_prompts(old, epoch, count, seed=42)
        )
    kwargs = dict(seed=42, epochs=1, dp_size=2, batch_size=1, accumulation_steps=2)
    assert prompt_plan(hot, version=1, **kwargs) == prompt_plan(old, **kwargs)
    with patch.object(type(hot), "__getitem__", side_effect=AssertionError("read payload")):
        assert prompt_plan(hot, **kwargs)["version"] == 2


def test_cache_identity_atomicity_and_truncation(tmp_path):
    data = options(tmp_path)
    paths = [source(tmp_path / f"{i}.jsonl", n) for i, n in enumerate([5, 7])]
    root = tmp_path / "cache/online-prompts"
    with patch("specforge.data.prompt_cache._encode", side_effect=ValueError("failed")):
        with pytest.raises(ValueError, match="failed"):
            prepare(paths, data)
    assert not list(root.glob("*/manifest.json"))
    assert len(prepare(paths, data)) == 9
    source(tmp_path / "0.jsonl", 6)
    assert len(prepare(paths, data)) == 9
    assert len(list(root.glob("*/manifest.json"))) == 3
    assert len(prepare(paths, data, minimum=50)) == 0
    data.max_length = 32
    cached = prepare(paths, data)
    assert len(list(root.glob("*/manifest.json"))) == 7
    with open(cached.shards[0].ids.filename, "ab") as f:
        f.write(b"!")
    with pytest.raises(ValueError, match="Incomplete prompt cache"):
        prepare(paths, data)


@pytest.mark.parametrize("servers,skip", [(1, 5), (2, 0)])
def test_streamed_capture_and_replay(tmp_path, servers, skip):
    from tests.test_runtime.test_disagg_multiserver import (
        _FakeMooncakeStore,
        _StubCaptureServer,
        MooncakeFeatureStore,
        StreamingRefChannel,
        _adapter,
        _build,
        _published_refs,
    )

    backend = _FakeMooncakeStore()
    store = MooncakeFeatureStore(store=backend, store_id="run0")
    adapters = [_adapter(store, _StubCaptureServer(backend)) for _ in range(servers)]
    channel = StreamingRefChannel(str(tmp_path / "refs.jsonl"))
    prompts = prepare(source(tmp_path / "raw.jsonl", 41), options(tmp_path))
    prompts.ordered = servers == 1
    workers, drive = _build(
        adapters,
        prompts,
        store,
        channel,
        lease=2,
        prompt_epochs=2,
        prompt_seed=42,
        prompt_skip=skip,
        ordered_prompts=prompts.ordered,
    )
    controller = workers[0].controller
    with patch.object(controller, "ingest_prompts", wraps=controller.ingest_prompts) as ingest:
        assert drive() == 2 * len(prompts) - skip
        assert max(len(c.args[0]) for c in ingest.call_args_list) <= servers * 2
    actual = [ref.source_task_id for ref in _published_refs(channel.path)]
    expected = [
        p["task_id"]
        for epoch in range(2)
        for p in _epoch_online_prompts(list(prompts), epoch, 2, seed=42)
    ][skip:]
    assert sorted(actual) == sorted(expected)
    if servers == 1:
        assert actual == expected


def test_prepare_cli_and_import_legacy_shards(tmp_path):
    from specforge.cli import main
    from specforge.config import load_config
    from specforge.application import resolve_run
    from specforge.training.assembly import _prepare_prompts
    from specforge.data.prompt_cache import CachedPrompts

    path = tmp_path / "raw.jsonl"
    with path.open("w") as out:
        for i in range(25):
            print(json.dumps({"text": f"<|im_start|>assistant\n{i} " + "answer " * i}), file=out)
    config = "examples/configs/qwen3-8b-dspark-1server-dp7-disaggregated.yaml"
    options = [
        "data.train_data_path=" + json.dumps([str(path)]),
        f"data.cache_dir={tmp_path}/cache",
        "data.build_dataset_num_proc=2",
        "data.is_preformatted=true",
        "data.max_prompts=0",
    ]
    cfg = load_config(config, options)
    algorithm = resolve_run(cfg).algorithm

    def read():
        return _prepare_prompts(
            cfg, tokenizer(), algorithm=algorithm, draft_config=SimpleNamespace(block_size=7)
        )

    cfg.data.mmap_prompts = False
    eager = read()
    cfg.data.mmap_prompts = True
    assert len(eager) > 0
    args = ["train", "--prepare-only", "-c", config, *options]
    with (
        patch("specforge.training.assembly._load_input_tools", side_effect=lambda *a: tokenizer()),
        patch("specforge.launch_plan.build_launch_plan", side_effect=AssertionError("launched")),
        patch("datasets.load_dataset", side_effect=AssertionError("re-tokenized")),
    ):
        assert main(args[:2] + ["--import-legacy-cache"] + args[2:]) == 0
        cfg.model.draft_model_config = "configs/qwen3-8b-dspark-markov-engram-10x-table.json"
        cached = read()
        assert isinstance(cached, CachedPrompts)
        assert cached[:] == eager
        assert main(args) == 0
    cfg.data.cache_dir = str(tmp_path / "fresh")
    fresh = read()
    assert fresh.fingerprint == cached.fingerprint
    assert fresh[:] == eager


@pytest.mark.parametrize("last_only", [False, True])
def test_mask_spans_ignore_tokens_and_last_turn_truncation(last_only):
    from specforge.data.parse import GeneralParser
    from specforge.data.template import TEMPLATE_REGISTRY

    tok = tokenizer()
    template = TEMPLATE_REGISTRY.get("qwen").model_copy(update={"ignore_token": ["17"]})
    parser = GeneralParser(tok, template)
    text = (
        "<|im_start|>assistant\n12 17 13<|im_end|>\n"
        "<|im_start|>user\n14<|im_end|>\n"
        "<|im_start|>assistant\n15 17 16<|im_end|>\n"
    )
    ids, mask = parser.parse(
        text, max_length=14 if last_only else 128, preformatted=True, train_only_last_turn=last_only
    )
    # The parser includes the end-of-turn marker in the supervised span.
    expected = tok.encode("15 16<|im_end|>\n", add_special_tokens=False)
    if not last_only:
        expected = tok.encode("12 13<|im_end|>\n", add_special_tokens=False) + expected
    assert ids[mask.bool()].tolist() == expected


def test_missing_import_never_publishes_a_partial_source(tmp_path):
    raw = source(tmp_path / "raw.jsonl", 3)
    data = options(tmp_path, workers=2)
    with pytest.raises(FileNotFoundError, match="Missing legacy shard"):
        prepare_cached_prompts(
            [raw],
            tokenizer(),
            data=data,
            min_loss_tokens=2,
            target_model="target",
            legacy_key="not-built",
        )
    assert not list((tmp_path / "cache/online-prompts").glob("*/manifest.json"))


def test_late_read_failure_propagates_to_capture_channel(tmp_path):
    from tests.test_runtime.test_disagg_multiserver import (
        _FakeMooncakeStore,
        _StubCaptureServer,
        MooncakeFeatureStore,
        StreamingRefChannel,
        _adapter,
        _build,
    )

    backend = _FakeMooncakeStore()
    store = MooncakeFeatureStore(store=backend, store_id="run0")
    channel = StreamingRefChannel(str(tmp_path / "refs.jsonl"))
    prompts = prepare(source(tmp_path / "raw.jsonl", 21), options(tmp_path))
    adapter = _adapter(store, _StubCaptureServer(backend))
    _, drive = _build([adapter], prompts, store, channel, lease=2)
    shard = prompts.shards[0]
    read = shard.payload
    seen = []

    def fail_after_first_batch(row):
        if len(seen) == 2:
            raise ValueError("bad cache row")
        seen.append(row)
        return read(row)

    with patch.object(shard, "payload", side_effect=fail_after_first_batch):
        with pytest.raises(ValueError, match="bad cache row"):
            drive()
    assert (tmp_path / "refs.jsonl.failed").is_file()


def test_parallel_resume_filters_mmap_by_original_row(tmp_path):
    from specforge.data.prompt_stream import PromptEpoch
    from specforge.training.online_resume import PLAN_KEY, PROGRESS_KEY, PromptProgress

    prompts = prepare(source(tmp_path / "raw.jsonl", 41), options(tmp_path))
    plan = prompt_plan(prompts, seed=42, epochs=1, dp_size=2, batch_size=1, accumulation_steps=2)
    plan["capture_mode"] = "unordered"
    initial = PromptProgress(plan, run_id="first")
    original = PromptEpoch(prompts, 0, 1, 42, progress=initial)
    done = {original[i]["task_id"] for i in (1, 3, 6, 9)}
    initial.record([f"first:{key}" for key in done])
    state = dict(global_step=1, epoch=0, epoch_batch=2, epoch_samples=2,
                 world_size=2, batch_size=1, accumulation_steps=2)
    state.update({PLAN_KEY: plan, PROGRESS_KEY: initial.bits})
    rebuilt = PromptEpoch(prompts, 0, 1, 42, progress=PromptProgress(plan, state))
    assert list(rebuilt) == [row for row in original if row["task_id"] not in done]


def test_native_dflash_prepare_and_reuse(tmp_path):
    from specforge.application import resolve_run
    from specforge.cli import main
    from specforge.config import load_config
    from specforge.data.prompt_cache import CachedPrompts
    from specforge.training.assembly import _prepare_prompts

    config = "examples/configs/qwen3-4b-dspark-1server-dp7-disaggregated.yaml"
    path = tmp_path / "native.jsonl"
    with path.open("w") as out:
        for i in (5, 20, 40, 80):
            print(json.dumps({"text": f"<|im_start|>assistant\n{i} " + "answer " * i}), file=out)
    options = [
        "training.strategy=dflash", "model.draft_model_config=configs/qwen3-4b-dflash.json",
        "model.draft_block_size=8", f"data.train_data_path={path}",
        f"data.cache_dir={tmp_path}/cache", "data.build_dataset_num_proc=1",
        "data.is_preformatted=true", "data.max_prompts=0",
    ]
    cfg = load_config(config, options)
    algorithm = resolve_run(cfg).algorithm

    def read():
        return _prepare_prompts(
            cfg, tokenizer(), algorithm=algorithm, draft_config=SimpleNamespace(block_size=8)
        )

    cfg.data.mmap_prompts = False
    eager = read()
    assert eager
    cfg.data.mmap_prompts = True
    with patch("specforge.training.assembly._load_input_tools", return_value=tokenizer()):
        assert main(["train", "--prepare-only", "-c", config, *options]) == 0
    with patch("datasets.load_dataset", side_effect=AssertionError("cache miss")):
        cached = read()
    assert isinstance(cached, CachedPrompts)
    assert cached[:] == eager
