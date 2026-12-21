"""CPU coverage of the Teacher benchmark and the managed service arguments."""

import json
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from specforge.benchmarks import teacher as bench
from specforge.training import capture_contract


def options(tmp_path, *extra):
    return bench.parse_args(
        [
            "--model",
            "target",
            "--data",
            "train.jsonl",
            "--output",
            str(tmp_path / "run"),
            "--lease",
            "2",
            "--warmup",
            "1",
            "--batches",
            "2",
            "--mem-fraction-static",
            "0.7",
            *extra,
        ]
    )


@pytest.fixture
def replay(monkeypatch):
    contract = capture_contract.ServerCaptureContract(
        "dflash", (1, 9, 17, 25, 33), 4096, 151936, 151936
    )
    monkeypatch.setattr(
        capture_contract, "resolve_server_capture_contract", lambda *a, **kw: contract
    )
    monkeypatch.setattr(
        bench,
        "prepare",
        lambda cfg, alg, count: [
            dict(input_ids=[i] * i, loss_mask=[1] * i) for i in range(1, count + 1)
        ],
    )
    starts, requests = [], []

    @contextmanager
    def running(services, ports):
        starts.append(services)
        yield

    def post(url, json_body, timeout):
        requests.append(json_body)
        rows = []
        for i, ids in enumerate(json_body["input_ids"]):
            meta = {"prompt_tokens": len(ids), "finish_reason": {"type": "length"}}
            if "spec_capture" in json_body:
                spec = json_body["spec_capture"][i]
                features = list(spec["features"].values()) + [
                    x["name"] for x in spec["passthrough"]
                ]
                meta["spec_capture"] = dict(
                    sample_id=spec["sample_id"],
                    features={name: {"shape": [1, len(ids)]} for name in features},
                )
            rows.append({"meta_info": meta})
        return rows

    monkeypatch.setattr(bench, "running", running)
    monkeypatch.setattr(bench, "_default_post", post)
    return starts, requests


def test_sweep(tmp_path, replay, monkeypatch):
    args = options(tmp_path)
    starts, requests = replay
    ticks = iter([0, 100, 101, 102, 103, 106] * 9)
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(ticks))
    bench.run(args)
    assert len(starts) == 6
    for j, services in enumerate(starts):
        argv = services[-1].command.argv
        assert ("--enable-spec-capture" in argv) == bool(j % 2)
        assert len(services) == 1 + j % 2
        assert argv[argv.index("--max-prefill-tokens") + 1] == str(
            args.prefill_tokens[j // 2]
        )
        assert argv[argv.index("--mem-fraction-static") + 1] == "0.7"
        assert argv[argv.index("--max-running-requests") + 1] == "512"
    assert len(requests) == 27
    assert all(
        r["input_ids"] == requests[i % 3]["input_ids"] for i, r in enumerate(requests)
    )
    assert "spec_capture" not in requests[0]
    assert requests[3]["spec_capture"][0]["features"] == {}
    assert requests[3]["spec_capture"][0]["passthrough"] == []
    full = requests[6]["spec_capture"][0]
    assert set(full["features"]) == {"aux", "last_hidden"}
    assert [x["name"] for x in full["passthrough"]] == ["input_ids", "loss_mask"]
    rows = json.loads((args.output / "summary.json").read_text())
    assert len(rows) == 9
    assert all(
        r["tokens"] == 18 and r["tokens_per_s"] == 4.5 and r["samples_per_s"] == 1
        for r in rows
    )
    assert len((args.output / "batches.jsonl").read_text().splitlines()) == 27


def test_capture_only_without_master(tmp_path, replay):
    starts, _ = replay
    bench.run(options(tmp_path, "--modes", "capture", "--prefill-tokens", "16384"))
    assert len(starts) == len(starts[0]) == 1
    assert "--enable-spec-capture" in starts[0][0].command.argv


def test_failure_preserves_previous_results(tmp_path, replay, monkeypatch):
    args = options(tmp_path)
    post = bench._default_post

    def broken(url, json_body, timeout):
        if "spec_capture" in json_body:
            raise TimeoutError
        return post(url, json_body, timeout)

    monkeypatch.setattr(bench, "_default_post", broken)
    with pytest.raises(TimeoutError):
        bench.run(args)
    assert [
        r["mode"] for r in json.loads((args.output / "summary.json").read_text())
    ] == ["prefill"]


@pytest.mark.parametrize(
    "meta",
    [
        {"prompt_tokens": 0},
        {"prompt_tokens": 1, "finish_reason": {"type": "abort"}},
        {"prompt_tokens": 1},
        {"prompt_tokens": 1, "spec_capture": {"sample_id": "x", "error": "put failed"}},
        {"prompt_tokens": 1, "spec_capture": {"sample_id": "x", "features": {}}},
    ],
)
def test_bad_response(meta):
    spec = dict(sample_id="x", features={"aux": "hidden_states"}, passthrough=[])
    with pytest.raises(RuntimeError):
        bench.validate(
            {"input_ids": [[2]], "spec_capture": [spec]}, [{"meta_info": meta}]
        )


def test_cleanup_on_startup_failure(tmp_path, monkeypatch):
    child = Mock()
    service = Mock(log_path=str(tmp_path / "server.log"))
    stop = Mock()
    monkeypatch.setattr(bench, "_spawn_service", Mock(return_value=child))
    monkeypatch.setattr(bench, "_wait_for_service", Mock(side_effect=TimeoutError))
    monkeypatch.setattr(bench, "_stop_services", stop)
    with pytest.raises(TimeoutError):
        with bench.running([service], []):
            pytest.fail("unready server was used")
    stop.assert_called_once_with([(service, child)], grace_s=5)


def test_capacity_check_includes_warmup(tmp_path, replay):
    args = options(
        tmp_path,
        "--set",
        "deployment.disaggregated.managed_local.mooncake.global_segment_size_bytes=950000",
    )
    with pytest.raises(ValueError, match="segment too small"):
        bench.run(args)
    assert not replay[0]
