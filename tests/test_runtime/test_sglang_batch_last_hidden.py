"""Exercise the actual sink shipped in the pinned SGLang patch without a server."""

from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def sink(monkeypatch):
    patch = (
        Path(__file__).resolve().parents[2]
        / "patches/sglang/v0.5.14/spec-capture.patch"
    )
    # The sink is a new, self-contained Python file in this patch.
    lines = patch.read_text().split(
        "+++ b/python/sglang/srt/spec_capture_sink.py\n", 1
    )[1]
    source = "\n".join(
        line[1:] for line in lines.split("\ndiff --git ", 1)[0].splitlines()[1:]
    )
    module = ModuleType("spec_capture_sink")
    exec(compile(source, str(patch), "exec"), module.__dict__)
    monkeypatch.delenv("SPEC_CAPTURE_SYNC_COPY", raising=False)
    monkeypatch.delenv("SPEC_CAPTURE_BATCH_LAST_HIDDEN", raising=False)
    return module


def test_batch_one_copy_and_wait_before_cpu_views(sink):
    hidden = Mock(is_cuda=True)
    rows = torch.arange(30).reshape(6, 5)
    staging = Mock(_outstanding=rows.nbytes)
    event = Mock()
    staged = sink.StagedCapture(rows, event, hidden, staging, rows.nbytes)
    staging.stage.return_value = staged
    sink._STAGING = staging
    copied = sink.batch_last_hidden(hidden)
    staging.stage.assert_called_once_with(hidden)
    event.synchronize.assert_called_once_with()
    assert staged.gpu_ref is None
    assert staging._outstanding == 0
    assert copied is rows
    assert sink.batch_last_hidden(copied) is copied
    staging.stage.assert_called_once()


def test_batch_falls_back_to_request_slices(sink, monkeypatch):
    hidden = Mock(is_cuda=True)
    staging = Mock()
    monkeypatch.setenv("SPEC_CAPTURE_SYNC_COPY", "1")
    assert sink.batch_last_hidden(hidden) is hidden
    sink._STAGING = staging
    monkeypatch.setenv("SPEC_CAPTURE_BATCH_LAST_HIDDEN", "0")
    assert sink.batch_last_hidden(hidden) is hidden
    staging.stage.assert_not_called()
    monkeypatch.setenv("SPEC_CAPTURE_BATCH_LAST_HIDDEN", "1")
    staging.stage.return_value = None
    assert sink.batch_last_hidden(hidden) is hidden
    staging.stage.side_effect = RuntimeError("pinned memory unavailable")
    assert sink.batch_last_hidden(hidden) is hidden


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batch_cuda_matches_per_request_copies(sink):
    hidden = torch.randn(511, 4096, device="cuda", dtype=torch.bfloat16)
    packed = sink.batch_last_hidden(hidden)
    assert packed.is_pinned()
    for view, request in zip(packed.split([17, 420, 74]), hidden.split([17, 420, 74])):
        torch.testing.assert_close(view, request.cpu(), rtol=0, atol=0)
    assert sink.get_staging()._outstanding == 0
