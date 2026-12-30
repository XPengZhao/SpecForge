# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Step-scoped PyTorch profiling for the canonical training lifecycle."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProfilingOptions:
    """A profiler window expressed in completed optimizer steps."""

    enabled: bool = False
    start_step: int = 30
    num_steps: int = 4
    record_shapes: bool = False
    timing: bool = False

    def __post_init__(self) -> None:
        if self.start_step < 0:
            raise ValueError("profiling start_step must be >= 0")
        if self.num_steps < 1:
            raise ValueError("profiling num_steps must be >= 1")


# Only the active training microbatch contributes. Evaluation and other threads
# must not contribute to a training window, even if they share the same model.
_active = ContextVar("training_profiler", default=None)
_noop = nullcontext()


def region(name: str, *, timed: bool = False):
    """Trace a named range. Only coarse phases also allocate timing events."""
    profiler = _active.get()
    if profiler is None:
        return _noop
    if timed and profiler.options.timing:
        return profiler.measure(name)
    return profiler.trace(name)


def record_draft_positions(position_count, anchors: int, *, prediction_mask=None) -> None:
    """Reuse the per-position accuracy denominators without a device sync."""
    profiler = _active.get()
    if profiler is not None and profiler.options.timing:
        if prediction_mask is not None:
            # Native DFlash masks may have gaps after the known anchor.
            profiler._anchor_counts.append(prediction_mask.detach().ne(0).any(-1).sum())
        profiler._position_counts.append(position_count.detach())
        profiler._anchor_slots += anchors


def record_context_rows(projected: int, dense: int) -> None:
    profiler = _active.get()
    if profiler is not None and profiler.options.timing:
        profiler._context_projected += projected
        profiler._context_dense += dense


def _rank():
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


class StepProfiler:
    """Start/stop one profiler window without leaking it across ``fit``."""

    def __init__(
        self,
        options: ProfilingOptions,
        *,
        output_dir: str,
        trace_path: Optional[str] = None,
    ) -> None:
        self.options = options
        self.output_dir = output_dir
        self._profiler: Optional[Any] = None
        self._done = False
        self._trace_path = trace_path
        self.output_path: Optional[str] = None

        self._host_ms = defaultdict(float)
        self._events = []
        self._samples = 0
        self._position_counts = []
        self._anchor_counts = []
        self._anchor_slots = 0
        self._context_projected = self._context_dense = 0
        self._peak_device: Optional[int] = None

    def activate(self):
        if not self.options.timing and self._profiler is None:
            return _noop
        return self._activate()

    @contextmanager
    def _activate(self):
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    def trace(self, name):
        if self._profiler is None:
            return _noop
        from torch.profiler import record_function

        return record_function("dspark/" + name)

    @contextmanager
    def measure(self, name):
        import torch

        with self.trace(name):
            if torch.cuda.is_initialized():
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
            else:
                start = None
            before = time.perf_counter()
            yield
            self._host_ms[name] += (time.perf_counter() - before) * 1000
            if start is not None:
                end.record()
                self._events.append((name, start, end))

    def add_samples(self, count):
        if self.options.timing:
            self._samples += count

    def timing_summary(self, step, steps, seconds):
        """Drain one log interval, normalizing accumulated phases per update."""
        if not self.options.timing or not steps or seconds <= 0:
            return {}
        values = {
            "step_ms": seconds * 1000 / steps,
            "samples_per_s_per_rank": self._samples / seconds,
            "fetch_host_pct": 100 * self._host_ms["data_fetch"] / (seconds * 1000),
            "trace_active": int(
                self.options.enabled and step > self.options.start_step
                and step - steps < self.options.start_step + self.options.num_steps
            ),
        }
        for name, ms in self._host_ms.items():
            values[name + "_host_ms"] = ms / steps
        if self._events:
            # Read events only at log boundaries. No per-microbatch barrier.
            self._events[-1][2].synchronize()
            stream_ms = defaultdict(float)
            for name, start, end in self._events:
                stream_ms[name] += start.elapsed_time(end)
            for name, ms in stream_ms.items():
                values[name + "_stream_ms"] = ms / steps
            values["fetch_stream_pct"] = 100 * stream_ms["data_fetch"] / (seconds * 1000)
        for clock in ("host", "stream"):
            # DSpark's loss range nests inside the strategy's forward_loss.
            if f"loss_{clock}_ms" in values and f"forward_loss_{clock}_ms" in values:
                values[f"forward_{clock}_ms"] = (
                    values.pop(f"forward_loss_{clock}_ms") - values[f"loss_{clock}_ms"]
                )
        if self._peak_device is not None:
            import torch

            device = self._peak_device
            values["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / (1 << 30)
            values["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / (1 << 30)
            self._peak_device = None
        if self._position_counts:
            import torch

            # Only DSpark has prefix-closed labels. Native DFlash counts
            # any supervised prediction and excludes the anchor position.
            counts = torch.stack(self._position_counts).sum(0).cpu().tolist()
            if self._anchor_slots and counts:
                valid = torch.stack(self._anchor_counts).sum().item() if self._anchor_counts else counts[0]
                values["valid_anchor_pct"] = 100 * valid / self._anchor_slots
                values["valid_position_pct"] = 100 * sum(counts) / (
                    self._anchor_slots * len(counts)
                )
            self._position_counts.clear()
            self._anchor_counts.clear()
            self._anchor_slots = 0
        if self._context_dense:
            values["context_projected"] = self._context_projected
            values["context_dense"] = self._context_dense
            self._context_projected = self._context_dense = 0
        self._host_ms.clear()
        self._events.clear()
        self._samples = 0
        # Keep skew visible without adding a collective to the training loop.
        os.makedirs(self.output_dir, exist_ok=True)
        rank = _rank()
        path = os.path.join(self.output_dir, f"timing_rank{rank}.jsonl")
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(step=step, steps=steps, **values)) + "\n")
        return {"perf/" + key: round(value, 3) for key, value in values.items()}

    def before_micro_step(self, completed_steps: int) -> None:
        """Start before the first micro-step of the requested optimizer step."""
        # Keep the peak across gradient accumulation and all updates in one
        # logging window. Reset after setup, immediately before the first fetch.
        if self.options.timing and self._peak_device is None:
            import torch

            if torch.cuda.is_initialized():
                self._peak_device = torch.cuda.current_device()
                torch.cuda.reset_peak_memory_stats(self._peak_device)
        if (
            not self.options.enabled
            or self._done
            or self._profiler is not None
            or completed_steps < self.options.start_step
            or completed_steps >= self.options.start_step + self.options.num_steps
        ):
            return

        import torch
        import torch.profiler as torch_profiler

        activities = [torch_profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch_profiler.ProfilerActivity.CUDA)
        self._profiler = torch_profiler.profile(
            activities=activities,
            with_stack=True,
            record_shapes=self.options.record_shapes,
        )
        self._profiler.start()
        logger.info("training profiler started at optimizer step %d", completed_steps)

    def after_optimizer_step(self, completed_steps: int) -> None:
        """Export after ``num_steps`` complete optimizer updates."""
        if self._profiler is None:
            return
        end_step = self.options.start_step + self.options.num_steps
        if completed_steps < end_step:
            return
        self._stop_and_export(completed_steps)

    def close(self, completed_steps: int) -> None:
        """Stop an active partial window when training exits early or fails."""
        if self._profiler is not None:
            self._stop_and_export(completed_steps)

    def _stop_and_export(self, completed_steps: int) -> None:
        profiler, self._profiler = self._profiler, None
        if profiler is None:
            return
        profiler.stop()
        os.makedirs(self.output_dir, exist_ok=True)
        rank = _rank()
        self.output_path = self._trace_path or os.path.join(
            self.output_dir, f"profile_rank{rank}_{time.time_ns()}.trace.json.gz"
        )
        os.makedirs(os.path.dirname(os.path.abspath(self.output_path)), exist_ok=True)
        profiler.export_chrome_trace(self.output_path)
        self._done = True
        logger.info(
            "training profiler stopped at optimizer step %d: %s",
            completed_steps,
            self.output_path,
        )


__all__ = ["ProfilingOptions", "StepProfiler", "record_draft_positions", "region"]
