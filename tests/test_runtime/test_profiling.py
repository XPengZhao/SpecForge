# coding=utf-8
"""Typed profiler-window lifecycle for the unified trainer."""

import json
import tempfile
from pathlib import Path
import unittest
from unittest import mock

from specforge.training.profiling import (
    ProfilingOptions, StepProfiler, record_draft_positions, region,
)


class _FakeProfiler:
    def __init__(self):
        self.started = 0
        self.stopped = 0
        self.exported = []

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def export_chrome_trace(self, path):
        self.exported.append(path)


class ProfilingTest(unittest.TestCase):
    def test_cuda_memory_peaks_span_one_log_interval(self):
        from specforge.training.assembly import _logger

        gib = 1 << 30
        with (
            tempfile.TemporaryDirectory() as output_dir,
            mock.patch("torch.cuda.is_initialized", return_value=True),
            mock.patch("torch.cuda.current_device", return_value=3),
            mock.patch("torch.cuda.reset_peak_memory_stats") as reset,
            mock.patch("torch.cuda.max_memory_allocated", side_effect=[gib * 1.5, gib]) as allocated,
            mock.patch("torch.cuda.max_memory_reserved", side_effect=[3 * gib, 2 * gib]) as reserved,
        ):
            profiler = StepProfiler(ProfilingOptions(timing=True), output_dir=output_dir)
            for step in (0, 0, 1, 1):
                profiler.before_micro_step(step)
            reset.assert_called_once_with(3)
            allocated.assert_not_called()
            reserved.assert_not_called()
            first = profiler.timing_summary(2, 2, 1)
            allocated.assert_called_once_with(3)
            reserved.assert_called_once_with(3)
            self.assertEqual(first["perf/peak_allocated_gib"], 1.5)
            self.assertEqual(first["perf/peak_reserved_gib"], 3)
            with mock.patch.dict("os.environ", RANK="0"), mock.patch("builtins.print") as log:
                _logger(first, 2)
            self.assertIn("peak_allocated=1.50 GiB", log.call_args.args[0])
            self.assertIn("peak_reserved=3.00 GiB", log.call_args.args[0])
            profiler.before_micro_step(2)
            self.assertEqual(reset.call_args_list, [mock.call(3), mock.call(3)])
            profiler.timing_summary(3, 1, 1)
            path, = Path(output_dir).glob("timing_rank*.jsonl")
            rows = [json.loads(row) for row in path.read_text().splitlines()]
            self.assertEqual([r["peak_allocated_gib"] for r in rows], [1.5, 1])
            self.assertEqual([r["peak_reserved_gib"] for r in rows], [3, 2])

    def test_memory_stats_skip_cpu_and_disabled_timing(self):
        for timing, initialized in [(False, True), (True, False)]:
            with (
                tempfile.TemporaryDirectory() as output_dir,
                mock.patch("torch.cuda.is_initialized", return_value=initialized),
                mock.patch("torch.cuda.reset_peak_memory_stats") as reset,
            ):
                profiler = StepProfiler(ProfilingOptions(timing=timing), output_dir=output_dir)
                profiler.before_micro_step(0)
                result = profiler.timing_summary(1, 1, 1)
                reset.assert_not_called()
                self.assertNotIn("perf/peak_allocated_gib", result)
                self.assertNotIn("perf/peak_reserved_gib", result)

    def test_draft_utilization_weights_slots_and_resets(self):
        import torch
        from specforge.training.assembly import _logger

        with tempfile.TemporaryDirectory() as output_dir:
            profiler = StepProfiler(ProfilingOptions(timing=True), output_dir=output_dir)
            record_draft_positions(torch.tensor([1, 1]), 1)  # outside training
            with profiler.activate():
                record_draft_positions(torch.tensor([3, 2]), 3)
                record_draft_positions(torch.tensor([0, 0]), 1)
            actual = profiler.timing_summary(1, 1, 1)
            self.assertEqual(actual["perf/valid_anchor_pct"], 75)
            self.assertEqual(actual["perf/valid_position_pct"], 62.5)
            with mock.patch.dict("os.environ", RANK="0"), mock.patch("builtins.print") as log:
                _logger(actual, 1)
            self.assertIn("valid_anchors=75.0%", log.call_args.args[0])
            self.assertIn("valid_positions=62.5%", log.call_args.args[0])
            self.assertNotIn("perf/valid_anchor_pct", profiler.timing_summary(2, 1, 1))
            path, = Path(output_dir).glob("timing_rank*.jsonl")
            row = json.loads(path.read_text().splitlines()[0])
            self.assertEqual(row["valid_position_pct"], 62.5)

    def test_accumulated_times_and_deferred_cuda_events(self):
        with tempfile.TemporaryDirectory() as output_dir:
            profiler = StepProfiler(ProfilingOptions(timing=True), output_dir=output_dir)
            events = [mock.Mock() for _ in range(6)]
            for event, ms in zip(events[::2], (5, 9, 3)):
                event.elapsed_time.return_value = ms
            with (
                mock.patch("torch.cuda.is_initialized", return_value=True),
                mock.patch("torch.cuda.Event", side_effect=events),
                mock.patch("specforge.training.profiling.time.perf_counter",
                           side_effect=[0, .01, .02, .025, .03, .04]),
                profiler.activate(),
            ):
                profiler.add_samples(8)
                with region("data_fetch", timed=True):
                    pass
                with region("forward_loss", timed=True):
                    with region("loss", timed=True):
                        pass
                for event in events:
                    event.synchronize.assert_not_called()
            result = profiler.timing_summary(2, 2, .05)
            events[3].synchronize.assert_called_once()
            self.assertEqual(result["perf/forward_stream_ms"], 3)
            self.assertEqual(result["perf/loss_stream_ms"], 1.5)
            self.assertEqual(result["perf/fetch_host_pct"], 20)
            self.assertEqual(result["perf/fetch_stream_pct"], 10)
            self.assertEqual(result["perf/samples_per_s_per_rank"], 160)
            self.assertNotIn("perf/forward_stream_ms", profiler.timing_summary(3, 1, .1))
            path, = Path(output_dir).glob("timing_rank*.jsonl")
            self.assertEqual([json.loads(row)["step"] for row in path.read_text().splitlines()], [2, 3])

    def test_disabled_does_not_record_or_write(self):
        with tempfile.TemporaryDirectory() as output_dir:
            profiler = StepProfiler(ProfilingOptions(), output_dir=output_dir)
            with mock.patch("torch.cuda.Event") as event, profiler.activate():
                with region("data_fetch", timed=True):
                    pass
                event.assert_not_called()
            self.assertEqual(profiler.timing_summary(1, 1, 1), {})
            self.assertEqual(list(Path(output_dir).iterdir()), [])

    def test_window_starts_before_requested_step_and_exports_after_length(self):
        fake = _FakeProfiler()
        with tempfile.TemporaryDirectory() as output_dir:
            profiler = StepProfiler(
                ProfilingOptions(
                    enabled=True,
                    start_step=2,
                    num_steps=3,
                    record_shapes=True,
                ),
                output_dir=output_dir,
            )
            with (
                mock.patch("torch.cuda.is_available", return_value=False),
                mock.patch("torch.profiler.profile", return_value=fake) as build,
            ):
                profiler.before_micro_step(1)
                profiler.before_micro_step(2)
                profiler.before_micro_step(2)
                profiler.after_optimizer_step(4)
                self.assertEqual(fake.stopped, 0)
                profiler.after_optimizer_step(5)

        self.assertEqual(fake.started, 1)
        self.assertEqual(fake.stopped, 1)
        self.assertEqual(len(fake.exported), 1)
        self.assertEqual(profiler.output_path, fake.exported[0])
        self.assertIn("profile_rank", profiler.output_path)
        self.assertTrue(build.call_args.kwargs["record_shapes"])

    def test_close_exports_a_partial_window_exactly_once(self):
        fake = _FakeProfiler()
        with tempfile.TemporaryDirectory() as output_dir:
            profiler = StepProfiler(
                ProfilingOptions(enabled=True, start_step=0, num_steps=4),
                output_dir=output_dir,
            )
            with (
                mock.patch("torch.cuda.is_available", return_value=False),
                mock.patch("torch.profiler.profile", return_value=fake),
            ):
                profiler.before_micro_step(0)
                profiler.close(1)
                profiler.close(1)

        self.assertEqual(fake.started, 1)
        self.assertEqual(fake.stopped, 1)
        self.assertEqual(len(fake.exported), 1)

    def test_resume_inside_window_profiles_the_remaining_steps(self):
        fake = _FakeProfiler()
        with tempfile.TemporaryDirectory() as output_dir:
            profiler = StepProfiler(
                ProfilingOptions(enabled=True, start_step=2, num_steps=4),
                output_dir=output_dir,
            )
            with (
                mock.patch("torch.cuda.is_available", return_value=False),
                mock.patch("torch.profiler.profile", return_value=fake),
            ):
                profiler.before_micro_step(4)
                profiler.after_optimizer_step(6)

        self.assertEqual(fake.started, 1)
        self.assertEqual(fake.stopped, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
