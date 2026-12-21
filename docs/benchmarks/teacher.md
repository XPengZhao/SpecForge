# Benchmark the online Teacher

Run from the repository root in the online training environment. The default
Qwen3-8B DSpark recipe starts SGLang on GPU 0. No Student, optimizer or
distributed training processes are started. Stop any training job using the
same GPU or ports first. Capture requires the existing SpecForge SGLang
patch. The full path also requires Mooncake and its master executable.

## Quick comparison

Use a shuffled training file. The benchmark uses the training tokenizer,
template, length limit and loss-mask filtering. Every case replays the same
ordered prefix of valid samples, including the same warmup. It prepares up to
twice the required number of records to allow for filtering.

```bash
cd "$HOME/SpecForge"
source .venv/bin/activate
DATA="$HOME/datasets/qwen3-8b-opb-belle-profile-35k-seed42.jsonl"

python -m specforge.benchmarks.teacher \
  --model /data1/models/Qwen3-8B --data "$DATA" \
  --output "$HOME/outputs/teacher-$(date +%Y%m%d-%H%M%S)" \
  --prefill-tokens 16384 --mem-fraction-static 0.7 \
  --lease 128 --warmup 1 --batches 2
```

| Mode | Work included |
| --- | --- |
| `prefill` | SGLang without capture hooks, greedy generation of one token |
| `capture` | Capture auxiliary and final hidden states, stage on host, request no stored features |
| `mooncake` | Same capture with training feature writes, including IDs and loss masks for DSpark |

The last two modes share a capture-enabled server for each budget. Only the
full path needs a master. Each lease is one batched HTTP request. Timing
includes constructing the payload, HTTP, server work and parsing the response.
It excludes service startup, data preparation, warmup and response validation.
Differences between modes include serialization and scheduling effects.
They do not isolate GPU kernels or raw memory bandwidth. No trainer reads or
acknowledges the data, so the results estimate supply capacity without backpressure.

## Sweep the full path at training concurrency

```bash
python -m specforge.benchmarks.teacher \
  --model /data1/models/Qwen3-8B --data "$DATA" \
  --output "$HOME/outputs/teacher-sweep-$(date +%Y%m%d-%H%M%S)" \
  --modes mooncake --prefill-tokens 16384 32768 65536 \
  --lease 512 --max-running-requests 512 --mem-fraction-static 0.7 \
  --warmup 1 --batches 2 \
  --set deployment.disaggregated.managed_local.mooncake.global_segment_size_bytes=549755813888
```

Omit `--modes` to compare all three modes at every budget. Omit the segment
override to inherit the recipe's 160 GiB. Each budget gets a fresh master.
All writes, including warmup, stay pinned until shutdown. Leave room for
allocation overhead beyond the estimated payload size. Large prefill budgets
may exceed GPU memory. If a case fails, the run stops and earlier summaries
remain available. Use a new output directory and select only the cases to retry.

Read `summary.json` for aggregate input tokens/s, samples/s and median lease
latency. Rates divide total measured work by total measured time. Per-batch
records including warmup are in `batches.jsonl`, parameters in `settings.json`
and service logs in `<budget>-<server>/logs/`. Compare the full path in
samples/s with Student demand on the same length distribution. Confirm the
winning budget in training with e.g. `model.sglang_max_prefill_tokens=32768`.
Leaving this override unset preserves SGLang's default.

## Compare batch and per-request transfers

Reapply `bash scripts/apply_sglang_spec_capture_patch.sh` in the server
environment after upgrading SpecForge, before starting a new server.
Use `SPEC_CAPTURE_BATCH_LAST_HIDDEN=0` for a per-request D2H baseline.
