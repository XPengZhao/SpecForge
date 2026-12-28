# DSpark acceptance on SWE-bench agent trajectories

Use an existing JSONL export with one recorded conversation per line. The evaluator
measures speculative acceptance. It does not run a coding agent, invoke tools, execute
generated code, or score issue resolution. The raw issue descriptions alone do not
contain the agent histories needed for this experiment.

## Input

Use OpenAI-style text messages in `messages` or `conversations`. An optional
`tools` array is passed to the target chat template. Example line:

```json
{"instance_id":"demo-1","messages":[{"role":"system","content":"Fix the failing test."},{"role":"user","content":"Inspect the parser."},{"role":"assistant","content":"I will read parser.py."},{"role":"user","content":"parser.py contains ..."},{"role":"assistant","content":"The parser needs ..."}]}
```

This example yields two prefixes. Each assistant turn following a user or tool
message is a candidate. Earlier replies remain in the history. The current
answer and later turns are excluded. For tools, use assistant `tool_calls`
and role `tool` for observations. Normalize framework-specific event logs
to this schema before running. Only use trajectories suitable for saving in
the sweep logs, which include the rendered token IDs and generated answers.

## Run

From the SpecForge checkout, with the local model and vLLM paths configured
as in the other sweep tasks:

```bash
python3 scripts/sweep_dspark_checkpoints.py \
  --datasets swebench --swebench-path "$HOME/datasets/swebench.jsonl" \
  --steps 46336 --modes greedy --per-request-mal \
  --max-model-len 32768 --concurrency 4 \
  --swebench-per-bucket 128 --swebench-max-tokens 1024
```

Use `--list` to check the selected exports. The step filter runs every matching
export. Use `--pattern` to narrow it down. The evaluator Python must have
Transformers and aiohttp. Request-level MAL requires a vLLM build with
`--per-request-spec-decode-metrics summary`. Omit `--per-request-mal` for
aggregate counters alone. Other sweep datasets can be included in the same run.

## Sampling and results

The sweep prepares token IDs once with the target tokenizer, thinking disabled.
Default inclusive upper bounds are 2048, 4096, 8192, 16384, 32768, 65536.
Override with `--swebench-bounds 4096 8192 16384`. The last reachable bound
is capped at the model context minus the output budget (31744 in the example).
Longer prefixes are skipped without truncation. Each nonempty bucket uses up
to 128 unique prompts by default, sampled uniformly over prefixes with
`--swebench-seed 42`. Longer agent traces can contribute multiple prefixes.
The original answers are never replayed as the generated answers.

The sweep root contains `swebench.json` and the sampled JSONL for each bucket.
All checkpoints and modes receive identical prefix IDs via `/v1/completions`.
Each bucket has its own counter snapshots and one `summary.jsonl` row per
checkpoint and mode. Compare the same `context_bucket` across checkpoints.
Check `num_prompts`, `mean_input_tokens`, `mal`, `pos-1` through `pos-7`,
and optionally `mal_per_request`. Length buckets may differ in task composition
and agent stage, so they alone cannot isolate the effect of increasing context.

## Count prefixes before a sweep

Run this on the same machine and Python environment as the evaluator to warm
the cache. This writes only the distribution to `swebench-stats.json` in the
output directory, including empty buckets. It does not load model weights.

```bash
"$HOME/vllm/.venv/bin/python" scripts/swebench_prefixes.py \
  "$HOME/datasets/swebench.jsonl" "$HOME/datasets/swebench-stats" /data1/models/Qwen3-4B \
  --bounds 2048 4096 8192 16384 32768 65536 131072 \
  --max-model-len 131072 --max-tokens 1024 --workers 16 --stats-only
```

The default is up to eight worker processes. Results are sampled in input order.
For supported Qwen tokenizers, repeated text fragments ending at isolated
`<|im_end|>` boundaries are encoded once per trajectory. Other tokenizers
use full chat-template tokenization. Fast tokenizers cache token IDs under
`~/.cache/specforge/swebench` per input line, tokenizer, template and library
versions. The cache contains recoverable conversation text. Changing bucket
bounds, output budget, sample count or seed reuses the token IDs. In the sweep
use `--swebench-workers`, `--swebench-cache-dir` or `--swebench-no-cache`.
The standalone equivalents are `--workers`, `--cache-dir` and `--no-cache`.
