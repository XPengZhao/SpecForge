# Qwen3-4B DSpark online training on eight GPUs

This recipe runs a frozen Qwen3-4B teacher on GPU 0 and DSpark training on
GPUs 1–7. Mooncake buffers a bounded window of features in host DRAM, so a full
hidden-state cache on SSD is unnecessary. The 1+7 split is a starting point,
not a measured throughput guarantee.

## Install and select inputs

Use the same checkout on the Linux GPU server. For CUDA 13.0, install the
repository dependencies and CUDA 13 Mooncake client in the active environment:

```bash
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install -e . --torch-backend=cu130 --prerelease=allow
uv pip install mooncake-transfer-engine-cuda13
bash scripts/apply_sglang_spec_capture_patch.sh
```

`mooncake_master` must be on PATH. See the
[installation guide](../get_started/installation.md) for environment setup.

DSpark accepts conversation JSONL directly. It does not require EAGLE3's
32,000-token vocabulary mapping or a separate preparation command. Point
`data.train_data_path` at your downloaded file; for example:

```bash
DATA_PATH="$HOME/datasets/open-perfectblend-qwen3-4b-regen/data/train.jsonl"
```

The file must have the conversation format supported by SpecForge, or
preformatted text with `data.is_preformatted=true`. The producer uses the Qwen
template to tokenize, truncate at 4,096 tokens, and construct response loss
masks. The saved responses are teacher-forced inputs; this does not regenerate
answers. Already-tokenized JSONL is also supported through `data.prompts_path`
with `data.train_data_path=`.

## Inspect and run

Run from the repository root. Inspect the plan:

```bash
specforge train \
  -c examples/configs/qwen3-4b-dspark-1server-dp7-disaggregated.yaml \
  data.train_data_path="$DATA_PATH" \
  --plan
```

The plan resolves model configuration, so Hugging Face access or cached model
files are needed. For a local target model, also pass
`model.target_model_path=/path/to/Qwen3-4B`.

Start with 20 optimizer steps and fresh attempt paths:

```bash
ATTEMPT=qwen3-4b-dspark-online-smoke-001
specforge train \
  -c examples/configs/qwen3-4b-dspark-1server-dp7-disaggregated.yaml \
  data.train_data_path="$DATA_PATH" \
  training.max_steps=20 training.save_interval=10 training.log_interval=1 \
  run_id="$ATTEMPT" output_dir="outputs/$ATTEMPT" \
  deployment.disaggregated.control_dir="outputs/$ATTEMPT/control" \
  deployment.disaggregated.consumer_state_dir="outputs/$ATTEMPT/consumer-state"
```

The supervisor owns Mooncake, the patched SGLang teacher, and the producer and
trainer processes. It checks service readiness and stops owned services on
completion or failure. Service logs are in `outputs/$ATTEMPT/control/logs/`.
Each new run requires fresh control and consumer-state paths.

For the full run, choose a new attempt name and omit the three `training.*`
overrides above. The recipe limits training to 10,000 optimizer steps over up
to ten passes through the data, recomputing teacher features each pass.
Retained-service recovery uses the external
[DSpark recipe](../../examples/configs/qwen3-4b-dspark-disaggregated.yaml) and
the [recovery contract](../basic_usage/disaggregated_training.md#resume-and-freshness).

### Reusable online prompt cache

Full DSpark text runs with raw conversation files and a cache directory use
`data.mmap_prompts=true` by default. The normal training command builds missing
shards. To prepare the same cache on CPU before reserving GPUs, pass the same
config, model, file list and preprocessing overrides to `--prepare-only`.

```bash
specforge train --prepare-only \
  -c examples/configs/qwen3-8b-dspark-1server-dp7-disaggregated.yaml \
  model.target_model_path=/data1/models/Qwen3-8B \
  data.train_data_path="$DATA_PATH" data.max_prompts=0 \
  data.build_dataset_num_proc=128
```

To reuse a trusted previous full run's tokenization, add
`--import-legacy-cache` after `--prepare-only`. Use the original draft config,
target, file order, paths, preprocessing options, `max_prompts` value and worker
count. The importer reads Hugging Face Arrow streams named `*.pkl` and requires
all worker shards for each uncached source. It never unpickles Python objects.
Legacy keys do not verify tokenizer contents. Only import when the tokenizer,
template and source files are unchanged and the original cache key was automatic.
If unsure, omit the import option and build from the original data.

Each source has its own directory under `data.cache_dir/online-prompts`.
The key includes the absolute source path, size, modification time, tokenizer,
template, length, turn policy and minimum supervised token count. Compatible
draft models can share a cache when they can access the same files. Different
machines need a shared directory, a copy with matching paths and timestamps,
or independent caches. Change `data.cache_key` to force a new namespace.

- A cold run loads the next file while a shared worker pool tokenizes and
  filters the current one. Set `data.build_dataset_num_proc` to size this pool.
  The producer writes each shard atomically. An interrupted run reuses all
  completed shards. Logs report `stage=prompt_cache done`, `hit` and `samples`.
- Allow five bytes per retained token and eight bytes per sample for the new
  cache in addition to the raw data, HF caches and any old shards.
- Training waits for all accepted counts to determine the schedule and global
  shuffle. It shuffles compact indices and prefetches windows while capture
  and training proceed. There is no full in-memory Python prompt list.
- Ordered single-server replay verifies the prompt plan. Resuming a legacy
  v1 plan requires one pass over its records. Multi-server completion order
  can still vary. Cache reuse does not extend resume support to new topologies.

Set `data.mmap_prompts=false` for the old eager path. Capped runs and
pre-tokenized inputs also keep that path. `data.prompt_build_num_proc`
only controls eager task construction. The mmap path retains the existing
per-file shuffle and applies the training seed to epoch order.

## DSpark capture and memory

The draft config is `configs/qwen3-4b-dspark.json`: five draft layers, block
size seven, and target layers `[1, 9, 17, 25, 33]`. DSpark also needs the
target's final hidden state for its training objectives. The SGLang capture
method is named `dflash`; `training.strategy` remains `dspark`. No full
per-token vocabulary logits are sent through Mooncake.

The server contributes a 32 GiB host-memory segment plus a 1 GiB transfer
buffer. Allow extra RAM for tensor copies, prompt preparation, and trainer
prefetch. Production pauses at 128 unacknowledged samples and resumes at 96.
For BF16, six hidden-size-2,560 vectors at 4,096 tokens occupy approximately
120 MiB/sample; 128 samples represent about 15 GiB of feature payload, leaving
headroom for in-flight captures. Keep queue sizes and segment capacity
consistent if changing sequence length or concurrency.

Captured tensors reach the Mooncake sink through an asynchronous pinned-memory
staging path (one dedicated copy stream per device, bitwise-identical to the
previous synchronous copy). Pinned residency is bounded by
`SPEC_CAPTURE_STAGING_BYTES` (default 16 GiB; it never shrinks, so this is
also the steady-state host footprint, and slices beyond the budget fall back
to the synchronous copy). Set `SPEC_CAPTURE_SYNC_COPY=1` to restore the
original synchronous path for debugging.

For a two-GPU smoke run, append both overrides:

```bash
deployment.trainer.nproc_per_node=1 \
'deployment.disaggregated.managed_local.trainer_cuda_visible_devices=["1"]'
```

## Muon for DFlash and DSpark

Both Qwen DFlash and DSpark support optional backbone Muon:

```bash
training.dspark_backbone_muon=true \
training.fsdp_sharding=NO_SHARD
```

The option retains its original DSpark name for script compatibility and
defaults to `false`. The managed 1-server DP7 recipe already sets `NO_SHARD`;
other recipes may need that override. Sharded training is not supported by this
Muon path.

The target-feature fusion projection and backbone Q/K/V/O and FFN matrices use
Muon with `adjust_lr_fn="match_rms_adamw"`, matching the existing Muon baseline.
Norms and DSpark's Markov/confidence heads remain on AdamW. Pure DFlash has no
Markov or confidence head. Frozen target parameters are excluded from both
optimizers. Both optimizers share gradient clipping and the learning-rate
schedule.

For pure DFlash, select the matching model and strategy:

```bash
model.draft_model_config=configs/qwen3-4b-dflash.json \
training.strategy=dflash \
training.dspark_backbone_muon=true
```

The DFlash JSON defaults to `block_size=16` (anchor plus 15 mask predictions).
For seven draft predictions, also set `model.draft_block_size=8`. DFlash uses
its own CE objective; DSpark CE/L1/confidence coefficients do not control it.

Checkpoints retain Muon momentum, AdamW moments, the scheduler and FP32 master
weights. Full resume must keep the same optimizer choice. Weights-only
initialization can start a fresh run with either choice; HF export is unchanged.

## Online/offline comparison

The recipe explicitly uses DSpark's original CE/L1/confidence objective,
matching the objective coefficients in the
[offline reference](../../examples/configs/qwen3-4b-dspark-deepspec-offline.yaml).
It does not establish numerical parity. In particular, its default global
batch is seven sequences, whereas the offline reference uses 512.

For a controlled comparison, match the draft initialization, token IDs,
response masks, capture layers, sequence length, batch order, global batch,
optimizer, and schedule. Begin with one training rank and the same small
dataset in both paths. Increasing accumulation requires count watermarks large
enough for a complete optimizer window:
`trainer_world_size * batch_size * accumulation_steps`. A larger queue cannot
compensate for a persistently slower teacher.


### DFlash 与 DSpark 的训练指标

两种策略都按日志窗口累计各个 microbatch 的指标，并跨 DP rank 汇总。
`train/acc` 是窗口内正确 token 总数除以有效 token 总数，不是最后一个
microbatch 的 accuracy，也不是各批次 accuracy 的简单平均。
TensorBoard 中 `train/top1_acc@0` 对应第一个 draft token；DFlash 排除已知
anchor，从第一个 mask 开始编号。`train/position_loss/01_ce` 是该位置的 CE。

`train/ce_loss` 和 `train/loss_weighted` 使用窗口内全局分子、分母汇总，
保留训练的位置衰减权重。诊断模式下的 `train/loss` 沿用 DSpark 的
rank 0 局部 microbatch loss 均值；比较聚合 loss 请用 `train/loss_weighted`。
`tracking.dspark_diagnostics=true` 也适用于 DFlash，可显示
`train/log_micro_batches` 和 `train/accuracy_denom`。
首步输出一次预览，常规日志窗口及最后不足一个窗口的部分遵循同一汇总路径。
这些指标汇总改动不改变训练目标。默认 CE 模式的 DFlash 不计算 target 概率分布，因此不输出
`accept_rate@i` 和 `tau_probabilistic`，也不会以 top-1 accuracy 冒充接受率。


### 原生 DFlash 训练加速

使用本页的 Qwen3-4B DSpark YAML 时，将以下参数合入训练命令。保留原有的数据、
并行和训练步数设置。DFlash JSON 默认每块 16 个位置，包含 1 个已知 anchor。

```bash
model.draft_model_config=configs/qwen3-4b-dflash.json \
training.strategy=dflash training.loss_type=dflash \
training.dspark_pack_valid_blocks=true \
training.dspark_pack_mlp=true training.dspark_pack_attention=true \
training.dspark_pack_context=true training.dflash_fused_ce=true \
data.mmap_prompts=true profiling.timing=true
```

四个 packing 开关沿用 DSpark 的配置名。MLP 和注意力投影跳过填充块，
上下文投影跳过不可见位置。块内保留完整的双向注意力，只有 LM Head
按监督掩码逐位置筛选。有效 anchor 至少有一个监督位置，位置利用率的分母排除 anchor。

`dflash_fused_ce` 对冻结的无偏置线性头分块计算 logits 和原精度 log-softmax，
融合一阶 CE 反向。仍按原位置衰减和本地权重和归一化。分块矩阵乘法可能引入
浮点舍入差异。模型加速开关默认关闭，全量在线文本的 mmap 缓存默认开启。

### 纯 DFlash 使用 DSpark 损失

保持 DFlash 的模型配置与 `training.strategy=dflash`，增加：

```yaml
training:
  strategy: dflash
  loss_type: dspark
  dspark_loss_mode: original
  dspark_ce_loss_alpha: 0.1
  dspark_l1_loss_alpha: 0.9
```

该模式复用 DSpark 的 `0.1 * CE + 0.9 * L1`、位置衰减与跨 DP 有效权重归一化。
单机双 Teacher、六个训练进程的完整示例见
[`train_qwen3_4b_dflash_dp6.sh`](../../scripts/train_qwen3_4b_dflash_dp6.sh)。
该脚本启用上面的四个 packing 开关，并使用 `training.dspark_fused_ce_l1=true`
和 `training.dspark_async_denominator=true`。请关闭原生 CE 专用的
`training.dflash_fused_ce`。脚本设置 `model.draft_block_size=8`，每块包含 1 个已知 anchor 和 7 个预测位置，衰减系数为 4.0。
L1 是 draft/target 词表概率之差的绝对值之和。纯 DFlash 不增加 Markov 或
confidence head，`dspark_confidence_head_alpha` 不参与该模式。
`training.recompute_loss=true` 可启用与 DSpark 相同的损失重计算。
`loss_type=dflash` 仍为默认值，保持原有 hard-label CE；设置 `loss_type=dspark`
后也可以通过 `dspark_loss_mode=kl` 选择共享 KL 实现。

一个 block 仍为 anchor 加 `block_size-1` 个 mask；只有 mask 参与监督。
第一个 mask 预测 anchor+1 的 token，以 target 在 anchor 的最终层 hidden
投影出的分布为监督。有效位置采用 DSpark 的连续前缀规则。

Online capture 会额外请求 target 的最终层 hidden。请用新的运行目录启动，
避免复用旧 CE 任务缺少此特征的在途数据；离线训练需使用含最终层与辅助层 hidden
的 DSpark 格式缓存。该模式会记录 `ce_loss`、`l1_loss`、分位置 top-1、
`accept_rate@i` 和 `tau_probabilistic`，后两者是训练分布重叠统计，不是在线 MAL。

导出仍使用纯 DFlash JSON，推理模型和参数量不变。完整 resume 会检查 loss 模式
和系数，不能把旧 CE 训练状态当作相同目标直接续训；若要接着已有权重训练，
使用 warm start 并开启新实验。

## Profiling online DSpark training (4B and 8B)

Append these overrides to the usual `specforge train` command. Use a fresh run
and output directory for a short measurement. For a throughput-only run, set
`profiling.enabled=false` and leave timing enabled.

```bash
training.max_steps=50 training.log_interval=5 \
profiling.timing=true profiling.enabled=true \
profiling.start_step=30 profiling.num_steps=3 profiling.record_shapes=false
```

Both switches default to false. Timing follows the training log interval.
The console reports rank 0, TensorBoard uses `train/perf/*`, and each trainer
appends local values to `timing_rank<RANK>.jsonl` under the run output directory.
There is no extra distributed reduction. Compare the same windows across ranks.

- `step_ms` is wall time per optimizer update. `samples_per_s_per_rank` counts
  samples consumed locally. For DP7 with a global batch of 504, the pipeline
  rate is approximately `504000 / step_ms` samples/s.
- `valid_anchor_pct` counts the percentage of anchor slots with at least one
  supervised prediction. `valid_position_pct` counts the percentage of all
  prediction slots that contribute to the loss, before position decay.
  Both use total slot counts across the rank's logging window. For example,
  four anchors with valid prefix lengths 5, 3, 4 and 0 in five-position
  blocks give 75% valid anchors and 60% valid positions.
- On CUDA, `peak_allocated_gib` and `peak_reserved_gib` report the peak
  memory used by live tensors and the peak memory held by the PyTorch
  allocator on this rank's device. Timing resets the process's CUDA peak
  counters before the first fetch of each logging interval. This retains
  cached memory and excludes allocations made outside PyTorch's allocator.
- `data_fetch_host_ms` measures time inside the iterator, including any wait
  for prefetched features, materialization and collation on the caller thread.
  `fetch_host_pct` reports its share of wall time. The CUDA event interval
  `data_fetch_stream_ms` and `fetch_stream_pct` measure elapsed time on the
  current training stream, including gaps and any copies on that stream.
  Background workers can overlap the previous microbatch. Neither percentage
  measures idle GPU time directly.
- `forward`, `loss`, `backward`, `optimizer`, and optional `ack` have
  `_host_ms` and, on CUDA, `_stream_ms` suffixes. Times sum microbatches and
  divide by completed updates. Forward excludes the nested DSpark loss and
  metrics range. Backward includes any non-overlapped gradient synchronization.
  CUDA events are read at log boundaries. Host and stream times overlap.
- Compare steady windows without compilation, checkpoints, evaluation or
  tracing (`trace_active=1` marks windows overlapping the trace). A high
  fetch fraction on several ranks together with low producer `in_flight`
  and little producer backpressure `wait` suggests input starvation. Check
  feature transport and loader overhead before allocating another teacher.

Open `profile_rank<RANK>_*.trace.json.gz` in Perfetto. Search for `dspark/`
to locate data fetch, device transfer, attention mask, context projection,
attention, FFN, LM head, Markov, confidence, target probabilities, loss,
backward, clipping, Muon, AdamW and acknowledgement ranges. Match CPU ranges
to CUDA kernels and NCCL activity. With 18 microbatches per update the window
above captures 54 microbatches per rank, starting after 30 completed updates.
The trainer trace does not profile the separate SGLang server.

### Shared-softmax DSpark loss

Set `training.dspark_fused_ce_l1=true` for first-order training with the
original CE + L1 objective. The general training default is off. The Qwen3-8B
profiling script enables it by default. Compare runs on the same GPU layout
and sample with

```bash
FUSED_CE_L1=false bash scripts/profile_qwen3_8b_dspark.sh
FUSED_CE_L1=true  bash scripts/profile_qwen3_8b_dspark.sh
```

The fast path shares a native FP32 student softmax between CE and L1.
It recovers the log normalizer from the most probable token, so a zero
probability on the supervised token does not make CE infinite. The CE result
uses the logits dtype. L1 and teacher probabilities stay FP32. Reductions and
rounding can differ from the reference. Confidence targets remain detached.
The custom backward saves the student probabilities and reads the deduplicated
teacher table directly. Transient work is chunked in groups of 1024 rows,
but the saved probabilities still cost four bytes per student logit.

On CUDA, Inductor compiles the row operations on first use. Compare steady
step times, loss, backward and peak memory after warmup. The reference path
remains active for evaluation, KL, disabled L1, loss checkpointing, autocast,
noncontiguous logits and dtypes other than BF16 or FP32. To run numerical
checks including the CUDA kernels on the training host, use
`python -m pytest -q tests/test_runtime/test_dspark_fused_loss.py`.

### Qwen3 DSpark backbone and Markov profiling

The following training switches are independent and off by default. The
Qwen3-8B profile enables all four. Keep the existing head packing and fused
loss settings fixed when comparing them.

| Training override | Profile variable | Work affected |
| --- | --- | --- |
| `training.dspark_pack_mlp` | `PACK_MLP` | Run the MLP on retained draft blocks. |
| `training.dspark_pack_attention` | `PACK_ATTENTION` | Run draft Q/K/V and output projections on retained blocks. |
| `training.dspark_pack_context` | `PACK_CONTEXT` | Skip unused rows in context projection, normalization and per-layer K/V projection. |
| `training.dspark_fuse_markov_add` | `FUSE_MARKOV_ADD` | Use `torch.addmm` for the vanilla Markov projection and base logits. |

Packing keeps every position in a retained block because positions within
the block attend to one another. The residual stream stays packed across
layers. Context packing keeps the prefix strictly before each sample's last
retained anchor, including prompt tokens with zero loss weight. An entirely
empty rank keeps one masked row for distributed backward. Before RoPE, the
model restores the original K/V grid and preserves the attention mask.
The profile reports `context skipped` per rank, the fraction of padded context
rows omitted from projection across steps 5–16. Compare wall time as well,
since gathering features and restoring the grid have a cost.
Gated and recurrent heads keep their original projection path. BF16 rounding
can differ when changing GEMM shapes or combining projection and addition.

```bash
# Hold draft packing and Markov settings fixed to isolate context packing.
PACK_CONTEXT=false bash scripts/profile_qwen3_8b_dspark.sh
PACK_CONTEXT=true bash scripts/profile_qwen3_8b_dspark.sh
```

Run `python -m pytest -q tests/test_modeling/test_draft/test_dspark_packing.py`
to compare losses, metrics, gradients and projection sizes. The BF16
FlexAttention backward case runs on a CUDA host with BF16 support.

### Asynchronous DSpark loss normalization

`training.dspark_async_denominator` starts the FP32 denominator All-Reduce
before the backbone and waits at loss normalization. It leaves round-robin
sample assignment unchanged. The 8B profile enables it by default. General
training defaults to synchronous reduction.

Compare steps 5–16 and the per-rank `denominator wait` in both runs.
This measures CUDA stream time spent waiting within loss, which can be
shorter than the full collective duration.

```bash
ASYNC_DENOMINATOR=false bash scripts/profile_qwen3_8b_dspark.sh
ASYNC_DENOMINATOR=true bash scripts/profile_qwen3_8b_dspark.sh
```
