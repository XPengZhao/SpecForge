#!/usr/bin/env bash
# Eight-GPU BF16 profile. Run inside the SpecForge venv with the current SGLang patch.
set -euo pipefail
cd "$(dirname "$0")/.."

teachers=${TEACHERS:-2}
pack=${PACK_VALID_BLOCKS:-true}
fused=${FUSED_CE_L1:-true}
mlp=${PACK_MLP:-true}
attn=${PACK_ATTENTION:-true}
markov=${FUSE_MARKOV_ADD:-true}
context=${PACK_CONTEXT:-true}
async_den=${ASYNC_DENOMINATOR:-true}
case "${ENGRAM:-false}" in
  true) variant=dspark-markov-engram; table_lr=${ENGRAM_TABLE_5X_LR:-true} ;;
  false) variant=dspark; table_lr=false ;;
  *) echo "ENGRAM must be true or false" >&2; exit 2 ;;
esac
case "$teachers" in
  2) devices='["2","3","4","5","6","7"]' ;;
  1) devices='["1","2","3","4","5","6","7"]' ;;
  *) echo "TEACHERS must be 1 or 2" >&2; exit 2 ;;
esac
dp=$((8 - teachers))
run="${variant}-t${teachers}-dp${dp}-pack${pack}-fused${fused}-mlp${mlp}-attn${attn}-markov${markov}-ctx${context}-async${async_den}-$(date +%Y%m%d-%H%M%S)-$$"
out="$HOME/outputs/qwen3-8b/ob-belle-rollout10-profile/$run"
logs="$HOME/logs/qwen3-8b/ob-belle-rollout10-profile"
mkdir -p "$logs" "$out"
echo "Output: $out"

# A global max_prompts cap on the original directory list only reads its first
# shard. Take distinct row ranges per rollout, preserving the OPB:BELLE ratio.
data=$(python - "${DATA_ROOT:-$HOME/datasets}" "$out" <<'PY'
from itertools import islice
import json
from pathlib import Path
import sys

root, out = map(Path, sys.argv[1:])
paths = []
for name, count in [
    ("open-perfectblend-qwen3-8b-full-rollout10", 675),
    ("belle-qwen3-8b-t1-regen-1m-seed42-rollout10", 500),
]:
    path = out / f"{name}.jsonl"
    with path.open("xb") as dest:
        for i in range(1, 11):
            suffix = "r01-r05" if i <= 5 else "r06-r10"
            src = root / f"{name}-{suffix}" / f"round-{i:02d}" / "train.jsonl"
            start = (i - 1) * count
            with src.open("rb") as f:
                rows = list(islice(f, start, start + count))
            if len(rows) != count:
                raise SystemExit(f"Too few rows in {src}")
            dest.writelines(line.rstrip(b"\r\n") + b"\n" for line in rows)
    paths.append(str(path))
print(json.dumps(paths))
PY
)
servers=$(python - "$teachers" <<'PY'
import json, sys
print(json.dumps([dict(port=30000+i, cuda_visible_devices=[str(i)], tp_size=1,
                       mem_fraction_static=0.5) for i in range(int(sys.argv[1]))]))
PY
)

export SPEC_CAPTURE_BATCH_LAST_HIDDEN=1
export SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP=0
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
specforge train -c "examples/configs/qwen3-8b-${variant}-1server-dp7-disaggregated.yaml" \
  model.target_model_path="${MODEL:-/data1/models/Qwen3-8B}" \
  model.sglang_max_prefill_tokens=16384 model.sglang_max_running_requests=512 \
  data.train_data_path="$data" data.max_prompts=0 \
  data.build_dataset_num_proc=16 data.prompt_build_num_proc=16 \
  deployment.trainer.nproc_per_node="$dp" \
  deployment.disaggregated.managed_local.trainer_cuda_visible_devices="$devices" \
  deployment.disaggregated.managed_local.capture_servers="$servers" \
  deployment.disaggregated.managed_local.mooncake.global_segment_size_bytes=274877906944 \
  training.batch_size=4 training.accumulation_steps="$((504 / (dp * 4)))" \
  training.dspark_pack_valid_blocks="$pack" training.recompute_loss=false \
  training.dspark_fused_ce_l1="$fused" \
  training.dspark_pack_mlp="$mlp" training.dspark_pack_attention="$attn" \
  training.dspark_pack_context="$context" training.dspark_fuse_markov_add="$markov" \
  training.dspark_engram_table_5x_lr="$table_lr" \
  training.dspark_async_denominator="$async_den" \
  training.total_steps=46624 training.max_steps=16 training.log_interval=2 \
  training.save_interval=0 training.temp_save_interval=0 \
  runtime.producer_lease=512 runtime.in_flight_high_watermark=2016 \
  runtime.in_flight_low_watermark=1512 \
  profiling.timing=true profiling.enabled="${TRACE:-false}" \
  profiling.start_step=1 profiling.num_steps=1 tracking.report_to=none \
  run_id="$run" output_dir="$out" \
  deployment.disaggregated.control_dir="$out/control" \
  deployment.disaggregated.consumer_state_dir="$out/consumer-state" \
  2>&1 | tee "$logs/$run.log"

python - "$out" "$dp" <<'PY' | tee -a "$logs/$run.log"
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
ranks = []
for rank in range(int(sys.argv[2])):
    with (out / f"timing_rank{rank}.jsonl").open() as f:
        rows = [r for r in map(json.loads, f) if r["step"] - r["steps"] >= 4]
    if sum(r["steps"] for r in rows) != 12 or rows[-1]["step"] != 16:
        raise SystemExit(f"Incomplete timing window for rank {rank}")
    ranks.append(rows)
seconds = max(sum(r["step_ms"] * r["steps"] for r in rows) for rows in ranks) / 1000
rate = 504 * 12 / seconds
print(f"Steps 5-16: {seconds/12:.2f} s/step, {rate:.2f} samples/s, "
      f"{23491484/rate/86400:.2f} days per 23,491,484 raw rows (estimate)")
for rank, rows in enumerate(ranks):
    def mean(key):
        return sum(r[key] * r["steps"] for r in rows) / 12
    dense = sum(r.get("context_dense", 0) for r in rows)
    projected = sum(r.get("context_projected", 0) for r in rows)
    context = f"context skipped={1-projected/dense:.1%} " if dense else ""
    wait = ""
    if all("denominator_wait_stream_ms" in r for r in rows):
        wait = f"denominator wait={mean('denominator_wait_stream_ms'):.1f} ms/step "
    print(f"rank {rank}: fetch={mean('data_fetch_stream_ms')/mean('step_ms'):.1%} "
          f"valid anchors={mean('valid_anchor_pct'):.1f}% {context}{wait}"
          f"peak allocated={max(r['peak_allocated_gib'] for r in rows):.1f} GiB")
PY
