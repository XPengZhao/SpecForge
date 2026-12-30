#!/usr/bin/env bash
set -euo pipefail

DATA_PATH="[\"$HOME/datasets/belle-qwen3-4b-t1-regen-1m-seed42-rollout10\",\"$HOME/datasets/open-perfectblend-qwen3-4b-full-rollout10\"]"
OUTPUT_PATH="$HOME/outputs/qwen3-4b/ob-belle-rollout10"
LOG_PATH="$HOME/logs/qwen3-4b/ob-belle-rollout10"
ATTEMPT="dflash-dspark-loss-block8-v16-fullset-dp6-gbs504-lbs4-lr6e-4-$(date +%Y%m%d-%H%M%S)"

cd "$HOME/SpecForge"
source .venv/bin/activate
mkdir -p "$OUTPUT_PATH/$ATTEMPT" "$LOG_PATH"

# Let the online scheduler derive one epoch from the filtered prompt count.
BASE="$OUTPUT_PATH/$ATTEMPT/base.yaml"
sed '/^  max_steps:/d' examples/configs/qwen3-4b-dspark-1server-dp7-disaggregated.yaml > "$BASE"

export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export SPEC_CAPTURE_BATCH_LAST_HIDDEN=1
export SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP=0

specforge train \
  -c "$BASE" \
  model.draft_model_config=configs/qwen3-4b-dflash.json \
  model.draft_block_size=8 \
  model.target_model_path=/data1/models/Qwen3-4B \
  data.train_data_path="$DATA_PATH" \
  data.max_prompts=0 \
  data.mmap_prompts=true \
  data.build_dataset_num_proc=128 \
  data.prompt_build_num_proc=128 \
  deployment.trainer.nproc_per_node=6 \
  'deployment.disaggregated.managed_local.trainer_cuda_visible_devices=["2","3","4","5","6","7"]' \
  'deployment.disaggregated.managed_local.capture_servers=[{"port":30000,"cuda_visible_devices":["0"],"tp_size":1,"mem_fraction_static":0.5},{"port":30001,"cuda_visible_devices":["1"],"tp_size":1,"mem_fraction_static":0.5}]' \
  training.strategy=dflash \
  training.loss_type=dspark \
  training.dspark_loss_mode=original \
  training.dspark_ce_loss_alpha=0.1 \
  training.dspark_l1_loss_alpha=0.9 \
  training.dspark_confidence_head_alpha=0.0 \
  training.loss_decay_gamma=4.0 \
  training.dspark_backbone_muon=true \
  training.dspark_pack_valid_blocks=true \
  training.dspark_pack_mlp=true \
  training.dspark_pack_attention=true \
  training.dspark_pack_context=true \
  training.dspark_fused_ce_l1=true \
  training.dspark_async_denominator=true \
  training.recompute_loss=false \
  training.num_epochs=1 \
  training.batch_size=4 \
  training.accumulation_steps=21 \
  training.learning_rate=6e-4 \
  training.save_interval=4662 \
  training.log_interval=10 \
  training.temp_save_interval=500 \
  training.temp_keep=2 \
  runtime.in_flight_high_watermark=2016 \
  runtime.in_flight_low_watermark=1512 \
  runtime.producer_lease=512 \
  model.sglang_max_running_requests=512 \
  model.sglang_max_prefill_tokens=16384 \
  deployment.disaggregated.managed_local.mooncake.local_buffer_size_bytes=17179869184 \
  deployment.disaggregated.managed_local.mooncake.global_segment_size_bytes=412316860416 \
  profiling.enabled=false \
  profiling.timing=true \
  run_id="$ATTEMPT" \
  tracking.report_to=tensorboard \
  output_dir="$OUTPUT_PATH/$ATTEMPT" \
  deployment.disaggregated.control_dir="$OUTPUT_PATH/$ATTEMPT/control" \
  deployment.disaggregated.consumer_state_dir="$OUTPUT_PATH/$ATTEMPT/consumer-state" \
  2>&1 | tee "$LOG_PATH/${ATTEMPT}.log"
