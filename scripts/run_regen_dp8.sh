#!/usr/bin/env bash
set -euo pipefail

# Regenerate every assistant turn with local vLLM (DP=8, TP=1).
# MODEL=/data1/models/Qwen3-8B DATASET=belle bash scripts/run_regen_dp8.sh
# python scripts/prepare_data.py --dataset perfectblend
# MODEL=/data1/models/Qwen3-8B DATASET=perfectblend bash scripts/run_regen_dp8.sh
# Override DATA/OUT for custom paths, MODEL_NAME for nonstandard model directories.
# For 10 rounds across two hosts, use identical DATA and separate OUT directories.
# Host A: FIRST_ROUND=1 ROUNDS=5 OUT=/path/run-r01-r05 bash scripts/run_regen_dp8.sh
# Host B: FIRST_ROUND=6 ROUNDS=5 OUT=/path/run-r06-r10 bash scripts/run_regen_dp8.sh
# Set DRY_RUN=1 to inspect paths and the served model without starting vLLM.
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
fail() { echo "$*" >&2; exit 1; }
MODEL="${MODEL:-/data1/models/Qwen3-4B}"
MODEL_NAME="${MODEL_NAME:-$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')}"
[[ "$MODEL_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || fail "Set MODEL_NAME to a simple model identifier."
case "${DATASET:-belle}" in
    belle)
        DATASET=belle
        DATA="${DATA:-$HOME/datasets/train_3.5M_CN/train_3.5M_CN.jsonl}"
        ;;
    perfectblend|open-perfectblend)
        DATASET=open-perfectblend
        DATA="${DATA:-$REPO/cache/dataset/perfectblend_train.jsonl}"
        ;;
    *) fail "Unsupported DATASET: $DATASET (expected belle or perfectblend)" ;;
esac
OUT="${OUT:-$HOME/datasets/$DATASET-$MODEL_NAME-t1}"
VLLM_BIN="${VLLM_BIN:-$HOME/vllm/.venv/bin/vllm}"
TRAIN_PYTHON="${TRAIN_PYTHON:-$REPO/.venv/bin/python}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
PORT="${PORT:-8000}"
PER_RANK="${PER_RANK:-512}"
MAX_LENGTH="${MAX_LENGTH:-32768}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-16384}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1800}"
ROUNDS="${ROUNDS:-1}"
FIRST_ROUND="${FIRST_ROUND:-}"

echo "Dataset=$DATASET Model=$MODEL Served model=$MODEL_NAME"
echo "Input=$DATA Output=$OUT"
echo "FIRST_ROUND=${FIRST_ROUND:-1} ROUNDS=$ROUNDS"
if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
[[ -r "$DATA" && -d "$MODEL" ]] || fail "Check DATA and MODEL at the top of the script."
[[ -x "$TRAIN_PYTHON" && -x "$VLLM_BIN" ]] || fail "Check TRAIN_PYTHON and VLLM_BIN."
[[ "$ROUNDS" =~ ^[1-9][0-9]*$ ]] || fail "ROUNDS must be positive."
[[ -z "$FIRST_ROUND" || "$FIRST_ROUND" =~ ^[1-9][0-9]*$ ]] || fail "FIRST_ROUND must be positive."
[[ "$PER_RANK" =~ ^[1-9][0-9]*$ ]] || fail "PER_RANK must be positive."
"$TRAIN_PYTHON" -c 'import aiohttp, tqdm'
# Allow the shared API and client to keep thousands of connections open.
ulimit -n 65536 || echo "Could not raise open-file limit; current limit: $(ulimit -n)" >&2
mkdir -p "$OUT"
exec 9>>"$OUT/.rollout.lock"
flock -n 9 || fail "Another rollout is writing to $OUT."
url="http://127.0.0.1:$PORT"
if (echo >/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null; then
    fail "Port $PORT is in use. Stop the previous service or set PORT."
fi
server_log="$OUT/vllm-$(date +%Y%m%d-%H%M%S)-$$.log"
server_pid=
client_pid=
# Give the service and client separate process groups so a shell signal stops both.
set -m
cleanup() {
    trap - EXIT
    trap '' INT TERM HUP
    for pid in "$client_pid" "$server_pid"; do
        if [[ -n "$pid" ]]; then kill -TERM -- "-$pid" 2>/dev/null || true; fi
    done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

echo "Starting $MODEL_NAME (DP=8, TP=1). Server log: $server_log"
PATH="$(dirname "$VLLM_BIN"):$PATH" CUDA_VISIBLE_DEVICES="$GPUS" \
    "$VLLM_BIN" serve "$MODEL" --served-model-name "$MODEL_NAME" \
    --enable-prefix-caching --data-parallel-size 8 --tensor-parallel-size 1 --dtype bfloat16 \
    --generation-config vllm --max-model-len "$MAX_LENGTH" --max-num-seqs "$PER_RANK" \
    --enable-chunked-prefill --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --host 127.0.0.1 --port "$PORT" >"$server_log" 2>&1 9>&- &
server_pid=$!
startup_started=$SECONDS
until curl -fsS --max-time 2 "$url/health" >/dev/null 2>&1; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        tail -n 30 "$server_log" >&2
        fail "vLLM exited during startup. See $server_log"
    fi
    (( SECONDS - startup_started < STARTUP_TIMEOUT )) || fail "Service startup timed out."
    sleep 2
done

round_args=(--rounds "$ROUNDS")
if [[ -n "$FIRST_ROUND" ]]; then
    round_args+=(--first-round "$FIRST_ROUND")
fi
echo "Regenerating all assistant turns: $ROUNDS trajectories per conversation"
PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" "$TRAIN_PYTHON" \
    "$REPO/scripts/regenerate_belle_async.py" \
    --data "$DATA" --out "$OUT" --url "$url" --model "$MODEL_NAME" \
    --dp 8 --per-rank "$PER_RANK" --max-tokens "$MAX_TOKENS" \
    "${round_args[@]}" \
    > >(tee -a "$OUT/regen.log") 2>&1 9>&- &
client_pid=$!
wait "$client_pid"
client_pid=
echo "Completed $ROUNDS round(s) of $DATASET regeneration in $OUT"
