#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

GPU_ID="${GPU_ID:-0}"
MODEL="${MODEL:-/data-aisoft/mechdancer/models/Qwen3-8B}"
DATE_TAG="20261213"
MAX_IDLE_MEMORY_MB="${MAX_IDLE_MEMORY_MB:-0}"
MONITOR_LOG="$SCRIPT_DIR/benchmark-gpu-monitor-${DATE_TAG}.log"
PROCESS_LOG="$SCRIPT_DIR/benchmark-process-monitor-${DATE_TAG}.log"
ALL_LOG="$SCRIPT_DIR/benchmark-all-${DATE_TAG}.log"

source /workspace/InfiniCore/scripts/set_env_linux.sh >/dev/null

# Full-model benchmark: both attention and MLP/FFN are enabled.
export INFINILM_USE_ATTN=1
export INFINILM_USE_MLP=1

mkdir -p "$SCRIPT_DIR"
rm -f "$MONITOR_LOG" "$PROCESS_LOG" "$ALL_LOG" \
    "$SCRIPT_DIR/gpu-before-${DATE_TAG}.log" \
    "$SCRIPT_DIR/gpu-after-${DATE_TAG}.log" \
    "$SCRIPT_DIR/process-before-${DATE_TAG}.log" \
    "$SCRIPT_DIR/process-after-${DATE_TAG}.log"

mthreads-gmi > "$SCRIPT_DIR/gpu-before-${DATE_TAG}.log"
mthreads-gmi -pm > "$SCRIPT_DIR/process-before-${DATE_TAG}.log"

idle_snapshot="$(mthreads-gmi -q -i "$GPU_ID" -d UTILIZATION,MEMORY)"
used_memory_mb="$(grep "Used" <<<"$idle_snapshot" | awk '{print $2}' | tr -dc '0-9')"
if ! grep -q "Gpu *: *0%" <<<"$idle_snapshot" || \
   (( used_memory_mb > MAX_IDLE_MEMORY_MB )); then
    echo "Target GPU $GPU_ID is not idle; refusing to start benchmark" >&2
    printf '%s\n' "$idle_snapshot" >&2
    exit 1
fi

mthreads-gmi -q -i "$GPU_ID" \
    -d UTILIZATION,MEMORY,TEMPERATURE,POWER -l 10 -f "$MONITOR_LOG" &
MONITOR_PID=$!
mthreads-gmi -pm -l 10 > "$PROCESS_LOG" 2>&1 &
PROCESS_MONITOR_PID=$!

cleanup_monitor() {
    kill "$MONITOR_PID" "$PROCESS_MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" "$PROCESS_MONITOR_PID" 2>/dev/null || true
}
trap cleanup_monitor EXIT INT TERM

run_case() {
    local mode="$1"
    local input_len="$2"
    local max_batch="$3"
    local max_tokens="$4"
    local execution="$5"
    local batches
    batches="$(seq -s, 1 "$max_batch")"
    local output_name="benchmark-${mode}-moore-s5000-qwen3-8b-input${input_len}-batch1-${max_batch}-${execution}-${DATE_TAG}"

    echo "===== ${mode} input=${input_len} batch=1..${max_batch} =====" | tee -a "$ALL_LOG"
    MUSA_VISIBLE_DEVICES="$GPU_ID" \
    python examples/bench.py \
        --device moore \
        --model "$MODEL" \
        --temperature 1.0 \
        --top-p 0.8 \
        --top-k 1 \
        --port 8100 \
        --tp 1 \
        --block-size 256 \
        --batch-size "$batches" \
        --input-len "$input_len" \
        --output-len 1 \
        --max-num-batched-tokens "$max_tokens" \
        --benchmark-mode "$mode" \
        --benchmark-repeats 30 \
        --benchmark-output "$SCRIPT_DIR/${output_name}.jsonl" \
        --enable-paged-attn \
        --attn flash-attn \
        --enable-graph \
        --warmup 2>&1 | tee -a "$ALL_LOG" \
        > "$SCRIPT_DIR/${output_name}.log"
}

run_case prefill-direct 512 8 18432 eager
run_case prefill-direct 1024 8 9216 eager
run_case prefill-direct 2048 8 18432 eager
run_case prefill-direct 4096 4 18432 eager
run_case decode-direct 512 256 18432 graph
run_case decode-direct 1024 192 9216 graph
run_case decode-direct 2048 128 18432 graph
run_case decode-direct 4096 64 18432 graph

cleanup_monitor
trap - EXIT INT TERM

mthreads-gmi > "$SCRIPT_DIR/gpu-after-${DATE_TAG}.log"
mthreads-gmi -pm > "$SCRIPT_DIR/process-after-${DATE_TAG}.log"

echo "Moore S5000 TP1 full-model benchmark completed." | tee -a "$ALL_LOG"

python "$SCRIPT_DIR/analyze_results.py"
