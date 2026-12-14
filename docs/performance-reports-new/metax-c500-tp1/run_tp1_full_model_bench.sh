#!/usr/bin/env bash

set -euo pipefail

RESULT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${RESULT_DIR}/../../.." && pwd)"
MODEL="${MODEL:-/data-aisoft/mechdancer/models/Qwen3-8B}"
REPEATS="${BENCHMARK_REPEATS:-30}"
MONITOR_LOG="${RESULT_DIR}/benchmark-gpu-monitor-20261214.log"
GPU_WAIT_LOG="${RESULT_DIR}/gpu-wait-20261214.log"

export MACA_VISIBLE_DEVICES=5
export LD_LIBRARY_PATH="${CONDA_PREFIX:-/opt/conda}/lib:${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="/opt/conda/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH}"
export CPLUS_INCLUDE_PATH="/opt/conda/include/python3.12:${CPLUS_INCLUDE_PATH:-}"
export LIBRARY_PATH="${CONDA_PREFIX:-/opt/conda}/lib:${LIBRARY_PATH:-}"

# Full-model baseline: both attention and MLP/FFN are enabled.
export INFINILM_USE_ATTN=1
export INFINILM_USE_MLP=1

unset http_proxy https_proxy all_proxy ALL_PROXY
unset INFINILM_FORWARD_BYPASS_DELAY_MS
unset INFINILM_MONONCAKE_KV_TRANSFER_BYPASS_DELAY_MS

cd "${ROOT_DIR}"

gpu_status() {
    mx-smi
}

all_gpus_are_idle() {
    local status utilizations
    status="$(gpu_status)"
    if grep -q '^|  no process found' <<<"${status}"; then
        utilizations="$(grep 'MetaX C550' <<<"${status}" | awk '{print $11}')"
        if [[ "${utilizations// /}" == "" ]]; then
            return 0
        fi
        if grep -qv '^0%$' <<<"${utilizations}"; then
            return 1
        fi
        return 0
    fi
    return 1
}

target_gpu_is_idle() {
    local status utilization
    status="$(gpu_status)"
    if awk -F'|' '/Process:/{seen=1; next} seen && $2 ~ /^ *5 / {exit 1}' \
        <<<"${status}"; then
        utilization="$(awk -F'|' '$2 ~ /^ *5 +MetaX/ {gsub(/^ +| +$/, "", $5); split($5, fields, " "); print fields[1]; exit}' <<<"${status}")"
        [[ "${utilization}" == "0%" ]]
    else
        return 1
    fi
}

wait_for_all_gpus_idle() {
    local deadline=$((SECONDS + 7200))
    while ((SECONDS <= deadline)); do
        if all_gpus_are_idle; then
            printf '%s all GPUs are idle\n' "$(date -u '+%Y-%m-%d %H:%M:%S')" \
                | tee -a "${GPU_WAIT_LOG}"
            return 0
        fi
        {
            printf '=== %s waiting for all GPUs to be idle ===\n' \
                "$(date -u '+%Y-%m-%d %H:%M:%S')"
            gpu_status
        } | tee -a "${GPU_WAIT_LOG}"
        sleep 10
    done
    return 1
}

start_gpu_monitor() {
    (
        while true; do
            {
                printf '%s\n' "$(date -u '+%Y-%m-%d %H:%M:%S')"
                gpu_status
            } >> "${MONITOR_LOG}" 2>&1
            sleep 10
        done
    ) &
    MONITOR_PID=$!
}

stop_gpu_monitor() {
    if [[ -n "${MONITOR_PID:-}" ]]; then
        kill "${MONITOR_PID}" || true
        wait "${MONITOR_PID}" 2>/dev/null || true
    fi
}
trap stop_gpu_monitor EXIT

rm -f "${RESULT_DIR}"/benchmark-*.jsonl \
    "${RESULT_DIR}"/benchmark-*.log \
    "${RESULT_DIR}"/benchmark-gpu-monitor-20261214.log \
    "${RESULT_DIR}"/gpu-wait-20261214.log

{
    printf 'date_utc=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    printf 'date_shanghai=%s\n' "$(date -u -d '+8 hours' '+%Y-%m-%d %H:%M:%S +08:00')"
    printf 'git_commit=%s\n' "$(git rev-parse HEAD)"
    printf 'git_branch=%s\n' "$(git branch --show-current)"
    printf 'mode=full-model-baseline\n'
    printf 'infinilm_use_attn=%s\n' "${INFINILM_USE_ATTN}"
    printf 'infinilm_use_mlp=%s\n' "${INFINILM_USE_MLP}"
    printf 'gpu=MetaX C550, physical GPU 5\n'
    printf 'warmup=3\n'
    printf 'repeats=%s\n' "${REPEATS}"
    printf 'decode_steps=4\n'
} | tee "${RESULT_DIR}/environment.log"

printf '\n=== build _infinilm ===\n'
xmake build _infinilm 2>&1 | tee "${RESULT_DIR}/build.log"

printf '\n=== install _infinilm ===\n'
xmake install _infinilm 2>&1 | tee "${RESULT_DIR}/install.log"

printf '\n=== wait until all GPUs are idle ===\n'
wait_for_all_gpus_idle

printf '\n=== start GPU monitor ===\n'
: > "${MONITOR_LOG}"
start_gpu_monitor

run_case() {
    local mode="$1"
    local input_len="$2"
    local batches="$3"
    local max_batched_tokens="$4"
    local suffix="$5"
    local output="${RESULT_DIR}/benchmark-${mode}-metax-c550-qwen3-8b-${suffix}.jsonl"
    local log="${RESULT_DIR}/benchmark-${mode}-metax-c550-qwen3-8b-${suffix}.log"

    if ! target_gpu_is_idle; then
        printf 'GPU 5 is occupied before %s; aborting.\n' "${suffix}" >&2
        return 1
    fi

    printf '\n=== %s input=%s batches=%s max_tokens=%s ===\n' \
        "${mode}" "${input_len}" "${batches}" "${max_batched_tokens}"
    python examples/bench.py \
        --device metax \
        --model "${MODEL}" \
        --temperature 1.0 \
        --top-p 0.8 \
        --top-k 1 \
        --port 8100 \
        --tp 1 \
        --block-size 256 \
        --batch-size "${batches}" \
        --input-len "${input_len}" \
        --output-len 1 \
        --max-num-batched-tokens "${max_batched_tokens}" \
        --benchmark-mode "${mode}" \
        --benchmark-repeats "${REPEATS}" \
        --benchmark-output "${output}" \
        --enable-paged-attn \
        --attn flash-attn \
        --enable-graph \
        --warmup 2>&1 | tee "${log}"
}

run_case prefill-direct 512 "1,2,3,4,5,6,7,8" 18432 "input512-batch1-8-eager-20261214"
run_case prefill-direct 1024 "1,2,3,4,5,6,7,8" 9216 "input1024-batch1-8-eager-20261214"
run_case prefill-direct 2048 "1,2,3,4,5,6,7,8" 18432 "input2048-batch1-8-eager-20261214"
run_case prefill-direct 4096 "1,2,3,4" 18432 "input4096-batch1-4-eager-20261214"

run_case decode-direct 512 "$(seq -s, 1 256)" 18432 "input512-batch1-256-graph-20261214"
run_case decode-direct 1024 "$(seq -s, 1 192)" 9216 "input1024-batch1-192-graph-20261214"
run_case decode-direct 2048 "$(seq -s, 1 128)" 18432 "input2048-batch1-128-graph-20261214"
run_case decode-direct 4096 "$(seq -s, 1 64)" 18432 "input4096-batch1-64-graph-20261214"

stop_gpu_monitor
trap - EXIT

printf '\n=== analyze results ===\n'
python "${RESULT_DIR}/analyze_results.py"

printf '\nFull-model benchmark completed.\n'
printf 'Results directory: %s\n' "${RESULT_DIR}"
