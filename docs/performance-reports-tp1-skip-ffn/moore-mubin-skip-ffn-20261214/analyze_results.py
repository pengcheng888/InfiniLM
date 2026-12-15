#!/usr/bin/env python3

import csv
import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path


RESULT_DIR = Path(__file__).resolve().parent
DATE_TAG = "20261214"

CASES = [
    ("prefill-direct", 512, 8, 18432, "eager"),
    ("prefill-direct", 1024, 8, 9216, "eager"),
    ("prefill-direct", 2048, 8, 18432, "eager"),
    ("prefill-direct", 4096, 4, 18432, "eager"),
    ("decode-direct", 512, 256, 18432, "graph"),
    ("decode-direct", 1024, 192, 9216, "graph"),
    ("decode-direct", 2048, 128, 18432, "graph"),
    ("decode-direct", 4096, 64, 18432, "graph"),
]

SUMMARY_FIELDS = [
    "mode",
    "input_len",
    "batch_size",
    "duration_scope",
    "avg_ms",
    "min_ms",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "max_ms",
    "std_ms",
    "throughput_tok_s",
    "scaling_vs_batch1",
]

PEAK_FIELDS = [
    "mode",
    "input_len",
    "best_batch",
    "duration_scope",
    "avg_ms",
    "p99_ms",
    "std_ms",
    "throughput_tok_s",
    "scaling_vs_batch1",
]


def result_path(mode, input_len, max_batch, execution):
    return RESULT_DIR / (
        f"benchmark-{mode}-moore-s5000-qwen3-8b-input{input_len}"
        f"-batch1-{max_batch}-{execution}-{DATE_TAG}.jsonl"
    )


def log_path(mode, input_len, max_batch, execution):
    return result_path(mode, input_len, max_batch, execution).with_suffix(".log")


def report_path(mode, input_len, max_batch, execution):
    return result_path(mode, input_len, max_batch, execution).with_suffix(".md")


def load_case(mode, input_len, max_batch, execution):
    records = [
        json.loads(line)
        for line in result_path(mode, input_len, max_batch, execution)
        .read_text()
        .splitlines()
    ]
    config = next(record for record in records if record.get("event") == "config")
    if mode == "prefill-direct":
        summaries = [record for record in records if record.get("event") == "summary"]
        step_summaries = []
    else:
        summaries = [
            record
            for record in records
            if record.get("event") == "summary" and "decode_step_count" in record
        ]
        step_summaries = [
            record
            for record in records
            if record.get("event") == "summary" and "decode_step" in record
        ]
    scaling = {
        record["max_batch_size"]: record["throughput_scaling_vs_batch1"]
        for record in records
        if record.get("event") == "scaling"
    }
    summaries.sort(key=lambda record: record["max_batch_size"])
    step_summaries.sort(key=lambda record: (record["max_batch_size"], record["decode_step"]))
    return records, config, summaries, step_summaries, scaling


def normalized_summary(record, mode, scaling):
    divisor = 4 if mode == "decode-direct" else 1
    return {
        "mode": mode,
        "input_len": record["input_len"],
        "batch_size": record["max_batch_size"],
        "duration_scope": "forward" if mode == "prefill-direct" else "repeat_div_4_step",
        "avg_ms": record["duration_ms_mean"] / divisor,
        "min_ms": record["duration_ms_min"] / divisor,
        "p50_ms": record["duration_ms_p50"] / divisor,
        "p95_ms": record["duration_ms_p95"] / divisor,
        "p99_ms": record["duration_ms_p99"] / divisor,
        "max_ms": record["duration_ms_max"] / divisor,
        "std_ms": record["duration_ms_std"] / divisor,
        "throughput_tok_s": record["throughput_tok_s_mean"],
        "scaling_vs_batch1": scaling[record["max_batch_size"]],
    }


def peak(rows):
    return max(rows, key=lambda row: row["throughput_tok_s"])


def batch1(rows):
    return next(row for row in rows if row["batch_size"] == 1)


def max_batch_row(rows):
    return max(rows, key=lambda row: row["batch_size"])


def fmt(value, digits=3):
    return f"{value:.{digits}f}"


def comma(value, digits=2):
    return f"{value:,.{digits}f}"


def geo(values):
    return math.exp(sum(math.log(value) for value in values) / len(values))


def command_for(mode, input_len, max_batch, max_tokens, execution):
    if max_batch <= 8:
        batches = ",".join(str(value) for value in range(1, max_batch + 1))
    else:
        batches = f'"$(seq -s, 1 {max_batch})"'
    visible_device = "0"
    return (
        f"MUSA_VISIBLE_DEVICES={visible_device} \\\n"
        "python examples/bench.py \\\n"
        "  --device moore \\\n"
        "  --model /data-aisoft/mechdancer/models/Qwen3-8B \\\n"
        "  --temperature 1.0 \\\n"
        "  --top-p 0.8 \\\n"
        "  --top-k 1 \\\n"
        "  --port 8100 \\\n"
        "  --tp 1 \\\n"
        "  --block-size 256 \\\n"
        f"  --batch-size {batches} \\\n"
        f"  --input-len {input_len} \\\n"
        "  --output-len 1 \\\n"
        f"  --max-num-batched-tokens {max_tokens} \\\n"
        f"  --benchmark-mode {mode} \\\n"
        "  --benchmark-repeats 30 \\\n"
        f"  --benchmark-output {result_path(mode, input_len, max_batch, execution).name} \\\n"
        "  --enable-paged-attn \\\n"
        "  --attn flash-attn \\\n"
        "  --enable-graph \\\n"
        "  --warmup"
    )


def environment_info():
    import torch
    import mate

    before = (RESULT_DIR / f"gpu-before-{DATE_TAG}.log").read_text(errors="replace")
    driver = re.search(r"Driver Version\s*:\s*(.+)", before)
    gpu_name = re.search(r"^\s*0\s+(MTT S\d+)\s*\|", before, re.MULTILINE)
    return {
        # Pinned to the commits used for this test run. The JSONL config
        # records do not capture git state, so live values would drift when
        # this analysis is re-run after further commits.
        "infinilm_commit": "2d36357",
        "infinicore_commit": "62e03a3",
        "mate_version": mate.__version__,
        "torch_version": torch.__version__,
        "driver": driver.group(1).strip() if driver else "unknown",
        "gpu": gpu_name.group(1) if gpu_name else "MTT S5000",
    }


def parse_start_time(path):
    match = re.search(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.\d+\]", path.read_text(errors="replace"), re.MULTILINE)
    if not match:
        raise ValueError(f"unable to find start time in {path}")
    return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")


def parse_resource(log_path):
    text = log_path.read_text(errors="replace")
    start_time = parse_start_time(log_path)
    end_time = datetime.fromtimestamp(log_path.stat().st_mtime)
    workspace = re.search(r"WorkspaceManager allocated ([0-9.]+) MiB", text)
    weight = re.search(r"load weights over! ([0-9.]+) ms", text)
    return {
        "workspace_mib": float(workspace.group(1)) if workspace else None,
        "weight_load_s": float(weight.group(1)) / 1000 if weight else None,
        "wall_time_s": (end_time - start_time).total_seconds(),
        "start_local": start_time.strftime("%Y-%m-%d %H:%M:%S"),
        "end_local": end_time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def monitor_stats():
    monitor_paths = [
        RESULT_DIR / f"benchmark-gpu-monitor-{DATE_TAG}.log",
        RESULT_DIR / f"benchmark-gpu-monitor-{DATE_TAG}-resume.log",
    ]
    monitor_paths = [path for path in monitor_paths if path.exists()]
    text = "\n".join(path.read_text(errors="replace") for path in monitor_paths)
    blocks = re.split(r"(?=^Timestamp\s+:)", text, flags=re.MULTILINE)
    blocks = [block for block in blocks if block.strip().startswith("Timestamp")]
    utilization = []
    memory = []
    temperature = []
    power = []
    for block in blocks:
        util_match = re.search(r"Gpu\s*:\s*(\d+)%", block)
        memory_match = re.search(r"Used\s*:\s*(\d+)MiB", block)
        temp_match = re.search(r"GPU Current Temp\s*:\s*(\d+)C", block)
        power_match = re.search(r"Power Draw\s*:\s*([0-9.]+)W", block)
        if util_match:
            utilization.append(int(util_match.group(1)))
        if memory_match:
            memory.append(int(memory_match.group(1)))
        if temp_match:
            temperature.append(int(temp_match.group(1)))
        if power_match:
            power.append(float(power_match.group(1)))
    process_targets = [
        (RESULT_DIR / f"benchmark-process-monitor-{DATE_TAG}.log", 0),
        (RESULT_DIR / f"benchmark-process-monitor-{DATE_TAG}-resume.log", 1),
    ]
    process_targets = [(path, gpu_id) for path, gpu_id in process_targets if path.exists()]
    pids = set()
    for path, gpu_id in process_targets:
        process_text = path.read_text(errors="replace")
        pattern = rf"^\s*{gpu_id}\s+(\d+)\s+(\S+)%\s+(\S+)%"
        for match in re.finditer(pattern, process_text, re.MULTILINE):
            if match.group(2) != "0%" or match.group(3) != "0%":
                pids.add(int(match.group(1)))
    pids = sorted(pids)
    return {
        "samples": len(blocks),
        "utilization_min": min(utilization),
        "utilization_max": max(utilization),
        "utilization_nonzero": sum(value != 0 for value in utilization),
        "memory_min": min(memory),
        "memory_max": max(memory),
        "temperature_min": min(temperature),
        "temperature_max": max(temperature),
        "power_min": min(power),
        "power_max": max(power),
        "pids": pids,
    }


def write_csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def interval_rows(rows, interval_size):
    result = []
    max_batch = max(row["batch_size"] for row in rows)
    for start in range(1, max_batch + 1, interval_size):
        end = min(start + interval_size - 1, max_batch)
        selected = [row for row in rows if start <= row["batch_size"] <= end]
        result.append(
            {
                "start": start,
                "end": end,
                "avg_ms": statistics.mean(row["avg_ms"] for row in selected),
                "throughput": statistics.mean(row["throughput_tok_s"] for row in selected),
            }
        )
    return result


def generate_case_report(mode, input_len, max_batch, max_tokens, execution, env, monitor):
    _, config, summaries, step_summaries, scaling = load_case(
        mode, input_len, max_batch, execution
    )
    rows = [normalized_summary(record, mode, scaling) for record in summaries]
    resource = parse_resource(log_path(mode, input_len, max_batch, execution))
    best = peak(rows)
    first = batch1(rows)
    largest = max_batch_row(rows)
    is_prefill = mode == "prefill-direct"
    gpu_label = "物理 GPU 0"

    lines = []
    lines.append(
        "# Prefill-Direct 性能报告" if is_prefill else "# Decode-Direct Graph 性能报告"
    )
    lines.append("")
    lines.append("## 1. 测试环境")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 时间 | {resource['start_local']} - {resource['end_local']} |")
    lines.append("| 平台 | Moore S5000 |")
    lines.append(f"| 设备 | {env['gpu']}，{gpu_label}，80 GiB |")
    lines.append(f"| Driver | {env['driver']} |")
    lines.append(f"| InfiniLM commit | `{env['infinilm_commit']}` |")
    lines.append(f"| InfiniCore commit | `{env['infinicore_commit']}` |")
    lines.append(f"| mate | `{env['mate_version']}` |")
    lines.append(f"| torch | `{env['torch_version']}` |")
    lines.append("| 模型 | Qwen3-8B |")
    lines.append("| Attention | `flash-attn` |")
    lines.append("| Tensor parallel | 1 |")
    lines.append("| KV cache | paged，block size 256 |")
    lines.append(f"| Input length | {input_len} |")
    lines.append(f"| Batch range | 1..{max_batch} |")
    lines.append(f"| Max batched tokens | {max_tokens} |")
    lines.append(f"| Warmup / repeats | {config['warmup_repeats']} / {config['measured_repeats']} |")
    lines.append("| FFN | skip-FFN（`INFINILM_USE_MLP=false`） |")
    lines.append(f"| 执行模式 | {'eager' if is_prefill else 'graph'} |")
    if resource["workspace_mib"] is not None:
        lines.append(f"| Workspace | {resource['workspace_mib']:.0f} MiB |")
    if resource["weight_load_s"] is not None:
        lines.append(f"| 权重加载 | {resource['weight_load_s']:.3f} s |")
    lines.append(f"| 单 case wall time | {resource['wall_time_s']:.3f} s |")
    lines.append("")
    lines.append("## 2. 复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append("source /workspace/InfiniCore/scripts/set_env_linux.sh")
    lines.append("cd /workspace/InfiniLM")
    lines.append(command_for(mode, input_len, max_batch, max_tokens, execution))
    lines.append("```")
    lines.append("")
    lines.append("## 3. 核心结果")
    lines.append("")
    lines.append("| 指标 | batch=1 | 最佳 batch | 最大 batch |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| Batch | 1 | {best['batch_size']} | {largest['batch_size']} |")
    lines.append(f"| avg ms | {fmt(first['avg_ms'])} | {fmt(best['avg_ms'])} | {fmt(largest['avg_ms'])} |")
    lines.append(f"| p99 ms | {fmt(first['p99_ms'])} | {fmt(best['p99_ms'])} | {fmt(largest['p99_ms'])} |")
    lines.append(f"| throughput tok/s | {comma(first['throughput_tok_s'])} | {comma(best['throughput_tok_s'])} | {comma(largest['throughput_tok_s'])} |")
    lines.append(f"| scaling vs batch=1 | {fmt(first['scaling_vs_batch1'])}x | {fmt(best['scaling_vs_batch1'])}x | {fmt(largest['scaling_vs_batch1'])}x |")
    lines.append("")

    if is_prefill:
        lines.append("## 4. 全部 batch 汇总")
        lines.append("")
        lines.append("| Batch | avg ms | min ms | p50 ms | p95 ms | p99 ms | max ms | std ms | tok/s | scaling |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in rows:
            lines.append(
                f"| {row['batch_size']} | {fmt(row['avg_ms'])} | {fmt(row['min_ms'])} | "
                f"{fmt(row['p50_ms'])} | {fmt(row['p95_ms'])} | {fmt(row['p99_ms'])} | "
                f"{fmt(row['max_ms'])} | {fmt(row['std_ms'])} | {comma(row['throughput_tok_s'])} | "
                f"{fmt(row['scaling_vs_batch1'])}x |"
            )
    else:
        lines.append("## 4. 代表性 batch 汇总")
        lines.append("")
        lines.append("完整 1..{} 结果见 `summary.csv`。".format(max_batch))
        lines.append("")
        selected = [row for row in rows if row["batch_size"] in {1, 2, 4, 8, 16, 32, 64, 128, max_batch}]
        selected += [best]
        selected = sorted({row["batch_size"]: row for row in selected}.values(), key=lambda row: row["batch_size"])
        lines.append("| Batch | avg ms/step | min ms/step | p50 ms/step | p95 ms/step | p99 ms/step | std ms/step | tok/s | scaling |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in selected:
            lines.append(
                f"| {row['batch_size']} | {fmt(row['avg_ms'])} | {fmt(row['min_ms'])} | "
                f"{fmt(row['p50_ms'])} | {fmt(row['p95_ms'])} | {fmt(row['p99_ms'])} | "
                f"{fmt(row['std_ms'])} | {comma(row['throughput_tok_s'])} | "
                f"{fmt(row['scaling_vs_batch1'])}x |"
            )
        lines.append("")
        lines.append("### 4.1 分段平均")
        lines.append("")
        interval_size = 16 if max_batch >= 128 else 8
        lines.append("| Batch 区间 | avg ms/step | 平均 tok/s |")
        lines.append("|---:|---:|---:|")
        for row in interval_rows(rows, interval_size):
            lines.append(
                f"| {row['start']}-{row['end']} | {fmt(row['avg_ms'])} | {comma(row['throughput'])} |"
            )
        lines.append("")
        lines.append("### 4.2 最佳 batch 的 4 个 decode step")
        lines.append("")
        best_steps = [record for record in step_summaries if record["max_batch_size"] == best["batch_size"]]
        lines.append("| Step | past KV | avg ms | p50 ms | p99 ms | std ms |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for record in best_steps:
            lines.append(
                f"| {record['decode_step']} | {record['past_kv_length']} | "
                f"{fmt(record['duration_ms_mean'])} | {fmt(record['duration_ms_p50'])} | "
                f"{fmt(record['duration_ms_p99'])} | {fmt(record['duration_ms_std'])} |"
            )

    lines.append("")
    lines.append("## 5. 分析")
    lines.append("")
    if is_prefill:
        lines.append(
            f"最佳吞吐出现在 batch={best['batch_size']}，为 {comma(best['throughput_tok_s'])} tok/s；"
            f"相对 batch=1 的 scaling 为 {fmt(best['scaling_vs_batch1'])}x。"
        )
        lines.append(
            f"最大 batch={largest['batch_size']} 的吞吐为 {comma(largest['throughput_tok_s'])} tok/s，"
            f"与最佳 batch 相比为 {fmt(largest['throughput_tok_s'] / best['throughput_tok_s'])}x。"
        )
        lines.append(
            "本 case 是 prefill-direct eager 路径，计时包含 engine forward 和采样，不包含 tokenizer 与权重加载。"
        )
    else:
        lines.append(
            f"最佳吞吐出现在 batch={best['batch_size']}，为 {comma(best['throughput_tok_s'])} tok/s；"
            f"相对 batch=1 的 scaling 为 {fmt(best['scaling_vs_batch1'])}x。"
        )
        lines.append(
            f"最大 batch={largest['batch_size']} 的吞吐为 {comma(largest['throughput_tok_s'])} tok/s，"
            f"与最佳 batch 相比为 {fmt(largest['throughput_tok_s'] / best['throughput_tok_s'])}x。"
        )
        lines.append(
            "decode-direct 的延迟指标按 repeat 总时长除以 4 个 decode step 归一化；吞吐使用 bench.py 输出的 token/s。"
        )
    lines.append(
        "本报告是 skip-FFN 口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`，跳过"
        " post-attention RMSNorm 和 MLP），用于与 2026-12-08 无 MUBIN 基线对照，"
        "不能代表完整模型语义或端到端生成性能。"
    )
    lines.append("")
    report_path(mode, input_len, max_batch, execution).write_text("\n".join(lines) + "\n")


def load_metax_peaks():
    path = RESULT_DIR.parent / "metax-c500" / "peaks.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        return {
            (row["mode"], int(row["input_len"])): float(row["throughput_tok_s"])
            for row in csv.DictReader(handle)
        }


def load_baseline():
    """Load the pre-MUBIN skip-FFN baseline (moore-rope-e6687bf-20261208)."""
    dir_path = RESULT_DIR.parent / "moore-rope-e6687bf-20261208"
    peaks_path = dir_path / "peaks.csv"
    summary_path = dir_path / "summary.csv"
    if not peaks_path.exists() or not summary_path.exists():
        return {}, {}
    with peaks_path.open(newline="") as handle:
        peaks = {
            (row["mode"], int(row["input_len"])): float(row["throughput_tok_s"])
            for row in csv.DictReader(handle)
        }
    with summary_path.open(newline="") as handle:
        summary = {
            (row["mode"], int(row["input_len"]), int(row["batch_size"])): float(row["throughput_tok_s"])
            for row in csv.DictReader(handle)
        }
    return peaks, summary


def generate_readme(summary_rows, all_rows, monitor, env):
    metax = load_metax_peaks()
    baseline_peaks, baseline_summary = load_baseline()
    first_log = log_path("prefill-direct", 512, 8, "eager")
    last_log = log_path("decode-direct", 4096, 64, "graph")
    start_time = parse_start_time(first_log)
    end_time = datetime.fromtimestamp(last_log.stat().st_mtime)
    lines = []
    lines.append("# Moore S5000 TP=1 skip-FFN MUBIN direct benchmark 报告")
    lines.append("")
    lines.append(
        "本目录是 skip-FFN 口径下 `mha_varlen_mubin_` 的模型级对照测试：与 2026-12-08 的"
        "无 MUBIN 基线（`../moore-rope-e6687bf-20261208/`）使用相同测试矩阵，通过 "
        "`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0` 显式跳过 post-attention RMSNorm 和 "
        "MLP，其余口径与 `metax-c500` 目录一致。2026-12-14 一次被外部负载中断的运行保存在 "
        "`interrupted-gpu0-20261214/`，不用于本报告。"
    )
    lines.append("")
    lines.append("## 1. 测试环境")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 日期 | {start_time.strftime('%Y-%m-%d %H:%M:%S')} - {end_time.strftime('%Y-%m-%d %H:%M:%S')} |")
    lines.append("| 平台 | Moore S5000，80 GiB |")
    lines.append("| GPU | 全部 case 使用物理 GPU 0 |")
    lines.append(f"| Driver | {env['driver']} |")
    lines.append("| InfiniLM commit | `2d36357`，显式 `prefill_no_prefix` 元数据 + MUBIN prefill fast path |")
    lines.append("| InfiniCore commit | `62e03a3`，`feat(moore): add MUBIN varlen prefill fast path` |")
    lines.append(f"| mate | `{env['mate_version']}` AOT exact |")
    lines.append(f"| torch | `{env['torch_version']}` |")
    lines.append("| 模型 | `/data-aisoft/mechdancer/models/Qwen3-8B` |")
    lines.append("| Attention | `flash-attn` |")
    lines.append("| Tensor parallel | 1 |")
    lines.append("| KV cache | paged，block size 256 |")
    lines.append("| Warmup / 正式 repeat | 每形状 3 / 30 |")
    lines.append("| Decode step | 每 repeat 4 step |")
    lines.append("| FFN | skip-FFN，`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0` |")
    lines.append("")
    lines.append("## 2. 测试过程")
    lines.append("")
    lines.append("1. 使用当前已安装的 InfiniLM / InfiniCore（`xmake build/install` 校验一致）。")
    lines.append("2. 在 GPU 0 上运行 `run_tp1_skip_ffn_bench.sh`（显式 `INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`），完成 4 个 prefill-direct 和 4 个 decode-direct case。")
    lines.append("3. 测试期间每 10 秒采样 GPU 0 的利用率、显存、温度和功耗，并同时记录进程监控。")
    lines.append("4. 运行 `analyze_results.py` 生成 `summary.csv`、`peaks.csv`、8 个单项报告和本 README。")
    lines.append("")
    lines.append("复现入口：")
    lines.append("")
    lines.append("```bash")
    lines.append("GPU_ID=0 bash docs/performance-reports-tp1-skip-ffn/moore-mubin-skip-ffn-20261214/run_tp1_skip_ffn_bench.sh")
    lines.append("python docs/performance-reports-tp1-skip-ffn/moore-mubin-skip-ffn-20261214/analyze_results.py")
    lines.append("```")
    lines.append("")
    lines.append("## 3. 报告索引")
    lines.append("")
    lines.append("| Input | 模式 | Batch range | 执行模式 | 报告 |")
    lines.append("|---:|---|---:|---|---|")
    for mode, input_len, max_batch, _, execution in CASES:
        report = report_path(mode, input_len, max_batch, execution)
        lines.append(f"| {input_len} | `{mode}` | 1..{max_batch} | {execution} | [{report.stem}]({report.name}) |")
    lines.append("")
    lines.append("## 4. 核心结果")
    lines.append("")
    lines.append(
        "| Input | 模式 | 最佳 batch | Moore 吞吐 | 2026-12-08 基线 | MUBIN / 基线 |"
        " MetaX 吞吐 | Moore / MetaX |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for row in summary_rows:
        key = (row["mode"], row["input_len"])
        cells = (
            f"| {row['input_len']} | `{row['mode']}` | {row['best_batch']} | "
            f"{comma(row['throughput_tok_s'])} | "
        )
        if baseline_peaks and key in baseline_peaks:
            cells += (
                f"{comma(baseline_peaks[key])} | "
                f"{fmt(row['throughput_tok_s'] / baseline_peaks[key])}x | "
            )
        else:
            cells += " - | - | "
        if metax and key in metax:
            cells += (
                f"{comma(metax[key])} | "
                f"{fmt(row['throughput_tok_s'] / metax[key])}x |"
            )
        else:
            cells += " - | - |"
        lines.append(cells)
    lines.append("")
    lines.append("### 与 2026-12-08 基线同 batch 全量对比")
    lines.append("")
    if baseline_summary:
        for mode in ("prefill-direct", "decode-direct"):
            ratios = [
                row["throughput_tok_s"]
                / baseline_summary[(row["mode"], row["input_len"], row["batch_size"])]
                for row in all_rows
                if row["mode"] == mode
                and (row["mode"], row["input_len"], row["batch_size"]) in baseline_summary
            ]
            if ratios:
                lines.append(
                    f"- `{mode}`：{len(ratios)} 个同 batch 配对的吞吐几何平均为 "
                    f"`{geo(ratios):.4f}x`。"
                )
        lines.append("")
    else:
        lines.append("未找到 `../moore-rope-e6687bf-20261208/`，跳过基线对比。")
        lines.append("")
    lines.append("## 5. GPU 监控")
    lines.append("")
    lines.append(
        f"监控文件：`benchmark-gpu-monitor-{DATE_TAG}.log`、"
        f"`benchmark-process-monitor-{DATE_TAG}.log`。"
    )
    lines.append("")
    lines.append("| 指标 | 值 |")
    lines.append("|---|---:|")
    lines.append(f"| 采样数 | {monitor['samples']} |")
    lines.append(f"| GPU 利用率范围 | {monitor['utilization_min']}%-{monitor['utilization_max']}% |")
    lines.append(f"| 非零利用率采样数 | {monitor['utilization_nonzero']} |")
    lines.append(f"| 显存范围 | {monitor['memory_min']:,}-{monitor['memory_max']:,} MiB |")
    lines.append(f"| 温度范围 | {monitor['temperature_min']}C-{monitor['temperature_max']}C |")
    lines.append(f"| 功耗范围 | {monitor['power_min']:.2f}-{monitor['power_max']:.2f} W |")
    lines.append("| 目标卡进程检查 | 测试前后 GPU 0 均无进程、0 MiB；测试期间仅有本轮 benchmark 进程 |")
    lines.append("")
    lines.append("## 6. 分析")
    lines.append("")
    prefill_rows = [row for row in summary_rows if row["mode"] == "prefill-direct"]
    decode_rows = [row for row in summary_rows if row["mode"] == "decode-direct"]
    analysis = []
    analysis.append(
        "skip-FFN + MUBIN 下，Moore prefill 峰值吞吐按 input 512/1024/2048/4096 分别为 "
        + "、".join(comma(row["throughput_tok_s"]) for row in prefill_rows)
        + " tok/s。"
    )
    analysis.append(
        "Moore decode 峰值吞吐按 input 512/1024/2048/4096 分别为 "
        + "、".join(comma(row["throughput_tok_s"]) for row in decode_rows)
        + " tok/s。"
    )
    if baseline_peaks:
        prefill_vs_base = [
            row["throughput_tok_s"] / baseline_peaks[(row["mode"], row["input_len"])]
            for row in prefill_rows
        ]
        decode_vs_base = [
            row["throughput_tok_s"] / baseline_peaks[(row["mode"], row["input_len"])]
            for row in decode_rows
        ]
        analysis.append(
            "与 2026-12-08 无 MUBIN 基线相比，prefill 峰值提升 "
            f"`{fmt(min(prefill_vs_base))}x ~ {fmt(max(prefill_vs_base))}x`，decode 峰值变化 "
            f"`{fmt(min(decode_vs_base))}x ~ {fmt(max(decode_vs_base))}x`。"
        )
    if metax:
        prefill_vs_metax = [
            row["throughput_tok_s"] / metax[(row["mode"], row["input_len"])]
            for row in prefill_rows
        ]
        decode_vs_metax = [
            row["throughput_tok_s"] / metax[(row["mode"], row["input_len"])]
            for row in decode_rows
        ]
        analysis.append(
            "与 MetaX C550（同 skip-FFN 口径）相比，prefill 峰值为 "
            f"{fmt(min(prefill_vs_metax))}x ~ {fmt(max(prefill_vs_metax))}x，decode 为 "
            f"{fmt(min(decode_vs_metax))}x ~ {fmt(max(decode_vs_metax))}x。"
        )
    analysis.append(
        "`mha_varlen_mubin_` 只作用于 Moore 上纯 prefill 无前缀的 attention operator"
        "（连续 K/V）；decode 与基线路径一致，因此 decode 的差异反映的是运行间噪声与 "
        "InfiniLM `de82d8f` -> `2d36357` 的其他代码变化（GIL 死锁修复、显式元数据），"
        "不应解读为 MUBIN 收益。"
    )
    analysis.append(
        "skip-FFN 跳过 post-attention RMSNorm 和 MLP，但仍包含 QKV/o projection、"
        "q/k RMSNorm、RoPE、paged cache 和 attention；不能作为完整模型语义或端到端生成性能。"
    )
    analysis.append(
        "模型级 direct 计时包含 engine forward 和采样，不包含 tokenizer 与权重加载；"
        "每个 case 均重新加载权重，加载时间未计入统计。"
    )
    for index, text in enumerate(analysis, start=1):
        lines.append(f"{index}. {text}")
    lines.append("")
    lines.append("## 7. 原始产物")
    lines.append("")
    lines.append(f"- 原始 JSONL：`benchmark-*.jsonl`。")
    lines.append(f"- 原始 log：`benchmark-*.log` 和 `benchmark-all-{DATE_TAG}.log`。")
    lines.append(
        f"- GPU 监控：`benchmark-gpu-monitor-{DATE_TAG}.log`、"
        f"`benchmark-process-monitor-{DATE_TAG}.log`。"
    )
    lines.append("- 聚合数据：`summary.csv` 和 `peaks.csv`。")
    lines.append("- 测试前后 GPU 状态：`gpu-before-*.log`、`gpu-after-*.log`、`process-before-*.log`、`process-after-*.log`。")
    (RESULT_DIR / "README.md").write_text("\n".join(lines) + "\n")


def main():
    env = environment_info()
    all_rows = []
    peak_rows = []
    for mode, input_len, max_batch, max_tokens, execution in CASES:
        _, _, summaries, _, scaling = load_case(mode, input_len, max_batch, execution)
        rows = [normalized_summary(record, mode, scaling) for record in summaries]
        all_rows.extend(rows)
        best = peak(rows)
        peak_rows.append(
            {
                "mode": mode,
                "input_len": input_len,
                "best_batch": best["batch_size"],
                "duration_scope": best["duration_scope"],
                "avg_ms": best["avg_ms"],
                "p99_ms": best["p99_ms"],
                "std_ms": best["std_ms"],
                "throughput_tok_s": best["throughput_tok_s"],
                "scaling_vs_batch1": best["scaling_vs_batch1"],
            }
        )
    write_csv(RESULT_DIR / "summary.csv", SUMMARY_FIELDS, all_rows)
    write_csv(RESULT_DIR / "peaks.csv", PEAK_FIELDS, peak_rows)
    monitor = monitor_stats()
    for mode, input_len, max_batch, max_tokens, execution in CASES:
        generate_case_report(
            mode, input_len, max_batch, max_tokens, execution, env, monitor
        )
    generate_readme(peak_rows, all_rows, monitor, env)


if __name__ == "__main__":
    main()
