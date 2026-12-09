#!/usr/bin/env python3

import csv
import json
import re
import statistics
import subprocess
from datetime import datetime
from pathlib import Path


RESULT_DIR = Path(__file__).resolve().parent
DATE_TAG = "20261208"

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


def command_for(mode, input_len, max_batch, max_tokens, execution):
    if max_batch <= 8:
        batches = ",".join(str(value) for value in range(1, max_batch + 1))
    else:
        batches = f'"$(seq -s, 1 {max_batch})"'
    visible_device = "1"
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


def git_short(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "--short", "HEAD"], text=True
    ).strip()


def environment_info():
    import torch
    import mate

    before = (RESULT_DIR / f"gpu-before-{DATE_TAG}.log").read_text(errors="replace")
    driver = re.search(r"Driver Version\s*:\s*(.+)", before)
    gpu_name = re.search(r"^\s*0\s+(MTT S\d+)\s*\|", before, re.MULTILINE)
    return {
        "infinilm_commit": git_short("/workspace/InfiniLM"),
        "infinicore_commit": git_short("/workspace/InfiniCore"),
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
    gpu_label = "物理 GPU 1"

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
    lines.append("| FFN | `skip_ffn=true`，源码级测试开关 |")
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
        "本报告的 `skip_ffn=true` 是 `TextDecoderLayer::forward` 中的源码级硬编码测试开关，"
        "跳过 post-attention RMSNorm 和 MLP，因此不能代表完整模型语义或端到端生成质量。"
    )
    lines.append("")
    report_path(mode, input_len, max_batch, execution).write_text("\n".join(lines) + "\n")


def load_metax_peaks():
    path = RESULT_DIR.parent / "metax-c500" / "peaks.csv"
    with path.open(newline="") as handle:
        return {(row["mode"], int(row["input_len"])): row for row in csv.DictReader(handle)}


def generate_readme(summary_rows, monitor, env):
    metax = load_metax_peaks()
    first_start = parse_start_time(log_path(*CASES[0][:4])) if False else None
    first_log = log_path("prefill-direct", 512, 8, "eager")
    last_log = log_path("decode-direct", 4096, 64, "graph")
    start_time = parse_start_time(first_log)
    end_time = datetime.fromtimestamp(last_log.stat().st_mtime)
    lines = []
    lines.append("# Moore S5000 TP=1 skip-FFN direct benchmark 报告")
    lines.append("")
    lines.append(
        "本目录收录 Moore S5000、TP=1 上 `prefill-direct` 和 `decode-direct` 的 skip-FFN 测试过程、"
        "原始数据和聚合分析。测试口径与 `metax-c500` 目录保持一致。"
    )
    lines.append("")
    lines.append("## 1. 测试环境")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 日期 | {start_time.strftime('%Y-%m-%d %H:%M:%S')} - {end_time.strftime('%Y-%m-%d %H:%M:%S')} |")
    lines.append("| 平台 | Moore S5000，80 GiB |")
    lines.append("| GPU | 全部 case 使用物理 GPU 1 |")
    lines.append(f"| Driver | {env['driver']} |")
    lines.append(f"| InfiniLM commit | `{env['infinilm_commit']}`，包含 `8bda279` skip-FFN 和 GIL 死锁修复 |")
    lines.append(f"| InfiniCore commit | `{env['infinicore_commit']}`，已完整重编译并安装 |")
    lines.append(f"| mate | `{env['mate_version']}` AOT exact |")
    lines.append(f"| torch | `{env['torch_version']} |")
    lines.append("| 模型 | `/data-aisoft/mechdancer/models/Qwen3-8B` |")
    lines.append("| Attention | `flash-attn` |")
    lines.append("| Tensor parallel | 1 |")
    lines.append("| KV cache | paged，block size 256 |")
    lines.append("| Warmup / 正式 repeat | 每形状 3 / 30 |")
    lines.append("| Decode step | 每 repeat 4 step |")
    lines.append("| FFN | `skip_ffn=true`，源码级硬编码测试开关 |")
    lines.append("")
    lines.append("## 2. 测试过程")
    lines.append("")
    lines.append("1. 执行 `./build_infinilm.sh` 重新编译并安装 InfiniLM。")
    lines.append("2. 将 InfiniCore 精确切换到 `e6687bf`，执行完整 `xmake build/install`。")
    lines.append("3. 重新编译并安装 InfiniLM。")
    lines.append("4. 按指定使用 GPU 1 运行 `run_tp1_skip_ffn_bench.sh`，完成 4 个 prefill-direct 和 4 个 decode-direct case。")
    lines.append("5. 测试期间每 10 秒采样 GPU 1 的利用率、显存、温度和功耗，并同时记录进程监控。")
    lines.append("6. 运行 `analyze_results.py` 生成 `summary.csv`、`peaks.csv`、8 个单项报告和本 README。")
    lines.append("")
    lines.append("复现入口：")
    lines.append("")
    lines.append("```bash")
    lines.append("GPU_ID=1 MAX_IDLE_MEMORY_MB=256 bash docs/performance-reports-tp1-skip-ffn/moore-rope-e6687bf-20261208/run_tp1_skip_ffn_bench.sh")
    lines.append("python docs/performance-reports-tp1-skip-ffn/moore-rope-e6687bf-20261208/analyze_results.py")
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
    lines.append("| Input | 模式 | 最佳 batch | Moore 吞吐 | MetaX 吞吐 | Moore / MetaX |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    for row in summary_rows:
        key = (row["mode"], row["input_len"])
        metax_row = metax[key]
        ratio = row["throughput_tok_s"] / float(metax_row["throughput_tok_s"])
        lines.append(
            f"| {row['input_len']} | `{row['mode']}` | {row['best_batch']} | "
            f"{comma(row['throughput_tok_s'])} | {comma(float(metax_row['throughput_tok_s']))} | "
            f"{fmt(ratio)}x |"
        )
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
    lines.append("| 目标卡进程检查 | 开始时 GPU 1 利用率 0%，有外部 TP8 进程 107 MiB 上下文；期间该进程在 GPU 1 计算 0%；结束后 GPU 1 无进程、0 MiB |")
    lines.append("")
    lines.append("按用户指定，本轮接受 GPU 1 上不超过 256 MiB 的外部上下文；测试结束后 GPU 1 完全释放。")
    lines.append("")
    lines.append("## 6. 分析")
    lines.append("")
    prefill_rows = [row for row in summary_rows if row["mode"] == "prefill-direct"]
    decode_rows = [row for row in summary_rows if row["mode"] == "decode-direct"]
    lines.append(
        "1. skip-FFN 后，Moore prefill 峰值吞吐按 input 512/1024/2048/4096 分别为 "
        + "、".join(comma(row["throughput_tok_s"]) for row in prefill_rows)
        + " tok/s。"
    )
    lines.append(
        "2. Moore decode 峰值吞吐按 input 512/1024/2048/4096 分别为 "
        + "、".join(comma(row["throughput_tok_s"]) for row in decode_rows)
        + " tok/s。"
    )
    lines.append("3. 与 2026-12-06 基线相比，prefill 同 batch 吞吐几何平均提升 15.53%；4096/batch=1 延迟降低 19.197 ms。")
    lines.append("4. decode peak 变化为 0.972x ~ 1.018x，同 batch 几何平均 0.999x，收益不明确；decode 每步 RoPE 工作量远小于 prefill。")
    lines.append("5. 与 MetaX 相比，prefill 差距从 0.663x ~ 0.786x 收窄到 0.780x ~ 0.892x；decode 仍约 0.54x ~ 0.59x。")
    lines.append(
        "6. `skip_ffn=true` 跳过 post-attention RMSNorm 和 MLP，但仍包含 QKV/o projection、"
        "q/k RMSNorm、RoPE、paged cache 和 attention；不能作为完整模型语义或端到端生成性能。"
    )
    lines.append(
        "7. 每个 case 均重新加载权重；权重加载时间未计入 direct benchmark 的 avg/min/p50/p95/p99/max。"
    )
    lines.append("")
    lines.append("## 7. 原始产物")
    lines.append("")
    lines.append(f"- 原始 JSONL：`benchmark-*.jsonl`。")
    lines.append(f"- 原始 log：`benchmark-*.log` 和 `benchmark-all-{DATE_TAG}.log`。")
    lines.append(
        f"- GPU 监控：`benchmark-gpu-monitor-{DATE_TAG}.log`、"
        f"`benchmark-process-monitor-{DATE_TAG}.log`。"
    )
    lines.append("- RoPE 前后对比：`rope-optimization-comparison.csv`、`rope-optimization-peaks.csv`、`rope-optimization-summary.md`。")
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
    generate_readme(peak_rows, monitor, env)


if __name__ == "__main__":
    main()
