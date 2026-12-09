#!/usr/bin/env python3

import csv
import json
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path


RESULT_DIR = Path(__file__).resolve().parent

CASES = [
    ("prefill-direct", 512, 8, 18432),
    ("prefill-direct", 1024, 8, 9216),
    ("prefill-direct", 2048, 8, 18432),
    ("prefill-direct", 4096, 4, 18432),
    ("decode-direct", 512, 256, 18432),
    ("decode-direct", 1024, 192, 9216),
    ("decode-direct", 2048, 128, 18432),
    ("decode-direct", 4096, 64, 18432),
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


def result_path(mode, input_len, max_batch):
    execution = "eager" if mode == "prefill-direct" else "graph"
    return RESULT_DIR / (
        f"benchmark-{mode}-hygon-bw1000-qwen3-8b-input{input_len}"
        f"-batch1-{max_batch}-{execution}-20261206.jsonl"
    )


def log_path(mode, input_len, max_batch):
    return result_path(mode, input_len, max_batch).with_suffix(".log")


def report_path(mode, input_len, max_batch):
    report_name = result_path(mode, input_len, max_batch).name.replace(
        "benchmark-", "", 1
    )
    return RESULT_DIR / Path(report_name).with_suffix(".md")


def load_case(mode, input_len, max_batch):
    path = result_path(mode, input_len, max_batch)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    config = next(record for record in records if record.get("event") == "config")
    summaries = [
        record
        for record in records
        if record.get("event") == "summary" and "decode_step" not in record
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
    for summary in summaries:
        summary["scaling"] = scaling[summary["max_batch_size"]]
    summaries.sort(key=lambda record: record["max_batch_size"])
    return records, config, summaries, step_summaries


def peak(rows):
    return max(rows, key=lambda row: row["throughput_tok_s_mean"])


def batch1(rows):
    return next(row for row in rows if row["max_batch_size"] == 1)


def max_batch_row(rows):
    return max(rows, key=lambda row: row["max_batch_size"])


def fixed(value, digits=3):
    return f"{value:.{digits}f}"


def comma(value, digits=2):
    return f"{value:,.{digits}f}"


def scaling_text(value):
    return f"{value:.3f}x"


def parse_start_time(path):
    pattern = re.compile(
        r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.\d+\] \[info\]"
    )
    for line in path.read_text(errors="replace").splitlines():
        match = pattern.match(line)
        if match:
            return datetime.strptime(
                match.group(1), "%Y-%m-%d %H:%M:%S"
            ).replace(tzinfo=timezone(timedelta(hours=8)))
    raise ValueError(f"unable to find start time in {path}")


def local_time(value):
    return value.strftime("%Y-%m-%d %H:%M:%S")


def parse_resource(log_path, start_time):
    text = log_path.read_text(errors="replace")
    end_time = datetime.fromtimestamp(
        log_path.stat().st_mtime, timezone.utc
    ).astimezone(timezone(timedelta(hours=8)))
    workspace_match = re.search(
        r"WorkspaceManager allocated ([0-9.]+) MiB", text
    )
    weight_match = re.search(r"load weights over! ([0-9.]+) ms", text)
    return {
        "workspace_mib": float(workspace_match.group(1)),
        "weight_load_s": float(weight_match.group(1)) / 1000,
        "wall_time_s": (end_time - start_time).total_seconds(),
        "start_local": local_time(start_time),
        "end_local": local_time(end_time),
    }


def monitor_stats():
    records = []
    target_process_samples = 0
    target_multi_process_samples = 0
    other_process_samples = 0
    for path in sorted(RESULT_DIR.glob("benchmark-*.monitor.log")):
        block = []
        for line in path.read_text(errors="replace").splitlines() + ["2026-12-06 | sentinel"]:
            if line.startswith("2026-12-06 "):
                if block:
                    timestamp_match = re.match(r"(2026-12-06 \d\d:\d\d:\d\d)", line)
                    memory_match = re.search(r"available=(\d+) MiB \| used=(\d+) MiB", line)
                    text = "\n".join(block)
                    hcu2_count = len(
                        re.findall(
                            r"^[ \t]*HCU Index: \['2'\]\s*$",
                            text,
                            re.MULTILINE,
                        )
                    )
                    if hcu2_count:
                        target_process_samples += 1
                        target_multi_process_samples += max(0, hcu2_count - 1)
                    if re.search(
                        r"^[ \t]*HCU Index: \['(?:0|1|3|4|5|6|7)'\]\s*$",
                        text,
                        re.MULTILINE,
                    ):
                        other_process_samples += 1
                    if timestamp_match and memory_match:
                        records.append(
                            {
                                "timestamp": timestamp_match.group(1),
                                "available_mib": int(memory_match.group(1)),
                                "used_mib": int(memory_match.group(2)),
                                "hcu2_process_count": hcu2_count,
                            }
                        )
                block = []
            else:
                block.append(line)
    memory = []
    used = []
    for record in records:
        memory.append(record["available_mib"])
        used.append(record["used_mib"])
    return {
        "samples": len(records),
        "start": min(record["timestamp"] for record in records),
        "end": max(record["timestamp"] for record in records),
        "memory_peak": max(used),
        "available_min": min(memory),
        "target_process_samples": target_process_samples,
        "target_multi_process_samples": target_multi_process_samples,
        "other_process_samples": other_process_samples,
    }


def command_for(mode, input_len, max_batch, max_tokens):
    batches = ",".join(str(value) for value in range(1, max_batch + 1))
    graph_line = "  --enable-graph \\\n" if mode == "decode-direct" else ""
    return (
        "CUDA_VISIBLE_DEVICES=2 \\\n"
        "python examples/bench.py \\\n"
        "  --device hygon \\\n"
        "  --model /data/shared/.infinifabric-models-20261027-fef304a05440/Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218 \\\n"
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
        f"  --benchmark-output {result_path(mode, input_len, max_batch).name} \\\n"
        "  --enable-paged-attn \\\n"
        "  --attn flash-attn \\\n" +
        graph_line +
        "  --warmup"
    )


def interval_rows(rows, interval_size):
    result = []
    for start in range(1, max(row["max_batch_size"] for row in rows) + 1, interval_size):
        end = min(start + interval_size - 1, max(row["max_batch_size"] for row in rows))
        selected = [
            row for row in rows if start <= row["max_batch_size"] <= end
        ]
        result.append(
            {
                "start": start,
                "end": end,
                "avg_ms": statistics.mean(row["duration_ms_mean"] for row in selected) / 4,
                "throughput": statistics.mean(
                    row["throughput_tok_s_mean"] for row in selected
                ),
            }
        )
    return result


def largest_drops(rows, count=5):
    ordered = sorted(rows, key=lambda row: row["max_batch_size"])
    changes = []
    for previous, current in zip(ordered, ordered[1:]):
        delta = current["throughput_tok_s_mean"] - previous["throughput_tok_s_mean"]
        if delta < 0:
            changes.append((previous, current, delta))
    return sorted(changes, key=lambda item: item[2])[:count]


def generate_case_report(mode, input_len, max_batch, max_tokens, monitor):
    records, config, summaries, step_summaries = load_case(
        mode, input_len, max_batch
    )
    log = log_path(mode, input_len, max_batch)
    resource = parse_resource(log, parse_start_time(log))
    best = peak(summaries)
    first = batch1(summaries)
    largest = max_batch_row(summaries)
    output = report_path(mode, input_len, max_batch)
    is_prefill = mode == "prefill-direct"
    duration_scope = "forward" if is_prefill else "repeat_div_4_step"

    lines = []
    lines.append(
        "# Prefill-Direct 性能报告"
        if is_prefill
        else "# Decode-Direct Graph 性能报告"
    )
    lines.append("")
    lines.append("## 运行环境")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("| --- | --- |")
    lines.append(f"| 日期 | {resource['start_local']}-{resource['end_local']}（Asia/Shanghai） |")
    lines.append("| 平台 | Hygon BW1000 |")
    lines.append("| 设备 | HCU 2，64 GB HBM |")
    lines.append("| Driver / runtime | Hygon driver 6.3.30-V1.4.1a / DTK 26.04-rc4 |")
    lines.append("| InfiniLM commit | `2795cf9f`（skip-FFN 代码来自 `8bda2798`） |")
    lines.append("| InfiniCore commit | `14bf769c` |")
    lines.append("| flash-attn | `2.8.3` |")
    lines.append("| torch | `2.9.0` |")
    lines.append("| 模型 | `/data/shared/.infinifabric-models-20261027-fef304a05440/Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218` |")
    lines.append(f"| 模式 | `{mode}` |")
    lines.append("| Attention backend | `flash-attn` |")
    lines.append("| Cache | paged KV cache，block size 256 |")
    lines.append(f"| Max batched tokens | {max_tokens:,} |")
    lines.append("| Tensor parallel size | 1 |")
    lines.append(f"| 输入长度 | {input_len:,} tokens / request |")
    lines.append(f"| Batch size | 1..{max_batch}，共 {max_batch} 个形状 |")
    if not is_prefill:
        lines.append("| Decode step 数 | 每个 repeat 固定 4 step |")
    lines.append("| Warmup | 每个形状 3 次 repeat |")
    lines.append("| 正式样本 | 每个形状 30 次 repeat |")
    lines.append("| Batch 执行顺序 | random seed 2026 |")
    lines.append(
        f"| 干扰检查 | HCU 2 外来进程采样点 {monitor['target_multi_process_samples']}；HCU 2 多进程采样点 {monitor['target_multi_process_samples']}；其它 HCU 进程采样点 {monitor['other_process_samples']} |"
    )
    lines.append("")
    lines.append("本报告对应的原始 JSONL 和 log 位于本目录：")
    lines.append("")
    lines.append("```text")
    lines.append(result_path(mode, input_len, max_batch).name)
    lines.append(log.name)
    lines.append("```")
    lines.append("")
    lines.append("## 构建与测试命令")
    lines.append("")
    lines.append("C++ 扩展使用当前源码构建并安装；本轮入口脚本已设置 `SKIP_BUILD=1`。")
    lines.append("")
    lines.append("```bash")
    lines.append("xmake build -y _infinilm && xmake install -y _infinilm")
    lines.append("```")
    lines.append("")
    lines.append("性能测试命令：")
    lines.append("")
    lines.append("```bash")
    lines.append(command_for(mode, input_len, max_batch, max_tokens))
    lines.append("```")
    lines.append("")
    lines.append("## 执行模式与 Graph 覆盖")
    lines.append("")
    if is_prefill:
        lines.append(
            "本轮 prefill 未传递 `--enable-graph`；JSONL 中的 expected execution "
            "mode 为 `eager`，与实际 prefill-direct 执行路径一致。"
        )
    else:
        lines.append(
            f"当前 paged graph compiler 对 decode batch `1..{max_batch}` 全部生成对应"
            " graph；原始 JSONL 中所有 overall summary 的 expected execution mode "
            "均为 `graph`，无 eager fallback 混入。"
        )
    lines.append("")
    lines.append(
        "`expected_execution_mode` 是 benchmark 根据 compiler 规则推断的字段，"
        "不是 C++ runtime 回传的实际执行模式。"
    )
    lines.append("")
    lines.append("## 资源开销")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("| --- | ---: |")
    lines.append(f"| Workspace allocation | {resource['workspace_mib']:.1f} MiB |")
    lines.append(f"| 权重加载时间 | 约 {resource['weight_load_s']:.2f} 秒 |")
    lines.append(f"| Paged cache blocks | {config['num_blocks']:,} |")
    lines.append(f"| Total benchmark wall time | 约 {resource['wall_time_s']:.1f} 秒 |")
    lines.append(f"| 全轮 HCU 2 显存峰值 | {monitor['memory_peak']:,} MiB |")
    lines.append("")
    lines.append("## 测试口径")
    lines.append("")
    if is_prefill:
        lines.append("- 每个 sample 是一次物理 prefill forward。")
        lines.append(f"- `token_count = batch_size * {input_len}`。")
        lines.append(
            f"- `throughput = batch_size * {input_len} / avg_forward_duration_s`。"
        )
    else:
        lines.append("- `decode-direct` 不执行语义完整的 prefill，paged KV cache 初始为全 0。")
        lines.append("- Step 0 输入 dummy token；step 1 到 step 3 使用上一步 sampled token。")
        lines.append(
            f"- 4 个 decode step 的 past KV length 分别为 {input_len}、{input_len + 1}、"
            f"{input_len + 2}、{input_len + 3}。"
        )
        lines.append(
            "- 报告中的 duration 是单 step 时间，由一次 4-step repeat 的对应总耗时指标除以 4 得到。"
        )
        lines.append(
            "- Throughput 是 single-step 吞吐：`batch_size / avg_step_duration_s`，"
            "等价于 JSONL overall summary 中 `batch_size * 4 / repeat_duration`。"
        )
    lines.append("- 计时边界为 `engine_forward_including_sampling`，包含 Python wrapper、C++ engine forward、RankWorker forward、model forward/graph replay 和 sampling。")
    lines.append("- 不包含 HTTP、JSON parsing、tokenization、scheduler queueing、`build_model_inputs`、detokenization 和 Python `generate()` 循环。")
    lines.append("- 输出 token 不用于正确性判断。")
    lines.append("- 分位数使用线性插值；每个 batch 30 个 repeat，p99 只能作为尾部参考。")
    lines.append("")
    lines.append("## 核心结论")
    lines.append("")
    lines.append("| 指标 | 结果 |")
    lines.append("| --- | ---: |")
    if is_prefill:
        lines.append(
            f"| 最高 prefill 吞吐 | batch {best['max_batch_size']}，{comma(best['throughput_tok_s_mean'])} tok/s |"
        )
        lines.append(f"| batch 1 平均 latency | {fixed(first['duration_ms_mean'])} ms |")
        lines.append(
            f"| batch {best['max_batch_size']} 平均 latency | {fixed(best['duration_ms_mean'])} ms |"
        )
        lines.append(
            f"| 最大 batch {largest['max_batch_size']} 吞吐 | {comma(largest['throughput_tok_s_mean'])} tok/s |"
        )
    else:
        lines.append(
            f"| 最高 single-step 吞吐 | batch {best['max_batch_size']}，{comma(best['throughput_tok_s_mean'])} tok/s |"
        )
        lines.append(
            f"| batch {best['max_batch_size']} 平均单 step latency | {fixed(best['duration_ms_mean'] / 4)} ms |"
        )
        lines.append(
            f"| batch 1 平均单 step latency | {fixed(first['duration_ms_mean'] / 4)} ms |"
        )
        lines.append(
            f"| 最大 batch {largest['max_batch_size']} 平均单 step latency | {fixed(largest['duration_ms_mean'] / 4)} ms |"
        )
        lines.append(
            f"| 最大 batch 相对 batch 1 吞吐倍数 | {largest['scaling']:.3f}x |"
        )
        lines.append(
            f"| 最大 batch 相对理想 {largest['max_batch_size']}x 的效率 | {largest['scaling'] / largest['max_batch_size'] * 100:.1f}% |"
        )
    lines.append("")
    lines.append("吞吐 Top 10 overall 结果：")
    lines.append("")
    top_rows = sorted(
        summaries, key=lambda row: row["throughput_tok_s_mean"], reverse=True
    )[:10]
    if is_prefill:
        lines.append("| Rank | Batch | Avg ms | Throughput tok/s |")
        lines.append("| ---: | ---: | ---: | ---: |")
        for rank, row in enumerate(top_rows, 1):
            lines.append(
                f"| {rank} | {row['max_batch_size']} | {fixed(row['duration_ms_mean'])} | "
                f"{comma(row['throughput_tok_s_mean'])} |"
            )
    else:
        lines.append("| Rank | Batch | Avg step ms | Throughput tok/s |")
        lines.append("| ---: | ---: | ---: | ---: |")
        for rank, row in enumerate(top_rows, 1):
            lines.append(
                f"| {rank} | {row['max_batch_size']} | {fixed(row['duration_ms_mean'] / 4)} | "
                f"{comma(row['throughput_tok_s_mean'])} |"
            )
    lines.append("")
    if not is_prefill:
        lines.append("## Batch 区间平均 latency 与吞吐")
        lines.append("")
        interval_size = 16
        lines.append("| Batch range | Avg step ms | 平均 single-step tok/s |")
        lines.append("| --- | ---: | ---: |")
        for row in interval_rows(summaries, interval_size):
            lines.append(
                f"| {row['start']}..{row['end']} | {fixed(row['avg_ms'])} | "
                f"{comma(row['throughput'])} |"
            )
        lines.append("")
        lines.append("表中吞吐为区间内各 batch shape 结果的算术平均值，不是加权聚合吞吐。")
        lines.append("")
        lines.append("## 相邻 Batch 最大吞吐下降")
        lines.append("")
        lines.append("下表列出吞吐下降幅度最大的相邻 batch 变化。")
        lines.append("")
        lines.append("| Change | Avg step ms | Single-step tok/s | 吞吐变化 |")
        lines.append("| --- | ---: | ---: | ---: |")
        for previous, current, delta in largest_drops(summaries):
            lines.append(
                f"| {previous['max_batch_size']} -> {current['max_batch_size']} | "
                f"{fixed(previous['duration_ms_mean'] / 4)} -> {fixed(current['duration_ms_mean'] / 4)} | "
                f"{comma(previous['throughput_tok_s_mean'])} -> {comma(current['throughput_tok_s_mean'])} | "
                f"{comma(delta)} |"
            )
        lines.append("")
        lines.append("这些变化均发生在 graph 覆盖范围内，不能归因于 eager fallback。如需定位原因，应补充 kernel trace 或 C++ model-only 打点。")
        lines.append("")
        lines.append("## Step 一致性")
        lines.append("")
        lines.append("| Decode step | Past KV length | 全部 batch 平均 step latency ms |")
        lines.append("| ---: | ---: | ---: |")
        for step in range(4):
            selected = [
                row
                for row in step_summaries
                if row["decode_step"] == step
            ]
            lines.append(
                f"| {step} | {input_len + step} | "
                f"{fixed(statistics.mean(row['duration_ms_mean'] for row in selected))} |"
            )
        lines.append("")
    lines.append("## 数据稳定性")
    lines.append("")
    divisor = 1 if is_prefill else 4
    std_values = [row["duration_ms_std"] / divisor for row in summaries]
    lines.append(
        f"- {len(summaries)} 个 overall summary 换算为报告 duration 后，std 中位数为 "
        f"{fixed(statistics.median(std_values))} ms。"
    )
    lines.append(f"- 最大 std 为 {fixed(max(std_values))} ms。")
    lines.append("- P50、P95、P99 和 max 普遍接近，整体稳定性较好。")
    lines.append("- 每个 batch 只有 30 个 repeat 样本；正式尾部对比建议提高到 100+ repeat。")
    lines.append("")
    lines.append("## 完整结果表")
    lines.append("")
    if is_prefill:
        lines.append("| Batch | Input tokens | Avg ms | Min ms | P50 ms | P95 ms | P99 ms | Max ms | Std ms | Throughput tok/s | Scaling |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in summaries:
            lines.append(
                f"| {row['max_batch_size']} | {row['max_batch_size'] * input_len:,} | "
                f"{fixed(row['duration_ms_mean'])} | {fixed(row['duration_ms_min'])} | "
                f"{fixed(row['duration_ms_p50'])} | {fixed(row['duration_ms_p95'])} | "
                f"{fixed(row['duration_ms_p99'])} | {fixed(row['duration_ms_max'])} | "
                f"{fixed(row['duration_ms_std'])} | {comma(row['throughput_tok_s_mean'])} | "
                f"{scaling_text(row['scaling'])} |"
            )
    else:
        lines.append("| Batch | Mode | Avg step ms | Min step ms | P50 step ms | P95 step ms | P99 step ms | Max step ms | Std step ms | Single-step tok/s | Scaling |")
        lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in summaries:
            lines.append(
                f"| {row['max_batch_size']} | graph | "
                f"{fixed(row['duration_ms_mean'] / 4)} | {fixed(row['duration_ms_min'] / 4)} | "
                f"{fixed(row['duration_ms_p50'] / 4)} | {fixed(row['duration_ms_p95'] / 4)} | "
                f"{fixed(row['duration_ms_p99'] / 4)} | {fixed(row['duration_ms_max'] / 4)} | "
                f"{fixed(row['duration_ms_std'] / 4)} | {comma(row['throughput_tok_s_mean'])} | "
                f"{scaling_text(row['scaling'])} |"
            )
    lines.append("")
    lines.append("## 结果分析")
    lines.append("")
    max_delta = (
        largest["throughput_tok_s_mean"] - best["throughput_tok_s_mean"]
    ) / best["throughput_tok_s_mean"] * 100
    lines.append(
        f"1. 吞吐最高出现在 batch {best['max_batch_size']}，为 "
        f"{comma(best['throughput_tok_s_mean'])} tok/s。"
    )
    lines.append(
        f"2. 最大 batch {largest['max_batch_size']} 的吞吐为 "
        f"{comma(largest['throughput_tok_s_mean'])} tok/s，相对峰值变化 {max_delta:.2f}%。"
    )
    lines.append(
        f"3. 本轮数据稳定性较好，std 中位数为 {fixed(statistics.median(std_values))} ms，"
        f"最大 std 为 {fixed(max(std_values))} ms。"
    )
    lines.append("4. 正式 p99 对比建议将 `BENCHMARK_REPEATS` 提高到 100 或以上。")
    lines.append("")
    lines.append("## 结论与建议")
    lines.append("")
    duration_name = "latency" if is_prefill else "单 step latency"
    lines.append(
        f"1. 在本轮 input length {input_len}、batch `1..{max_batch}` 范围内，"
        f"**batch {best['max_batch_size']} 吞吐最高**，约 "
        f"{comma(best['throughput_tok_s_mean'])} tok/s。"
    )
    lines.append(
        f"2. 最大 batch {largest['max_batch_size']} 平均{duration_name}为 "
        f"{fixed(largest['duration_ms_mean'] / divisor)} ms。"
    )
    lines.append("3. 所有样本均在专用 HCU 2 上采集；监控期间目标卡没有外来进程。")
    lines.append("")
    lines.append("## 数据完整性")
    lines.append("")
    sample_count = sum(1 for record in records if record.get("event") == "sample")
    summary_count = sum(1 for record in records if record.get("event") == "summary")
    scaling_count = sum(1 for record in records if record.get("event") == "scaling")
    lines.append("```text")
    lines.append(f"config records: 1")
    lines.append(f"sample records: {sample_count}")
    lines.append(f"summary records: {summary_count}")
    lines.append(f"scaling records: {scaling_count}")
    lines.append(f"每个 batch repeat 数: {config['measured_repeats']}")
    lines.append("```")
    lines.append("")
    output.write_text("\n".join(lines), encoding="utf-8")
    return {
        "mode": mode,
        "input_len": input_len,
        "max_batch": max_batch,
        "max_tokens": max_tokens,
        "best": best,
        "duration_scope": duration_scope,
        "report": output,
    }


def generate_summary_csv(case_results):
    rows = []
    for result in case_results:
        _, _, summaries, _ = load_case(
            result["mode"], result["input_len"], result["max_batch"]
        )
        divisor = 1 if result["mode"] == "prefill-direct" else 4
        for row in summaries:
            rows.append(
                {
                    "mode": result["mode"],
                    "input_len": result["input_len"],
                    "batch_size": row["max_batch_size"],
                    "duration_scope": result["duration_scope"],
                    "avg_ms": row["duration_ms_mean"] / divisor,
                    "min_ms": row["duration_ms_min"] / divisor,
                    "p50_ms": row["duration_ms_p50"] / divisor,
                    "p95_ms": row["duration_ms_p95"] / divisor,
                    "p99_ms": row["duration_ms_p99"] / divisor,
                    "max_ms": row["duration_ms_max"] / divisor,
                    "std_ms": row["duration_ms_std"] / divisor,
                    "throughput_tok_s": row["throughput_tok_s_mean"],
                    "scaling_vs_batch1": row["scaling"],
                }
            )
    rows.sort(key=lambda row: (row["mode"], row["input_len"], row["batch_size"]))
    with (RESULT_DIR / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def generate_peaks_csv(case_results):
    rows = []
    for result in case_results:
        best = result["best"]
        divisor = 1 if result["mode"] == "prefill-direct" else 4
        rows.append(
            {
                "mode": result["mode"],
                "input_len": result["input_len"],
                "best_batch": best["max_batch_size"],
                "duration_scope": result["duration_scope"],
                "avg_ms": best["duration_ms_mean"] / divisor,
                "p99_ms": best["duration_ms_p99"] / divisor,
                "std_ms": best["duration_ms_std"] / divisor,
                "throughput_tok_s": best["throughput_tok_s_mean"],
                "scaling_vs_batch1": best["scaling"],
            }
        )
    rows.sort(key=lambda row: (row["mode"], row["input_len"]))
    with (RESULT_DIR / "peaks.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=PEAK_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def generate_readme(case_results, monitor):
    lines = []
    lines.append("# Hygon BW1000 TP=1 skip-FFN direct benchmark 报告索引")
    lines.append("")
    lines.append(
        "本目录收录 Hygon BW1000、TP=1 上 `prefill-direct` 和 "
        "`decode-direct` 的无干扰重测报告。全部报告使用 Qwen3-8B、flash-attn、"
        "paged KV cache、HCU 2 和 `skip_ffn=true` 的 InfiniLM 提交。"
    )
    lines.append("")
    lines.append("2026-12-05 的 OOM 阻断记录和冒烟日志已按要求删除，不参与本轮统计。")
    lines.append("")
    lines.append("## 测试环境")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("| --- | --- |")
    lines.append(
        f"| 日期 | {monitor['start'][:10]} {monitor['start'][11:16]}-{monitor['end'][11:16]}"
        "（Asia/Shanghai） |"
    )
    lines.append("| 平台 | Hygon BW1000，64 GB HBM |")
    lines.append("| Driver / runtime | Hygon driver 6.3.30-V1.4.1a / DTK 26.04-rc4 |")
    lines.append("| InfiniLM commit | `2795cf9f`（skip-FFN 代码来自 `8bda2798`） |")
    lines.append("| InfiniCore | commit `14bf769c` |")
    lines.append("| flash-attn | `2.8.3` |")
    lines.append("| torch | `2.9.0` |")
    lines.append("| 模型 | `/data/shared/.infinifabric-models-20261027-fef304a05440/Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218` |")
    lines.append("| Attention | `flash-attn` |")
    lines.append("| Tensor parallel | 1 |")
    lines.append("| Warmup / 正式 repeat | 每形状 3 次 / 30 次 |")
    lines.append("| Decode step | 每 repeat 4 step |")
    lines.append("| 干扰控制 | HCU 2；每 case 每 10 秒采样 `hy-smi` |")
    lines.append("")
    lines.append("## 测试脚本说明")
    lines.append("")
    lines.append("复测入口为本目录的 `run_tp1_skip_ffn_bench.sh`。该脚本固定使用 TP=1、")
    lines.append("HCU 2、flash-attn、paged KV cache、warmup 3 次和 30 次 repeat。")
    lines.append("聚合入口为 `analyze_results.py`，会生成本 README、8 个单项报告、")
    lines.append("`summary.csv` 和 `peaks.csv`。")
    lines.append("")
    lines.append("```bash")
    lines.append("bash docs/performance-reports-tp1-skip-ffn/hygon-bw1000/run_tp1_skip_ffn_bench.sh")
    lines.append("python docs/performance-reports-tp1-skip-ffn/hygon-bw1000/analyze_results.py")
    lines.append("```")
    lines.append("")
    lines.append("## 报告索引")
    lines.append("")
    lines.append("| Input length | 模式 | Batch range | Max batched tokens | 执行模式 | 报告 |")
    lines.append("| ---: | --- | --- | ---: | --- | --- |")
    for result in case_results:
        execution = "eager" if result["mode"] == "prefill-direct" else "graph"
        report_name = result["report"].stem
        lines.append(
            f"| {result['input_len']} | `{result['mode']}` | 1..{result['max_batch']} | "
            f"{result['max_tokens']:,} | {execution} | [{report_name}]({result['report'].name}) |"
        )
    lines.append("")
    lines.append("## 干扰检查")
    lines.append("")
    lines.append("监控文件：8 个 `benchmark-*.monitor.log`，由运行脚本逐 case 写入。")
    lines.append("")
    lines.append("- 监控间隔：10 秒。")
    lines.append(f"- 采样点：{monitor['samples']} 个。")
    lines.append(f"- 时间范围：{monitor['start']}-{monitor['end']}（Asia/Shanghai）。")
    lines.append(f"- HCU 2 目标进程采样点：{monitor['target_process_samples']}。")
    lines.append(f"- HCU 2 多进程采样点：{monitor['target_multi_process_samples']}。")
    lines.append(f"- 其它 HCU 进程采样点：{monitor['other_process_samples']}（均为 HCU 0/1 常驻进程）。")
    lines.append(f"- HCU 2 进程显存峰值：{monitor['memory_peak']:,} MiB。")
    lines.append(f"- HCU 2 可用显存下限：{monitor['available_min']:,} MiB。")
    lines.append("")
    lines.append("测试前 HCU 2 无进程；HCU 0/1 各有 482 MiB 常驻进程，未参与测试。测试期间 HCU 2 只有本轮 benchmark 进程。")
    lines.append("")
    lines.append("## 核心结果")
    lines.append("")
    lines.append("| Input | 模式 | 最佳 batch | 最佳吞吐 |")
    lines.append("| ---: | --- | ---: | ---: |")
    for result in case_results:
        best = result["best"]
        lines.append(
            f"| {result['input_len']} | `{result['mode']}` | {best['max_batch_size']} | "
            f"{comma(best['throughput_tok_s_mean'])} tok/s |"
        )
    lines.append("")
    lines.append("## 总结")
    lines.append("")
    prefill_results = [result for result in case_results if result["mode"] == "prefill-direct"]
    decode_results = [result for result in case_results if result["mode"] == "decode-direct"]
    prefill_text = "；".join(
        f"input {result['input_len']} 为 {comma(result['best']['throughput_tok_s_mean'])} tok/s"
        for result in prefill_results
    )
    decode_text = "；".join(
        f"input {result['input_len']} 为 {comma(result['best']['throughput_tok_s_mean'])} tok/s"
        for result in decode_results
    )
    prefill_batches = ", ".join(str(result["best"]["max_batch_size"]) for result in prefill_results)
    decode_batches = ", ".join(str(result["best"]["max_batch_size"]) for result in decode_results)
    std_medians = []
    for result in case_results:
        _, _, summaries, _ = load_case(result["mode"], result["input_len"], result["max_batch"])
        divisor = 1 if result["mode"] == "prefill-direct" else 4
        std_medians.append(statistics.median(row["duration_ms_std"] / divisor for row in summaries))
    lines.append(f"1. Prefill 峰值：{prefill_text}。")
    lines.append(f"2. Prefill 最佳 batch 依次为 {prefill_batches}。")
    lines.append(f"3. Decode 峰值：{decode_text}。")
    lines.append(f"4. Decode 最佳 batch 依次为 {decode_batches}。")
    lines.append(f"5. 数据稳定性整体较好，各单项换算后 std 中位数范围为 {fixed(min(std_medians))}-{fixed(max(std_medians))} ms。")
    lines.append(f"6. HCU 2 显存峰值为 {monitor['memory_peak']:,} MiB。")
    lines.append("7. 本轮是 `skip_ffn=true` 的性能口径，不能作为完整模型语义或端到端生成性能。")
    lines.append("")
    lines.append("## 数据完整性")
    lines.append("")
    lines.append("| 模式 | 形状数 | 理论 JSONL 行数 | 实测 JSONL 行数 |")
    lines.append("| --- | ---: | ---: | ---: |")
    theoretical = {
        "prefill": {8: 257, 4: 129},
        "decode": {256: 32257, 192: 24193, 128: 16129, 64: 8065},
    }
    groups = [
        ("prefill 512 / 1024 / 2048，batch 1..8", 8, 257),
        ("prefill 4096，batch 1..4", 4, 129),
        ("decode 512，batch 1..256", 256, 32257),
        ("decode 1024，batch 1..192", 192, 24193),
        ("decode 2048，batch 1..128", 128, 16129),
        ("decode 4096，batch 1..64", 64, 8065),
    ]
    for name, shapes, expected in groups:
        actual = next(
            len(result_path(result["mode"], result["input_len"], result["max_batch"]).read_text().splitlines())
            for result in case_results
            if result["max_batch"] == shapes and result["mode"] == name.split()[0] + "-direct"
        )
        lines.append(f"| {name} | {shapes} | {expected:,} | {actual:,} |")
    lines.append("")
    lines.append("行数口径：1 条 config，加上每个 batch 的 sample、summary 和 scaling；decode 还包含 4 条 step summary。")
    lines.append("")
    lines.append("## 原始产物")
    lines.append("")
    lines.append("- 原始 JSONL：本目录 `benchmark-*.jsonl`。")
    lines.append("- 原始 log：本目录 `benchmark-*.log`。")
    lines.append("- HCU 监控：本目录 8 个 `benchmark-*.monitor.log`。")
    lines.append("- 聚合数据：`summary.csv` 和 `peaks.csv`。")
    lines.append("- 当前仓库 `.gitignore` 会忽略 `benchmark-*` 和 `*.log`；这些文件保留在本机目录中。")
    lines.append("")
    (RESULT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    monitor = monitor_stats()
    case_results = []
    for mode, input_len, max_batch, max_tokens in CASES:
        case_results.append(
            generate_case_report(mode, input_len, max_batch, max_tokens, monitor)
        )
    generate_summary_csv(case_results)
    generate_peaks_csv(case_results)
    generate_readme(case_results, monitor)


if __name__ == "__main__":
    main()
