#!/usr/bin/env python3

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
BASELINE_DIR = ROOT.parents[1] / "performance-reports" / "nvidia-a100-tp1"
ASSET_DIR = ROOT / "assets"

PREFILL_SPECS = [
    (512, 8),
    (1024, 8),
    (2048, 8),
    (4096, 4),
]

DECODE_SPECS = [
    (512, 256),
    (1024, 256),
    (2048, 128),
    (4096, 64),
]

SUMMARY_FIELDS = [
    "mode",
    "input_len",
    "batch",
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

COMPARISON_FIELDS = [
    "mode",
    "input_len",
    "batch",
    "baseline_avg_ms",
    "current_avg_ms",
    "latency_speedup",
    "latency_reduction_pct",
    "baseline_throughput_tok_s",
    "current_throughput_tok_s",
    "throughput_ratio",
]

GROUP_FIELDS = [
    "mode",
    "input_len",
    "batch_count",
    "batch1_avg_ms",
    "batch1_throughput_tok_s",
    "best_batch",
    "best_throughput_tok_s",
    "max_batch",
    "max_batch_avg_ms",
    "max_batch_throughput_tok_s",
    "max_batch_scaling",
    "max_batch_ideal_efficiency_pct",
    "mean_latency_speedup_vs_baseline",
    "mean_throughput_ratio_vs_baseline",
    "max_batch_latency_speedup_vs_baseline",
    "max_batch_throughput_ratio_vs_baseline",
]

INTEGRITY_FIELDS = [
    "mode",
    "input_len",
    "jsonl",
    "expected_batches",
    "completed_batches",
    "sample_records",
    "overall_summary_records",
    "measured_repeats",
]


def _clean_number(value):
    return float(str(value).replace(",", ""))


def _table_cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse_baseline(path, mode, input_len):
    rows = []
    collect = False
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = _table_cells(line)
        if not cells:
            continue
        if collect and all(cell.startswith("---") for cell in cells if cell):
            continue
        if mode == "prefill-direct":
            if cells[:3] == ["Batch", "Input tokens", "Avg ms"]:
                collect = True
                continue
            if not collect:
                continue
            if not cells[0].isdigit():
                collect = False
                continue
            row = {
                "mode": mode,
                "input_len": input_len,
                "batch": int(cells[0]),
                "avg_ms": _clean_number(cells[2]),
                "min_ms": _clean_number(cells[3]),
                "p50_ms": _clean_number(cells[4]),
                "p95_ms": _clean_number(cells[5]),
                "p99_ms": _clean_number(cells[6]),
                "max_ms": _clean_number(cells[7]),
                "std_ms": _clean_number(cells[8]),
                "throughput_tok_s": _clean_number(cells[9]),
                "scaling_vs_batch1": _clean_number(cells[10].rstrip("x")),
            }
            rows.append(row)
        else:
            if cells[:3] == ["Batch", "Mode", "Avg Step ms"]:
                collect = True
                continue
            if not collect:
                continue
            if not cells[0].isdigit() or cells[1] != "graph":
                collect = False
                continue
            row = {
                "mode": mode,
                "input_len": input_len,
                "batch": int(cells[0]),
                "avg_ms": _clean_number(cells[2]),
                "min_ms": _clean_number(cells[3]),
                "p50_ms": _clean_number(cells[4]),
                "p95_ms": _clean_number(cells[5]),
                "p99_ms": _clean_number(cells[6]),
                "max_ms": _clean_number(cells[7]),
                "std_ms": _clean_number(cells[8]),
                "throughput_tok_s": _clean_number(cells[9]),
                "scaling_vs_batch1": _clean_number(cells[10].rstrip("x")),
            }
            rows.append(row)
    return rows


def load_current(path, mode, input_len):
    rows = []
    config = None
    samples = []
    overall_summaries = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            event = record.get("event")
            if event == "config":
                config = record
            elif event == "sample":
                samples.append(record)
            elif event == "summary" and record.get("decode_step") is None:
                overall_summaries.append(record)

    divisor = 4 if mode == "decode-direct" else 1
    baseline_tps = next(
        row["throughput_tok_s_mean"]
        for row in overall_summaries
        if row["max_batch_size"] == 1
    )
    for record in overall_summaries:
        rows.append(
            {
                "mode": mode,
                "input_len": input_len,
                "batch": record["max_batch_size"],
                "avg_ms": record["duration_ms_mean"] / divisor,
                "min_ms": record["duration_ms_min"] / divisor,
                "p50_ms": record["duration_ms_p50"] / divisor,
                "p95_ms": record["duration_ms_p95"] / divisor,
                "p99_ms": record["duration_ms_p99"] / divisor,
                "max_ms": record["duration_ms_max"] / divisor,
                "std_ms": record["duration_ms_std"] / divisor,
                "throughput_tok_s": record["throughput_tok_s_mean"],
                "scaling_vs_batch1": record["throughput_tok_s_mean"] / baseline_tps,
            }
        )
    return rows, config, samples, overall_summaries


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_comparison(current_rows, baseline_rows):
    baseline_by_key = {
        (row["mode"], row["input_len"], row["batch"]): row for row in baseline_rows
    }
    output = []
    for current in current_rows:
        key = (current["mode"], current["input_len"], current["batch"])
        baseline = baseline_by_key[key]
        latency_speedup = baseline["avg_ms"] / current["avg_ms"]
        throughput_ratio = current["throughput_tok_s"] / baseline["throughput_tok_s"]
        output.append(
            {
                "mode": current["mode"],
                "input_len": current["input_len"],
                "batch": current["batch"],
                "baseline_avg_ms": baseline["avg_ms"],
                "current_avg_ms": current["avg_ms"],
                "latency_speedup": latency_speedup,
                "latency_reduction_pct": (1 - 1 / latency_speedup) * 100,
                "baseline_throughput_tok_s": baseline["throughput_tok_s"],
                "current_throughput_tok_s": current["throughput_tok_s"],
                "throughput_ratio": throughput_ratio,
            }
        )
    return output


def make_group_summary(current_rows, comparison_rows):
    output = []
    comparisons = {
        (row["mode"], row["input_len"], row["batch"]): row
        for row in comparison_rows
    }
    for mode, specs in (
        ("prefill-direct", PREFILL_SPECS),
        ("decode-direct", DECODE_SPECS),
    ):
        for input_len, expected_batches in specs:
            rows = [
                row
                for row in current_rows
                if row["mode"] == mode and row["input_len"] == input_len
            ]
            if not rows:
                continue
            batch1 = next(row for row in rows if row["batch"] == 1)
            best = max(rows, key=lambda row: row["throughput_tok_s"])
            max_row = max(rows, key=lambda row: row["batch"])
            group_comparisons = [
                comparisons[(mode, input_len, row["batch"])] for row in rows
            ]
            output.append(
                {
                    "mode": mode,
                    "input_len": input_len,
                    "batch_count": len(rows),
                    "batch1_avg_ms": batch1["avg_ms"],
                    "batch1_throughput_tok_s": batch1["throughput_tok_s"],
                    "best_batch": best["batch"],
                    "best_throughput_tok_s": best["throughput_tok_s"],
                    "max_batch": max_row["batch"],
                    "max_batch_avg_ms": max_row["avg_ms"],
                    "max_batch_throughput_tok_s": max_row["throughput_tok_s"],
                    "max_batch_scaling": max_row["scaling_vs_batch1"],
                    "max_batch_ideal_efficiency_pct": (
                        max_row["scaling_vs_batch1"] / max_row["batch"] * 100
                    ),
                    "mean_latency_speedup_vs_baseline": sum(
                        row["latency_speedup"] for row in group_comparisons
                    )
                    / len(group_comparisons),
                    "mean_throughput_ratio_vs_baseline": sum(
                        row["throughput_ratio"] for row in group_comparisons
                    )
                    / len(group_comparisons),
                    "max_batch_latency_speedup_vs_baseline": comparisons[
                        (mode, input_len, max_row["batch"])
                    ]["latency_speedup"],
                    "max_batch_throughput_ratio_vs_baseline": comparisons[
                        (mode, input_len, max_row["batch"])
                    ]["throughput_ratio"],
                }
            )
            assert len(rows) == expected_batches
    return output


def make_integrity(mode, input_len, jsonl, config, samples, summaries):
    batches = {row["batch_size"] for row in samples}
    return {
        "mode": mode,
        "input_len": input_len,
        "jsonl": jsonl.name,
        "expected_batches": max(batches),
        "completed_batches": len(batches),
        "sample_records": len(samples),
        "overall_summary_records": len(summaries),
        "measured_repeats": config["measured_repeats"],
    }


def plot_group(mode, input_len, current_rows, baseline_rows):
    current = sorted(
        [row for row in current_rows if row["mode"] == mode and row["input_len"] == input_len],
        key=lambda row: row["batch"],
    )
    baseline = sorted(
        [row for row in baseline_rows if row["mode"] == mode and row["input_len"] == input_len],
        key=lambda row: row["batch"],
    )
    batches = [row["batch"] for row in current]
    current_latency = [row["avg_ms"] for row in current]
    baseline_latency = [row["avg_ms"] for row in baseline]
    current_throughput = [row["throughput_tok_s"] for row in current]
    baseline_throughput = [row["throughput_tok_s"] for row in baseline]

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    label = "Avg latency ms" if mode == "prefill-direct" else "Avg step ms"
    axes[0].plot(batches, baseline_latency, label="Baseline", linewidth=1.5)
    axes[0].plot(batches, current_latency, label="Skip FFN", linewidth=1.5)
    axes[0].set_ylabel(label)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].plot(batches, baseline_throughput, label="Baseline", linewidth=1.5)
    axes[1].plot(batches, current_throughput, label="Skip FFN", linewidth=1.5)
    axes[1].set_xlabel("Batch size")
    axes[1].set_ylabel("Throughput tok/s")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.suptitle(f"{mode} input {input_len}: baseline vs skip FFN")
    fig.tight_layout()
    phase = "prefill" if mode == "prefill-direct" else "decode"
    output = ASSET_DIR / f"{phase}-input{input_len}.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def main():
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    current_rows = []
    baseline_rows = []
    integrity_rows = []
    configs = {}

    for mode, specs in (
        ("prefill-direct", PREFILL_SPECS),
        ("decode-direct", DECODE_SPECS),
    ):
        for input_len, max_batch in specs:
            phase = "prefill" if mode == "prefill-direct" else "decode"
            current_path = ROOT / f"{phase}-input{input_len}-batch1-{max_batch}.jsonl"
            rows, config, samples, summaries = load_current(
                current_path, mode, input_len
            )
            current_rows.extend(rows)
            configs[(mode, input_len)] = config
            integrity_rows.append(
                make_integrity(mode, input_len, current_path, config, samples, summaries)
            )

            baseline_name = next(
                name
                for name in BASELINE_DIR.iterdir()
                if name.is_file()
                and name.suffix == ".md"
                and name.name.startswith(mode)
                and f"input{input_len}-" in name.name
            )
            baseline_rows.extend(
                parse_baseline(baseline_name, mode, input_len)
            )

    current_rows.sort(key=lambda row: (row["mode"], row["input_len"], row["batch"]))
    baseline_rows.sort(key=lambda row: (row["mode"], row["input_len"], row["batch"]))
    comparison_rows = make_comparison(current_rows, baseline_rows)
    group_rows = make_group_summary(current_rows, comparison_rows)

    write_csv(ROOT / "tp1-skip-ffn-summary.csv", SUMMARY_FIELDS, current_rows)
    write_csv(ROOT / "tp1-skip-ffn-vs-baseline.csv", COMPARISON_FIELDS, comparison_rows)
    write_csv(ROOT / "tp1-skip-ffn-group-summary.csv", GROUP_FIELDS, group_rows)
    write_csv(ROOT / "data-integrity.csv", INTEGRITY_FIELDS, integrity_rows)

    for mode, specs in (
        ("prefill-direct", PREFILL_SPECS),
        ("decode-direct", DECODE_SPECS),
    ):
        for input_len, _ in specs:
            plot_group(mode, input_len, current_rows, baseline_rows)

    for row in group_rows:
        print(
            f"{row['mode']} input={row['input_len']}: "
            f"best batch={row['best_batch']}, "
            f"best throughput={row['best_throughput_tok_s']:.2f} tok/s, "
            f"mean speedup={row['mean_latency_speedup_vs_baseline']:.2f}x"
        )


if __name__ == "__main__":
    main()
