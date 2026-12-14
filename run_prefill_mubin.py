import argparse
import csv
import math
import os
import statistics

import torch
import mate
import infinicore


DEFAULT_BATCH_SPEC = "512:8,1024:8,2048:8,4096:4,8192:2,16384:1"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="musa")
    p.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16"])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--batch-spec", default=DEFAULT_BATCH_SPEC)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--num-blocks", type=int, default=512)
    return p.parse_args()


def parse_batch_spec(spec):
    return {
        int(k): int(v)
        for k, v in (item.split(":") for item in spec.split(","))
    }


def percentile_nearest_rank(values, q):
    ordered = sorted(values)
    idx = max(0, math.ceil(q * len(ordered)) - 1)
    return ordered[idx]


def benchmark(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    starts = [torch.musa.Event(enable_timing=True) for _ in range(repeats)]
    ends = [torch.musa.Event(enable_timing=True) for _ in range(repeats)]
    for i in range(repeats):
        starts[i].record()
        fn()
        ends[i].record()
    torch.musa.synchronize()
    return [starts[i].elapsed_time(ends[i]) for i in range(repeats)]


def causal_flops(batch, seq, q_heads, head_dim):
    return batch * q_heads * 2 * seq * (seq / 2) * (head_dim + head_dim)


def summarize(timings):
    return {
        "avg_ms": statistics.mean(timings),
        "min_ms": min(timings),
        "p50_ms": statistics.median(timings),
        "p95_ms": percentile_nearest_rank(timings, 0.95),
        "p99_ms": percentile_nearest_rank(timings, 0.99),
        "max_ms": max(timings),
    }


def main():
    args = parse_args()
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    torch.musa.set_device(device.index or 0)
    q_heads, kv_heads, head_dim = 32, 8, 128
    scale = head_dim ** -0.5
    batch_spec = parse_batch_spec(args.batch_spec)
    os.makedirs(args.output_dir, exist_ok=True)

    fields = [
        "mode", "input_len", "batch", "total_tokens",
        "avg_ms", "min_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms",
        "tokens_per_s", "tflops",
    ]
    rows = []
    for input_len in (512, 1024, 2048, 4096, 8192, 16384):
        for batch in range(1, batch_spec[input_len] + 1):
            total_tokens = batch * input_len
            q = torch.randn((batch, input_len, q_heads, head_dim), device=device, dtype=dtype)
            k = torch.randn((batch, input_len, kv_heads, head_dim), device=device, dtype=dtype)
            v = torch.randn_like(k)
            q_unpad = q.reshape(total_tokens, q_heads, head_dim)
            k_unpad = k.reshape(total_tokens, kv_heads, head_dim)
            v_unpad = v.reshape(total_tokens, kv_heads, head_dim)
            cu = torch.arange(batch + 1, device=device, dtype=torch.int32) * input_len
            blocks_per_seq = (input_len + args.block_size - 1) // args.block_size
            k_cache = torch.randn(
                (args.num_blocks, args.block_size, kv_heads, head_dim),
                device=device, dtype=dtype,
            )
            v_cache = torch.randn_like(k_cache)
            block_table = torch.tensor(
                [list(range(i * blocks_per_seq, (i + 1) * blocks_per_seq)) for i in range(batch)],
                device=device, dtype=torch.int32,
            )

            q_ic = infinicore.from_torch(q_unpad)
            k_ic = infinicore.from_torch(k_cache)
            v_ic = infinicore.from_torch(v_cache)
            cu_ic = infinicore.from_torch(cu)
            block_table_ic = infinicore.from_torch(block_table)
            out_paged = torch.empty_like(q_unpad)
            out_paged_ic = infinicore.from_torch(out_paged)
            k_unpad_ic = infinicore.from_torch(k_unpad)
            v_unpad_ic = infinicore.from_torch(v_unpad)
            out_mubin = torch.empty_like(q_unpad)
            out_mubin_ic = infinicore.from_torch(out_mubin)

            def paged_call():
                return infinicore.mha_varlen(
                    q_ic, k_ic, v_ic, cu_ic, cu_ic, block_table_ic,
                    input_len, input_len, None, scale, out=out_paged_ic,
                )

            def mubin_call():
                return infinicore.mha_varlen_mubin(
                    q_ic, k_unpad_ic, v_unpad_ic, cu_ic, cu_ic,
                    input_len, input_len, scale, out=out_mubin_ic,
                )

            for mode, fn in (("paged_varlen", paged_call), ("mubin_varlen", mubin_call)):
                timings = benchmark(fn, args.warmup, args.repeats)
                s = summarize(timings)
                row = {
                    "mode": mode,
                    "input_len": input_len,
                    "batch": batch,
                    "total_tokens": total_tokens,
                    **s,
                    "tokens_per_s": total_tokens / (s["avg_ms"] / 1000),
                    "tflops": causal_flops(batch, input_len, q_heads, head_dim)
                              / (s["avg_ms"] / 1000) / 1e12,
                }
                rows.append(row)
                print(row)

    path = os.path.join(args.output_dir, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    peaks = {}
    for mode in ("paged_varlen", "mubin_varlen"):
        selected = [r for r in rows if r["mode"] == mode]
        peaks[mode] = max(selected, key=lambda r: r["tokens_per_s"])
    print("PEAKS", peaks)


if __name__ == "__main__":
    main()
