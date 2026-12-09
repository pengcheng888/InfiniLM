# NVIDIA A100 TP1 skip-FFN direct benchmark

## 结论

本轮在 NVIDIA A100-SXM4-80GB 上重新复测了 Qwen3-8B TP1 的
`prefill-direct` 和 `decode-direct` 性能。当前源码提交为
`2795cf9f1282bc9a412699b24fec0108d86cffbc`，`skip_ffn=true`。

相比原始 `docs/performance-reports/nvidia-a100-tp1` 基线：

- `prefill-direct` 平均延迟加速约 `3.64x ~ 4.20x`
- `decode-direct` 平均延迟加速约 `1.52x ~ 1.97x`
- prefill 峰值吞吐为 `43,669 ~ 53,915 tok/s`
- decode 峰值吞吐为 `2,277 ~ 11,601 tok/s`
- 2048 和 4096 的 decode 曾出现尾部极值，已在 GPU0 空闲后整组重跑
- 本目录不保留 12 月 4 日旧数据，最终文件均为 2026-12-08 复测结果

## 环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-08 |
| GPU | NVIDIA A100-SXM4-80GB |
| Driver | 535.161.08 |
| Torch | 2.13.0+cu130 |
| CUDA | 13.0 |
| FlashAttention | 2.8.3 |
| InfiniLM commit | `2795cf9f1282bc9a412699b24fec0108d86cffbc` |
| InfiniCore commit | `14bf769ccb70af3b7d5c4ceda48314628f56f376` |
| 模型 | `/data-aisoft/mechdancer/models/Qwen3-8B` |
| TP | 1 |
| Attention | flash-attn |
| Cache | paged KV cache，block size 256 |
| Warmup | 每个形状 3 次 |
| 正式 repeat | 每个形状 30 次 |
| Batch 顺序 | benchmark 内固定 random seed 2026 |

测试过程中 GPU0 初始为空闲。2048/4096 decode 首次运行时 GPU0 曾出现
外部 `test_ppl.py` 进程，导致尾部极值；等待该进程结束后，两组已完整
重跑并覆盖原文件。最终数据中 2048/4096 的 `max/p50` 最大约 `1.06x`。

## 测试矩阵

| 模式 | Input | Batch | 执行模式 |
| --- | ---: | ---: | --- |
| prefill-direct | 512 | 1..8 | eager |
| prefill-direct | 1024 | 1..8 | eager |
| prefill-direct | 2048 | 1..8 | eager |
| prefill-direct | 4096 | 1..4 | eager |
| decode-direct | 512 | 1..256 | graph |
| decode-direct | 1024 | 1..256 | graph |
| decode-direct | 2048 | 1..128 | graph |
| decode-direct | 4096 | 1..64 | graph |

prefill input 1024 使用 `max_num_batched_tokens=9216`，其余组使用
`18432`，与原始报告保持一致。decode 每个 repeat 固定 4 个 step；
报告中 `Avg Step ms` 已除以 4。

## Prefill 结果

| Input | Batch 1 Avg ms | 最优 batch | 最优吞吐 tok/s | 最大 batch | 最大 batch Avg ms | 最大 batch 吞吐 tok/s | 平均加速 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 12.980 | 8 | 53,492.81 | 8 | 76.571 | 53,492.81 | 4.170x |
| 1024 | 24.394 | 5 | 53,915.00 | 8 | 153.930 | 53,219.05 | 4.198x |
| 2048 | 46.621 | 8 | 50,638.68 | 8 | 323.547 | 50,638.68 | 4.033x |
| 4096 | 99.410 | 4 | 43,669.61 | 4 | 375.181 | 43,669.61 | 3.635x |

## Decode 结果

| Input | Batch 1 Avg Step ms | 最优 batch | 最优吞吐 tok/s | 最大 batch | 最大 batch Avg Step ms | 最大 batch 吞吐 tok/s | 平均加速 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 4.926 | 256 | 11,600.56 | 256 | 22.068 | 11,600.56 | 1.971x |
| 1024 | 5.264 | 256 | 7,825.29 | 256 | 32.714 | 7,825.29 | 1.725x |
| 2048 | 6.116 | 128 | 4,458.69 | 128 | 28.708 | 4,458.69 | 1.591x |
| 4096 | 7.640 | 54 | 2,277.12 | 64 | 28.470 | 2,248.01 | 1.518x |

decode input 4096 的最优 batch 为 54，batch 64 比最优值低约 `1.28%`。

## 趋势图

### Prefill

| Input | Latency 与 throughput 对比 |
| ---: | --- |
| 512 | ![prefill input 512](assets/prefill-input512.png) |
| 1024 | ![prefill input 1024](assets/prefill-input1024.png) |
| 2048 | ![prefill input 2048](assets/prefill-input2048.png) |
| 4096 | ![prefill input 4096](assets/prefill-input4096.png) |

### Decode

| Input | Latency 与 throughput 对比 |
| ---: | --- |
| 512 | ![decode input 512](assets/decode-input512.png) |
| 1024 | ![decode input 1024](assets/decode-input1024.png) |
| 2048 | ![decode input 2048](assets/decode-input2048.png) |
| 4096 | ![decode input 4096](assets/decode-input4096.png) |

## 数据完整性

| 模式 | Input | Batch 覆盖 | Sample 数 |
| --- | ---: | ---: | ---: |
| prefill-direct | 512 | 8/8 | 240 |
| prefill-direct | 1024 | 8/8 | 240 |
| prefill-direct | 2048 | 8/8 | 240 |
| prefill-direct | 4096 | 4/4 | 120 |
| decode-direct | 512 | 256/256 | 30,720 |
| decode-direct | 1024 | 256/256 | 30,720 |
| decode-direct | 2048 | 128/128 | 15,360 |
| decode-direct | 4096 | 64/64 | 7,680 |

每个 batch 均有 30 个正式 repeat。decode 每个 batch 有 `30 * 4 = 120`
个 step sample。

## 产物

| 文件 | 说明 |
| --- | --- |
| [tp1-skip-ffn-summary.csv](tp1-skip-ffn-summary.csv) | 逐 batch 汇总 |
| [tp1-skip-ffn-vs-baseline.csv](tp1-skip-ffn-vs-baseline.csv) | 逐 batch 与原始基线对比 |
| [tp1-skip-ffn-group-summary.csv](tp1-skip-ffn-group-summary.csv) | 8 组汇总指标 |
| [data-integrity.csv](data-integrity.csv) | 完整性校验 |
| [assets](assets) | 8 组基线与本轮对比图 |
| `*.jsonl` | 原始 config、sample 和 summary |
| `*.log` | 原始运行日志 |
| [run_tp1_skip_ffn.sh](run_tp1_skip_ffn.sh) | 复测脚本 |
| [analyze_tp1_skip_ffn.py](analyze_tp1_skip_ffn.py) | 汇总与图表生成脚本 |

`SHA256SUMS` 只校验原始 JSONL 和 log。请在当前目录执行：

```bash
sha256sum -c SHA256SUMS
```

## 复现

```bash
xmake build -y _infinilm && xmake install -y _infinilm
./run_tp1_skip_ffn.sh
python analyze_tp1_skip_ffn.py
```

`run_tp1_skip_ffn.sh` 会检查源码中 `skip_ffn=true`，避免误把非
skip-FFN 数据写入本目录。
