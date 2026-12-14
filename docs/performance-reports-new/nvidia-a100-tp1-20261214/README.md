# NVIDIA A100 TP1 direct benchmark 2026-12-14

## 结论

本轮在 NVIDIA A100-SXM4-80GB 上重新复测了 Qwen3-8B TP1 的
`prefill-direct` 和 `decode-direct` 性能。当前源码提交为
`8689457a71e803dbc34340bc8f1588a54322e2ef`，`TextDecoderLayer`
中的 attention/MLP 环境变量默认值均为 `true`，本轮测试未显式设置
`INFINILM_USE_ATTN` 或 `INFINILM_USE_MLP`。

相比 `docs/performance-reports/nvidia-a100-tp1` 的原始基线：

- `prefill-direct` 平均延迟加速约 `1.25x ~ 1.26x`
- `decode-direct` 平均延迟加速约 `1.02x ~ 1.07x`
- prefill 峰值吞吐为 `14,937 ~ 15,944 tok/s`
- decode 峰值吞吐为 `1,759 ~ 7,111 tok/s`
- 8 组 JSONL 的 batch 覆盖、sample 数和 overall summary 数均通过校验

## 环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-14 |
| GPU | NVIDIA A100-SXM4-80GB |
| Driver | 535.161.08 |
| Torch | 2.13.0+cu130 |
| CUDA | 13.0 |
| FlashAttention | 2.8.3 |
| InfiniLM commit | `8689457a71e803dbc34340bc8f1588a54322e2ef` |
| InfiniCore commit | `14bf769ccb70af3b7d5c4ceda48314628f56f376` |
| 模型 | `/data-aisoft/mechdancer/models/Qwen3-8B` |
| TP | 1 |
| Attention | flash-attn |
| Cache | paged KV cache，block size 256 |
| Warmup | 每个形状 3 次 |
| 正式 repeat | 每个形状 30 次 |
| Batch 顺序 | benchmark 内固定 random seed 2026 |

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
| 512 | 41.303 | 8 | 15,943.89 | 8 | 256.901 | 15,943.89 | 1.255x |
| 1024 | 80.302 | 8 | 15,880.63 | 8 | 515.848 | 15,880.63 | 1.262x |
| 2048 | 144.645 | 8 | 15,639.23 | 8 | 1,047.622 | 15,639.23 | 1.258x |
| 4096 | 284.944 | 4 | 14,937.08 | 4 | 1,096.868 | 14,937.08 | 1.252x |

## Decode 结果

| Input | Batch 1 Avg Step ms | 最优 batch | 最优吞吐 tok/s | 最大 batch | 最大 batch Avg Step ms | 最大 batch 吞吐 tok/s | 平均加速 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 11.778 | 256 | 7,111.27 | 256 | 35.999 | 7,111.27 | 1.071x |
| 1024 | 12.162 | 256 | 5,451.94 | 256 | 46.956 | 5,451.94 | 1.054x |
| 2048 | 12.949 | 128 | 3,404.44 | 128 | 37.598 | 3,404.44 | 1.032x |
| 4096 | 14.515 | 64 | 1,759.16 | 64 | 36.381 | 1,759.16 | 1.017x |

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
| [tp1-summary.csv](tp1-summary.csv) | 逐 batch 汇总 |
| [tp1-vs-baseline.csv](tp1-vs-baseline.csv) | 逐 batch 与原始基线对比 |
| [tp1-group-summary.csv](tp1-group-summary.csv) | 8 组汇总指标 |
| [data-integrity.csv](data-integrity.csv) | 完整性校验 |
| [assets](assets) | 8 组基线与本轮对比图 |
| `*.jsonl` | 原始 config、sample 和 summary |
| `*.log` | 原始运行日志 |
| [run_tp1_bench.sh](run_tp1_bench.sh) | 复测脚本 |
| [analyze_tp1_20261214.py](analyze_tp1_20261214.py) | 汇总与图表生成脚本 |

`SHA256SUMS` 只校验原始 JSONL 和 log。请在当前目录执行：

```bash
sha256sum -c SHA256SUMS
```

## 复现

```bash
xmake build -y _infinilm && xmake install -y _infinilm
./run_tp1_bench.sh
python analyze_tp1_20261214.py
```

复测时请保持 `INFINILM_USE_ATTN` 和 `INFINILM_USE_MLP`
未设置，或显式设置为 `1` / `true`，以保持本轮默认全模型路径。
