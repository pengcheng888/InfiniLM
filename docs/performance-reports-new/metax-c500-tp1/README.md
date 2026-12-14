# MetaX C550 TP=1 full-model direct benchmark 报告索引

本目录收录依赖更新后 MetaX C550、TP=1 上 `prefill-direct` 和 `decode-direct` 的无干扰重测报告。全部报告使用 Qwen3-8B、flash-attn、paged KV cache、物理 GPU 5，并显式启用 attention 和 MLP/FFN。

本目录只收录 full-model baseline，不包含 skip-FFN 数据。

## 测试环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-14 11:05:57-2026-12-14 12:03:29（Asia/Shanghai） |
| 平台 | MetaX C550，64 GiB |
| Driver / runtime | MetaX driver 3.3.12 / MACA 3.2.1.10 |
| InfiniLM commit | `8689457`（`add decoder layer attention and mlp env switches`） |
| InfiniCore | `0.1.0`，commit `a4574b5e` |
| flash-attn | `2.6.3+metax3.2.1.3torch2.4` |
| torch | `2.4.0+metax3.2.1.3` |
| 模型 | `/data-aisoft/mechdancer/models/Qwen3-8B` |
| Attention | `flash-attn` |
| Tensor parallel | 1 |
| Warmup / 正式 repeat | 每形状 3 次 / 30 次 |
| Decode step | 每 repeat 4 step |
| 干扰控制 | 物理专用 GPU 5；每 10 秒采样 `mx-smi` |

## 测试脚本说明

复测入口为本目录的 `run_tp1_full_model_bench.sh`。该脚本固定使用 TP=1、
GPU 5、flash-attn、paged KV cache、warmup 3 次和 30 次 repeat。
聚合入口为 `analyze_results.py`，会生成本 README、8 个单项报告、
`summary.csv` 和 `peaks.csv`。

```bash
bash docs/performance-reports-new/metax-c500-tp1/run_tp1_full_model_bench.sh
python docs/performance-reports-new/metax-c500-tp1/analyze_results.py
```

## 报告索引

| Input length | 模式 | Batch range | Max batched tokens | 执行模式 | 报告 |
| ---: | --- | --- | ---: | --- | --- |
| 512 | `prefill-direct` | 1..8 | 18,432 | eager | [prefill-direct-metax-c550-qwen3-8b-input512-batch1-8-eager-20261214](prefill-direct-metax-c550-qwen3-8b-input512-batch1-8-eager-20261214.md) |
| 1024 | `prefill-direct` | 1..8 | 9,216 | eager | [prefill-direct-metax-c550-qwen3-8b-input1024-batch1-8-eager-20261214](prefill-direct-metax-c550-qwen3-8b-input1024-batch1-8-eager-20261214.md) |
| 2048 | `prefill-direct` | 1..8 | 18,432 | eager | [prefill-direct-metax-c550-qwen3-8b-input2048-batch1-8-eager-20261214](prefill-direct-metax-c550-qwen3-8b-input2048-batch1-8-eager-20261214.md) |
| 4096 | `prefill-direct` | 1..4 | 18,432 | eager | [prefill-direct-metax-c550-qwen3-8b-input4096-batch1-4-eager-20261214](prefill-direct-metax-c550-qwen3-8b-input4096-batch1-4-eager-20261214.md) |
| 512 | `decode-direct` | 1..256 | 18,432 | graph | [decode-direct-metax-c550-qwen3-8b-input512-batch1-256-graph-20261214](decode-direct-metax-c550-qwen3-8b-input512-batch1-256-graph-20261214.md) |
| 1024 | `decode-direct` | 1..192 | 9,216 | graph | [decode-direct-metax-c550-qwen3-8b-input1024-batch1-192-graph-20261214](decode-direct-metax-c550-qwen3-8b-input1024-batch1-192-graph-20261214.md) |
| 2048 | `decode-direct` | 1..128 | 18,432 | graph | [decode-direct-metax-c550-qwen3-8b-input2048-batch1-128-graph-20261214](decode-direct-metax-c550-qwen3-8b-input2048-batch1-128-graph-20261214.md) |
| 4096 | `decode-direct` | 1..64 | 18,432 | graph | [decode-direct-metax-c550-qwen3-8b-input4096-batch1-64-graph-20261214](decode-direct-metax-c550-qwen3-8b-input4096-batch1-64-graph-20261214.md) |

## 干扰检查

监控文件：`benchmark-gpu-monitor-20261214.log`。

- 监控间隔：10 秒。
- 采样点：337 个。
- 时间范围：2026-12-14 11:05:57-2026-12-14 12:03:29（Asia/Shanghai）。
- 其他 GPU 上的外部进程采样点：38。
- GPU 5 多进程采样点：0。
- GPU 5 进程显存峰值：64,397 MiB。
- GPU 5 温度范围：32C-57C。
- GPU 5 功耗范围：54W-365W。

测试开始前等待 8 张 GPU 全部无进程且利用率为 0%；测试期间 GPU 5 只有本轮 benchmark 进程。

## 核心结果

| Input | 模式 | 最佳 batch | 最佳吞吐 |
| ---: | --- | ---: | ---: |
| 512 | `prefill-direct` | 7 | 13,695.60 tok/s |
| 1024 | `prefill-direct` | 7 | 13,691.31 tok/s |
| 2048 | `prefill-direct` | 8 | 13,312.87 tok/s |
| 4096 | `prefill-direct` | 4 | 12,382.56 tok/s |
| 512 | `decode-direct` | 256 | 5,403.36 tok/s |
| 1024 | `decode-direct` | 192 | 3,872.99 tok/s |
| 2048 | `decode-direct` | 104 | 2,619.06 tok/s |
| 4096 | `decode-direct` | 64 | 1,397.14 tok/s |

## 与 20261113 旧基线对比（同为 full-model）

旧基线为 `docs/performance-reports/metax-c500-tp1` 的 2026-11-13 full-model 报告（代码更新前）；本轮为 `8689457` 下的重测。两轮的测试矩阵、参数（Qwen3-8B、TP=1、flash-attn、paged KV cache、warmup 3 / repeat 30、decode 每 repeat 4 step）和专用 GPU 5 完全一致。

| Input | 模式 | 20261113 基线 | 20261214 本次 | 变化 |
| ---: | --- | ---: | ---: | ---: |
| 512 | `prefill-direct` | 9,310.41 tok/s | 13,695.60 tok/s | 1.471x |
| 1024 | `prefill-direct` | 9,298.77 tok/s | 13,691.31 tok/s | 1.472x |
| 2048 | `prefill-direct` | 9,135.67 tok/s | 13,312.87 tok/s | 1.457x |
| 4096 | `prefill-direct` | 8,681.30 tok/s | 12,382.56 tok/s | 1.426x |
| 512 | `decode-direct` | 4,552.35 tok/s | 5,403.36 tok/s | 1.187x |
| 1024 | `decode-direct` | 3,418.89 tok/s | 3,872.99 tok/s | 1.133x |
| 2048 | `decode-direct` | 2,394.80 tok/s | 2,619.06 tok/s | 1.094x |
| 4096 | `decode-direct` | 1,339.42 tok/s | 1,397.14 tok/s | 1.043x |

两轮最佳 batch 完全一致（prefill 7/7/8/4，decode 256/192/104/64），行为模式稳定。prefill 峰值提升 42%-47%，decode 峰值提升 4%-19%。

## 总结

1. Prefill 峰值吞吐：input 512 为 13,695.60 tok/s；input 1024 为 13,691.31 tok/s；input 2048 为 13,312.87 tok/s；input 4096 为 12,382.56 tok/s。
2. Prefill 最佳 batch：input 512 为 batch 7；input 1024 为 batch 7；input 2048 为 batch 8；input 4096 为 batch 4。
3. Decode 峰值吞吐：input 512 为 5,403.36 tok/s；input 1024 为 3,872.99 tok/s；input 2048 为 2,619.06 tok/s；input 4096 为 1,397.14 tok/s。
4. Decode 最佳 batch：input 512 为 batch 256；input 1024 为 batch 192；input 2048 为 batch 104；input 4096 为 batch 64。
5. 数据稳定性整体较好，各单项 std 中位数范围为 0.080-0.500 ms。
6. GPU 5 显存峰值为 64,397 MiB。
7. 本轮为 full-model baseline：`INFINILM_USE_ATTN=1` 且 `INFINILM_USE_MLP=1`。

## 数据完整性

| 模式 | 形状数 | 理论 JSONL 行数 | 实测 JSONL 行数 |
| --- | ---: | ---: | ---: |
| prefill 512 / 1024 / 2048，batch 1..8 | 8 | 257 | 257 |
| prefill 4096，batch 1..4 | 4 | 129 | 129 |
| decode 512，batch 1..256 | 256 | 32,257 | 32,257 |
| decode 1024，batch 1..192 | 192 | 24,193 | 24,193 |
| decode 2048，batch 1..128 | 128 | 16,129 | 16,129 |
| decode 4096，batch 1..64 | 64 | 8,065 | 8,065 |

行数口径：1 条 config，加上每个 batch 的 sample、summary 和 scaling；decode 还包含 4 条 step summary。

## 原始产物

- 原始 JSONL：本目录 `benchmark-*.jsonl`。
- 原始 log：本目录 `benchmark-*.log`。
- GPU 监控：`benchmark-gpu-monitor-20261214.log`。
- 聚合数据：`summary.csv` 和 `peaks.csv`。
- 当前仓库 `.gitignore` 会忽略 `benchmark-*` 和 `*.log`；这些文件保留在本机目录中。
