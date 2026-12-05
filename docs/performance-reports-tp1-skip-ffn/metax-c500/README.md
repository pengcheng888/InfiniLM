# MetaX C550 TP=1 skip-FFN direct benchmark 报告索引

本目录收录依赖更新后 MetaX C550、TP=1 上 `prefill-direct` 和 `decode-direct` 的无干扰重测报告。全部报告使用 Qwen3-8B、flash-attn、paged KV cache、物理 GPU 5 和 `skip_ffn=true` 的 InfiniLM 提交。

上一轮 `20261204` 数据已废弃，未参与本轮任何统计。

## 测试环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-05 17:23-17:59（Asia/Shanghai） |
| 平台 | MetaX C550，64 GiB |
| Driver / runtime | MetaX driver 3.3.12 / MACA 3.2.1.10 |
| InfiniLM commit | `8bda279`（`skip ffn for qwen3 test.`） |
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

复测入口为本目录的 `run_tp1_skip_ffn_bench.sh`。该脚本固定使用 TP=1、
GPU 5、flash-attn、paged KV cache、warmup 3 次和 30 次 repeat。
聚合入口为 `analyze_results.py`，会生成本 README、8 个单项报告、
`summary.csv` 和 `peaks.csv`。

```bash
bash docs/performance-reports-tp1-skip-ffn/metax-c500/run_tp1_skip_ffn_bench.sh
python docs/performance-reports-tp1-skip-ffn/metax-c500/analyze_results.py
```

## 报告索引

| Input length | 模式 | Batch range | Max batched tokens | 执行模式 | 报告 |
| ---: | --- | --- | ---: | --- | --- |
| 512 | `prefill-direct` | 1..8 | 18,432 | eager | [prefill-direct-metax-c550-qwen3-8b-input512-batch1-8-eager-20261205](prefill-direct-metax-c550-qwen3-8b-input512-batch1-8-eager-20261205.md) |
| 1024 | `prefill-direct` | 1..8 | 9,216 | eager | [prefill-direct-metax-c550-qwen3-8b-input1024-batch1-8-eager-20261205](prefill-direct-metax-c550-qwen3-8b-input1024-batch1-8-eager-20261205.md) |
| 2048 | `prefill-direct` | 1..8 | 18,432 | eager | [prefill-direct-metax-c550-qwen3-8b-input2048-batch1-8-eager-20261205](prefill-direct-metax-c550-qwen3-8b-input2048-batch1-8-eager-20261205.md) |
| 4096 | `prefill-direct` | 1..4 | 18,432 | eager | [prefill-direct-metax-c550-qwen3-8b-input4096-batch1-4-eager-20261205](prefill-direct-metax-c550-qwen3-8b-input4096-batch1-4-eager-20261205.md) |
| 512 | `decode-direct` | 1..256 | 18,432 | graph | [decode-direct-metax-c550-qwen3-8b-input512-batch1-256-graph-20261205](decode-direct-metax-c550-qwen3-8b-input512-batch1-256-graph-20261205.md) |
| 1024 | `decode-direct` | 1..192 | 9,216 | graph | [decode-direct-metax-c550-qwen3-8b-input1024-batch1-192-graph-20261205](decode-direct-metax-c550-qwen3-8b-input1024-batch1-192-graph-20261205.md) |
| 2048 | `decode-direct` | 1..128 | 18,432 | graph | [decode-direct-metax-c550-qwen3-8b-input2048-batch1-128-graph-20261205](decode-direct-metax-c550-qwen3-8b-input2048-batch1-128-graph-20261205.md) |
| 4096 | `decode-direct` | 1..64 | 18,432 | graph | [decode-direct-metax-c550-qwen3-8b-input4096-batch1-64-graph-20261205](decode-direct-metax-c550-qwen3-8b-input4096-batch1-64-graph-20261205.md) |

## 干扰检查

监控文件：`benchmark-gpu-monitor-20261205.log`。

- 监控间隔：10 秒。
- 采样点：209 个。
- 时间范围：2026-12-05 17:23:48-2026-12-05 17:59:26（Asia/Shanghai）。
- GPU 5 外来进程采样点：0。
- GPU 5 多进程采样点：0。
- GPU 5 进程显存峰值：64,384 MiB。
- GPU 5 温度范围：29C-55C。
- GPU 5 功耗范围：52W-354W。

测试开始前和结束后 8 张 GPU 均无进程；测试期间 GPU 5 只有本轮 benchmark 进程。

## 核心结果

| Input | 模式 | 最佳 batch | 最佳吞吐 |
| ---: | --- | ---: | ---: |
| 512 | `prefill-direct` | 6 | 43,318.05 tok/s |
| 1024 | `prefill-direct` | 8 | 43,166.35 tok/s |
| 2048 | `prefill-direct` | 8 | 39,658.81 tok/s |
| 4096 | `prefill-direct` | 4 | 32,324.08 tok/s |
| 512 | `decode-direct` | 253 | 8,775.47 tok/s |
| 1024 | `decode-direct` | 192 | 5,793.70 tok/s |
| 2048 | `decode-direct` | 100 | 3,380.68 tok/s |
| 4096 | `decode-direct` | 64 | 1,736.09 tok/s |

## 总结

1. Prefill 512 和 1024 峰值均在 43k tok/s 附近；2048 为 39.7k tok/s，4096 为 32.3k tok/s。
2. Prefill 512 最佳 batch 为 6；1024、2048 和 4096 的最佳 batch 均为各自范围上界。
3. Decode 峰值从 input 512 的 8.8k tok/s 降至 input 4096 的 1.7k tok/s。
4. Decode 最佳 batch 分别为 253、192、100 和 64；不是所有形状都在最大 batch 取得峰值。
5. 数据稳定性整体较好，各单项 std 中位数为 0.12-0.51 ms。
6. GPU 5 显存峰值为 64,384 MiB，接近 64 GiB 显存上限。
7. 本轮是 `skip_ffn=true` 的性能口径，不能作为完整模型语义或端到端生成性能。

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
- 原始 log：本目录 `benchmark-*.log` 和 `benchmark-all-20261205.log`。
- GPU 监控：`benchmark-gpu-monitor-20261205.log`。
- 聚合数据：`summary.csv` 和 `peaks.csv`。
- 当前仓库 `.gitignore` 会忽略 `benchmark-*` 和 `*.log`；这些文件保留在本机目录中。
