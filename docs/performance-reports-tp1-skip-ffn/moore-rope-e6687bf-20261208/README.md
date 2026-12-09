# Moore S5000 TP1 skip-FFN direct benchmark

## 结论

本轮在 Moore S5000 上重新复测了 Qwen3-8B TP1 的 `prefill-direct`
和 `decode-direct` 性能。InfiniLM 提交为 `de82d8f`，InfiniCore
提交为 `e6687bf`，`skip_ffn=true`。

相比 2026-12-06 的 RoPE 优化前基线：

- `prefill-direct` 峰值吞吐提升约 `1.135x ~ 1.177x`
- `decode-direct` 峰值吞吐变化为 `0.972x ~ 1.018x`，收益不明确
- prefill 峰值吞吐为 `28,842 ~ 34,834 tok/s`
- decode 峰值吞吐为 `992 ~ 4,795 tok/s`
- 4096 / batch=1 的 prefill 平均延迟从 `161.208 ms` 降至 `142.011 ms`
- 同 batch prefill 吞吐几何平均为 `1.1553x`，decode 为 `0.999x`
- 本轮聚焦 InfiniCore `e6687bf` 的 RoPE warp-per-row 优化，不包含向量化 bf162 路径

## 环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-08 11:52:33 - 12:48:00 |
| GPU | Moore S5000，物理 GPU 1，80 GiB |
| Driver | 3.3.6-server |
| Torch | 2.7.1 |
| mate | `0.2.8.post2` AOT exact |
| InfiniLM commit | `de82d8f` |
| InfiniCore commit | `e6687bf` |
| 模型 | `/data-aisoft/mechdancer/models/Qwen3-8B` |
| TP | 1 |
| Attention | flash-attn |
| Cache | paged KV cache，block size 256 |
| Warmup | 每个形状 3 次 |
| 正式 repeat | 每个形状 30 次 |
| Decode step | 每个 repeat 4 个 step |
| FFN | `skip_ffn=true`，源码级硬编码测试开关 |

测试开始时 GPU 1 利用率为 0%，但存在外部 TP8 进程留下的 `107 MiB`
上下文。按用户指定的空闲阈值，本轮接受利用率 0%、上下文不超过
`256 MiB` 的状态；期间该外部进程在 GPU 1 上计算利用率为 0%。测试
结束后 GPU 1 无进程、显存为 0 MiB。

## 测试矩阵

| 模式 | Input | Batch | 执行模式 |
| --- | ---: | ---: | --- |
| prefill-direct | 512 | 1..8 | eager |
| prefill-direct | 1024 | 1..8 | eager |
| prefill-direct | 2048 | 1..8 | eager |
| prefill-direct | 4096 | 1..4 | eager |
| decode-direct | 512 | 1..256 | graph |
| decode-direct | 1024 | 1..192 | graph |
| decode-direct | 2048 | 1..128 | graph |
| decode-direct | 4096 | 1..64 | graph |

input 1024 的 prefill 和 decode 均使用
`max_num_batched_tokens=9216`，其余 case 使用 `18432`。decode 每个
repeat 固定 4 个 step；报告中的 `Avg Step ms` 已除以 4。

## Prefill 结果

| Input | Batch 1 Avg ms | 最优 batch | 最优吞吐 tok/s | 最大 batch | 最大 batch Avg ms | 最大 batch 吞吐 tok/s | RoPE 峰值加速 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 17.942 | 7 | 34,834.88 | 8 | 121.052 | 33,836.65 | 1.177x |
| 1024 | 32.348 | 5 | 33,666.37 | 8 | 254.036 | 32,247.39 | 1.176x |
| 2048 | 64.191 | 1 | 31,904.55 | 8 | 571.799 | 28,653.45 | 1.161x |
| 4096 | 142.011 | 1 | 28,842.87 | 4 | 602.476 | 27,194.44 | 1.135x |

2048 和 4096 的最优 batch 均为 1；随着 batch 增大，吞吐没有继续提高。
4096 / batch=1 的延迟较旧基线降低 `19.197 ms`，与 RoPE 单测对 36 层
约 `20 ms` 节省的预估一致。

## Decode 结果

| Input | Batch 1 Avg Step ms | 最优 batch | 最优吞吐 tok/s | 最大 batch | 最大 batch Avg Step ms | 最大 batch 吞吐 tok/s | RoPE 峰值变化 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 6.298 | 256 | 4,795.67 | 256 | 53.381 | 4,795.67 | 1.018x |
| 1024 | 7.140 | 189 | 3,155.89 | 192 | 61.472 | 3,123.35 | 1.016x |
| 2048 | 8.447 | 126 | 1,877.16 | 128 | 69.719 | 1,835.95 | 1.008x |
| 4096 | 11.383 | 62 | 992.45 | 64 | 70.621 | 906.25 | 0.972x |

decode 的 RoPE 峰值变化均在 2% 以内，不能证明有实质收益。原因如下：

- decode 每序列每步只有 1 个 query token，RoPE 行数远小于 prefill
- decode-direct 使用 graph replay，非 RoPE 的固定开销占比更高
- 本轮 decode 512 小 batch 存在间歇性长尾，batch=1 的 avg 不适合作为 RoPE 收益判据

## Moore / MetaX 对比

| Input | 模式 | Moore 峰值 tok/s | MetaX 峰值 tok/s | Moore / MetaX |
| ---: | --- | ---: | ---: | ---: |
| 512 | prefill-direct | 34,834.88 | 43,318.05 | 0.804x |
| 1024 | prefill-direct | 33,666.37 | 43,166.35 | 0.780x |
| 2048 | prefill-direct | 31,904.55 | 39,658.81 | 0.804x |
| 4096 | prefill-direct | 28,842.87 | 32,324.08 | 0.892x |
| 512 | decode-direct | 4,795.67 | 8,775.47 | 0.546x |
| 1024 | decode-direct | 3,155.89 | 5,793.70 | 0.545x |
| 2048 | decode-direct | 1,877.16 | 3,380.68 | 0.555x |
| 4096 | decode-direct | 992.45 | 1,736.09 | 0.572x |

RoPE 优化后，Moore prefill 与 MetaX 的差距从约 `0.663x ~ 0.786x`
收窄到 `0.780x ~ 0.892x`；decode 仍约为 `0.54x ~ 0.57x`。

## 报告索引

### Prefill

| Input | Batch range | 报告 |
| ---: | ---: | --- |
| 512 | 1..8 | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input512-batch1-8-eager-20261208](benchmark-prefill-direct-moore-s5000-qwen3-8b-input512-batch1-8-eager-20261208.md) |
| 1024 | 1..8 | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input1024-batch1-8-eager-20261208](benchmark-prefill-direct-moore-s5000-qwen3-8b-input1024-batch1-8-eager-20261208.md) |
| 2048 | 1..8 | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input2048-batch1-8-eager-20261208](benchmark-prefill-direct-moore-s5000-qwen3-8b-input2048-batch1-8-eager-20261208.md) |
| 4096 | 1..4 | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input4096-batch1-4-eager-20261208](benchmark-prefill-direct-moore-s5000-qwen3-8b-input4096-batch1-4-eager-20261208.md) |

### Decode

| Input | Batch range | 报告 |
| ---: | ---: | --- |
| 512 | 1..256 | [benchmark-decode-direct-moore-s5000-qwen3-8b-input512-batch1-256-graph-20261208](benchmark-decode-direct-moore-s5000-qwen3-8b-input512-batch1-256-graph-20261208.md) |
| 1024 | 1..192 | [benchmark-decode-direct-moore-s5000-qwen3-8b-input1024-batch1-192-graph-20261208](benchmark-decode-direct-moore-s5000-qwen3-8b-input1024-batch1-192-graph-20261208.md) |
| 2048 | 1..128 | [benchmark-decode-direct-moore-s5000-qwen3-8b-input2048-batch1-128-graph-20261208](benchmark-decode-direct-moore-s5000-qwen3-8b-input2048-batch1-128-graph-20261208.md) |
| 4096 | 1..64 | [benchmark-decode-direct-moore-s5000-qwen3-8b-input4096-batch1-64-graph-20261208](benchmark-decode-direct-moore-s5000-qwen3-8b-input4096-batch1-64-graph-20261208.md) |

## 数据完整性

| 模式 | Input | Batch 覆盖 | Sample 数 |
| --- | ---: | ---: | ---: |
| prefill-direct | 512 | 8/8 | 240 |
| prefill-direct | 1024 | 8/8 | 240 |
| prefill-direct | 2048 | 8/8 | 240 |
| prefill-direct | 4096 | 4/4 | 120 |
| decode-direct | 512 | 256/256 | 30,720 |
| decode-direct | 1024 | 192/192 | 23,040 |
| decode-direct | 2048 | 128/128 | 15,360 |
| decode-direct | 4096 | 64/64 | 7,680 |

每个 batch 均有 30 个正式 repeat。decode 每个 batch 有
`30 * 4 = 120` 个 step sample。JSONL 中还包含 config 和 summary 记录，
因此原始文件行数会高于上述 sample 数。

## GPU 监控

监控文件为 `benchmark-gpu-monitor-20261208.log` 和
`benchmark-process-monitor-20261208.log`。

| 指标 | 值 |
| --- | ---: |
| 采样数 | 333 |
| GPU 利用率范围 | 0%-100% |
| 非零利用率采样数 | 331 |
| 显存范围 | 0-64,029 MiB |
| 温度范围 | 43C-62C |
| 功耗范围 | 447.28-746.63 W |
| 目标卡进程检查 | 开始时外部 TP8 进程有 107 MiB 上下文，计算 0%；结束后无进程、0 MiB |

## 分析

1. `e6687bf` 保留的是 RoPE warp-per-row kernel 优化，已移除向量化 bf162 路径；本轮结论只对应这一处代码改动。
2. Prefill 收益明确：同 batch 全量对比的吞吐几何平均为 `1.1553x`，峰值收益从 `1.135x` 到 `1.177x`。
3. Decode 收益不明确：同 batch 几何平均为 `0.999x`，峰值变化在 `0.972x ~ 1.018x`。
4. 4096 / batch=1 的 prefill 延迟降低 `19.197 ms`，说明大 input 的 RoPE 启动与执行开销得到有效摊薄。
5. `skip_ffn=true` 跳过 post-attention RMSNorm 和 MLP，但仍包含 QKV/o projection、q/k RMSNorm、RoPE、paged cache 和 attention；不能作为完整模型语义或端到端生成性能。
6. 每个 case 均重新加载权重；权重加载时间未计入 direct benchmark 的 avg/min/p50/p95/p99/max。

## 产物

| 文件 | 说明 |
| --- | --- |
| [summary.csv](summary.csv) | 逐 batch 汇总 |
| [peaks.csv](peaks.csv) | 本轮峰值汇总 |
| [rope-optimization-peaks.csv](rope-optimization-peaks.csv) | RoPE 优化前后峰值对比 |
| [rope-optimization-comparison.csv](rope-optimization-comparison.csv) | 优化前后同 batch 全量对比 |
| [rope-optimization-summary.md](rope-optimization-summary.md) | RoPE 优化专项分析 |
| `benchmark-*.md` | 8 个单 case 报告 |
| `benchmark-*.jsonl` | 原始 config、sample 和 summary |
| `benchmark-*.log` | 原始运行日志 |
| `benchmark-gpu-monitor-20261208.log` | GPU 利用率、显存、温度和功耗监控 |
| `benchmark-process-monitor-20261208.log` | GPU 进程监控 |
| `gpu-*.log`、`process-*.log` | 测试前后 GPU 和进程状态 |
| [run_tp1_skip_ffn_bench.sh](run_tp1_skip_ffn_bench.sh) | 复测脚本 |
| [analyze_results.py](analyze_results.py) | 汇总与报告生成脚本 |

## 复现

```bash
cd /workspace/InfiniCore
git switch --detach e6687bf
source scripts/set_env_linux.sh
xmake build _infinicore
xmake install
xmake install _infinicore

cd /workspace/InfiniLM
git switch --detach de82d8f
./build_infinilm.sh

GPU_ID=1 MAX_IDLE_MEMORY_MB=256 \
  bash docs/performance-reports-tp1-skip-ffn/moore-rope-e6687bf-20261208/run_tp1_skip_ffn_bench.sh
python docs/performance-reports-tp1-skip-ffn/moore-rope-e6687bf-20261208/analyze_results.py
```

`run_tp1_skip_ffn_bench.sh` 会先检查目标 GPU 是否满足空闲阈值；
`MAX_IDLE_MEMORY_MB=256` 复现本轮接受外部小上下文的设定。重跑会生
成本目录同名 JSONL、log 和监控文件。
