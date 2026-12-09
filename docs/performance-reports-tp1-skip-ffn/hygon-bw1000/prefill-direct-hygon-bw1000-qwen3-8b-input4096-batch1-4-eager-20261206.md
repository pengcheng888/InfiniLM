# Prefill-Direct 性能报告

## 运行环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-06 14:05:36-2026-12-06 14:06:42（Asia/Shanghai） |
| 平台 | Hygon BW1000 |
| 设备 | HCU 2，64 GB HBM |
| Driver / runtime | Hygon driver 6.3.30-V1.4.1a / DTK 26.04-rc4 |
| InfiniLM commit | `2795cf9f`（skip-FFN 代码来自 `8bda2798`） |
| InfiniCore commit | `14bf769c` |
| flash-attn | `2.8.3` |
| torch | `2.9.0` |
| 模型 | `/data/shared/.infinifabric-models-20261027-fef304a05440/Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218` |
| 模式 | `prefill-direct` |
| Attention backend | `flash-attn` |
| Cache | paged KV cache，block size 256 |
| Max batched tokens | 18,432 |
| Tensor parallel size | 1 |
| 输入长度 | 4,096 tokens / request |
| Batch size | 1..4，共 4 个形状 |
| Warmup | 每个形状 3 次 repeat |
| 正式样本 | 每个形状 30 次 repeat |
| Batch 执行顺序 | random seed 2026 |
| 干扰检查 | HCU 2 外来进程采样点 0；HCU 2 多进程采样点 0；其它 HCU 进程采样点 351 |

本报告对应的原始 JSONL 和 log 位于本目录：

```text
benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input4096-batch1-4-eager-20261206.jsonl
benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input4096-batch1-4-eager-20261206.log
```

## 构建与测试命令

C++ 扩展使用当前源码构建并安装；本轮入口脚本已设置 `SKIP_BUILD=1`。

```bash
xmake build -y _infinilm && xmake install -y _infinilm
```

性能测试命令：

```bash
CUDA_VISIBLE_DEVICES=2 \
python examples/bench.py \
  --device hygon \
  --model /data/shared/.infinifabric-models-20261027-fef304a05440/Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218 \
  --temperature 1.0 \
  --top-p 0.8 \
  --top-k 1 \
  --port 8100 \
  --tp 1 \
  --block-size 256 \
  --batch-size 1,2,3,4 \
  --input-len 4096 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input4096-batch1-4-eager-20261206.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --warmup
```

## 执行模式与 Graph 覆盖

本轮 prefill 未传递 `--enable-graph`；JSONL 中的 expected execution mode 为 `eager`，与实际 prefill-direct 执行路径一致。

`expected_execution_mode` 是 benchmark 根据 compiler 规则推断的字段，不是 C++ runtime 回传的实际执行模式。

## 资源开销

| 项目 | 值 |
| --- | ---: |
| Workspace allocation | 1944.0 MiB |
| 权重加载时间 | 约 2.88 秒 |
| Paged cache blocks | 64 |
| Total benchmark wall time | 约 66.6 秒 |
| 全轮 HCU 2 显存峰值 | 63,719 MiB |

## 测试口径

- 每个 sample 是一次物理 prefill forward。
- `token_count = batch_size * 4096`。
- `throughput = batch_size * 4096 / avg_forward_duration_s`。
- 计时边界为 `engine_forward_including_sampling`，包含 Python wrapper、C++ engine forward、RankWorker forward、model forward/graph replay 和 sampling。
- 不包含 HTTP、JSON parsing、tokenization、scheduler queueing、`build_model_inputs`、detokenization 和 Python `generate()` 循环。
- 输出 token 不用于正确性判断。
- 分位数使用线性插值；每个 batch 30 个 repeat，p99 只能作为尾部参考。

## 核心结论

| 指标 | 结果 |
| --- | ---: |
| 最高 prefill 吞吐 | batch 4，21,765.72 tok/s |
| batch 1 平均 latency | 197.499 ms |
| batch 4 平均 latency | 752.743 ms |
| 最大 batch 4 吞吐 | 21,765.72 tok/s |

吞吐 Top 10 overall 结果：

| Rank | Batch | Avg ms | Throughput tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 4 | 752.743 | 21,765.72 |
| 2 | 3 | 566.908 | 21,675.47 |
| 3 | 2 | 382.291 | 21,428.70 |
| 4 | 1 | 197.499 | 20,739.37 |

## 数据稳定性

- 4 个 overall summary 换算为报告 duration 后，std 中位数为 0.207 ms。
- 最大 std 为 0.227 ms。
- P50、P95、P99 和 max 普遍接近，整体稳定性较好。
- 每个 batch 只有 30 个 repeat 样本；正式尾部对比建议提高到 100+ repeat。

## 完整结果表

| Batch | Input tokens | Avg ms | Min ms | P50 ms | P95 ms | P99 ms | Max ms | Std ms | Throughput tok/s | Scaling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 197.499 | 197.148 | 197.460 | 197.931 | 198.112 | 198.160 | 0.209 | 20,739.37 | 1.000x |
| 2 | 8,192 | 382.291 | 382.007 | 382.302 | 382.605 | 382.774 | 382.821 | 0.201 | 21,428.70 | 1.033x |
| 3 | 12,288 | 566.908 | 566.472 | 566.934 | 567.289 | 567.320 | 567.329 | 0.227 | 21,675.47 | 1.045x |
| 4 | 16,384 | 752.743 | 752.283 | 752.707 | 753.091 | 753.295 | 753.357 | 0.205 | 21,765.72 | 1.049x |

## 结果分析

1. 吞吐最高出现在 batch 4，为 21,765.72 tok/s。
2. 最大 batch 4 的吞吐为 21,765.72 tok/s，相对峰值变化 0.00%。
3. 本轮数据稳定性较好，std 中位数为 0.207 ms，最大 std 为 0.227 ms。
4. 正式 p99 对比建议将 `BENCHMARK_REPEATS` 提高到 100 或以上。

## 结论与建议

1. 在本轮 input length 4096、batch `1..4` 范围内，**batch 4 吞吐最高**，约 21,765.72 tok/s。
2. 最大 batch 4 平均latency为 752.743 ms。
3. 所有样本均在专用 HCU 2 上采集；监控期间目标卡没有外来进程。

## 数据完整性

```text
config records: 1
sample records: 120
summary records: 4
scaling records: 4
每个 batch repeat 数: 30
```
