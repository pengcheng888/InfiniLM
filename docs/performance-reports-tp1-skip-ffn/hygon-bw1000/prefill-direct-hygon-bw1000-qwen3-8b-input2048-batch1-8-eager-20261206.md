# Prefill-Direct 性能报告

## 运行环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-06 14:03:39-2026-12-06 14:05:05（Asia/Shanghai） |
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
| 输入长度 | 2,048 tokens / request |
| Batch size | 1..8，共 8 个形状 |
| Warmup | 每个形状 3 次 repeat |
| 正式样本 | 每个形状 30 次 repeat |
| Batch 执行顺序 | random seed 2026 |
| 干扰检查 | HCU 2 外来进程采样点 0；HCU 2 多进程采样点 0；其它 HCU 进程采样点 351 |

本报告对应的原始 JSONL 和 log 位于本目录：

```text
benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input2048-batch1-8-eager-20261206.jsonl
benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input2048-batch1-8-eager-20261206.log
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
  --batch-size 1,2,3,4,5,6,7,8 \
  --input-len 2048 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input2048-batch1-8-eager-20261206.jsonl \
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
| 权重加载时间 | 约 3.32 秒 |
| Paged cache blocks | 64 |
| Total benchmark wall time | 约 86.9 秒 |
| 全轮 HCU 2 显存峰值 | 63,719 MiB |

## 测试口径

- 每个 sample 是一次物理 prefill forward。
- `token_count = batch_size * 2048`。
- `throughput = batch_size * 2048 / avg_forward_duration_s`。
- 计时边界为 `engine_forward_including_sampling`，包含 Python wrapper、C++ engine forward、RankWorker forward、model forward/graph replay 和 sampling。
- 不包含 HTTP、JSON parsing、tokenization、scheduler queueing、`build_model_inputs`、detokenization 和 Python `generate()` 循环。
- 输出 token 不用于正确性判断。
- 分位数使用线性插值；每个 batch 30 个 repeat，p99 只能作为尾部参考。

## 核心结论

| 指标 | 结果 |
| --- | ---: |
| 最高 prefill 吞吐 | batch 5，29,805.81 tok/s |
| batch 1 平均 latency | 78.634 ms |
| batch 5 平均 latency | 343.557 ms |
| 最大 batch 8 吞吐 | 29,759.25 tok/s |

吞吐 Top 10 overall 结果：

| Rank | Batch | Avg ms | Throughput tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 5 | 343.557 | 29,805.81 |
| 2 | 8 | 550.551 | 29,759.25 |
| 3 | 7 | 482.926 | 29,685.70 |
| 4 | 6 | 415.369 | 29,583.32 |
| 5 | 4 | 280.699 | 29,184.29 |
| 6 | 3 | 212.044 | 28,975.17 |
| 7 | 2 | 145.162 | 28,216.76 |
| 8 | 1 | 78.634 | 26,044.71 |

## 数据稳定性

- 8 个 overall summary 换算为报告 duration 后，std 中位数为 0.135 ms。
- 最大 std 为 0.188 ms。
- P50、P95、P99 和 max 普遍接近，整体稳定性较好。
- 每个 batch 只有 30 个 repeat 样本；正式尾部对比建议提高到 100+ repeat。

## 完整结果表

| Batch | Input tokens | Avg ms | Min ms | P50 ms | P95 ms | P99 ms | Max ms | Std ms | Throughput tok/s | Scaling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,048 | 78.634 | 78.381 | 78.627 | 78.800 | 78.815 | 78.819 | 0.108 | 26,044.71 | 1.000x |
| 2 | 4,096 | 145.162 | 144.920 | 145.155 | 145.374 | 145.414 | 145.421 | 0.124 | 28,216.76 | 1.083x |
| 3 | 6,144 | 212.044 | 211.824 | 212.035 | 212.228 | 212.321 | 212.354 | 0.112 | 28,975.17 | 1.113x |
| 4 | 8,192 | 280.699 | 280.509 | 280.684 | 280.898 | 280.914 | 280.917 | 0.120 | 29,184.29 | 1.121x |
| 5 | 10,240 | 343.557 | 343.273 | 343.545 | 343.835 | 343.968 | 343.985 | 0.146 | 29,805.81 | 1.144x |
| 6 | 12,288 | 415.369 | 415.054 | 415.376 | 415.598 | 415.775 | 415.831 | 0.173 | 29,583.32 | 1.136x |
| 7 | 14,336 | 482.926 | 482.592 | 482.943 | 483.201 | 483.243 | 483.259 | 0.185 | 29,685.70 | 1.140x |
| 8 | 16,384 | 550.551 | 550.245 | 550.519 | 550.926 | 551.008 | 551.021 | 0.188 | 29,759.25 | 1.143x |

## 结果分析

1. 吞吐最高出现在 batch 5，为 29,805.81 tok/s。
2. 最大 batch 8 的吞吐为 29,759.25 tok/s，相对峰值变化 -0.16%。
3. 本轮数据稳定性较好，std 中位数为 0.135 ms，最大 std 为 0.188 ms。
4. 正式 p99 对比建议将 `BENCHMARK_REPEATS` 提高到 100 或以上。

## 结论与建议

1. 在本轮 input length 2048、batch `1..8` 范围内，**batch 5 吞吐最高**，约 29,805.81 tok/s。
2. 最大 batch 8 平均latency为 550.551 ms。
3. 所有样本均在专用 HCU 2 上采集；监控期间目标卡没有外来进程。

## 数据完整性

```text
config records: 1
sample records: 240
summary records: 8
scaling records: 8
每个 batch repeat 数: 30
```
