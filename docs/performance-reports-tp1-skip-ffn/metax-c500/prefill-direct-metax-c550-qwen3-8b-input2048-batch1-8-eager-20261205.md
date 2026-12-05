# Prefill-Direct 性能报告

## 运行环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-05 17:25:40-2026-12-05 17:26:53（Asia/Shanghai） |
| 平台 | MetaX |
| 设备 | C550，物理 GPU 5，64 GiB |
| Driver / runtime | MetaX driver 3.3.12 / MACA 3.2.1.10 |
| InfiniLM commit | `8bda279`（`skip ffn for qwen3 test.`） |
| InfiniCore commit | `a4574b5e` |
| flash-attn | `2.6.3+metax3.2.1.3torch2.4` |
| 模型 | `/data-aisoft/mechdancer/models/Qwen3-8B` |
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
| 干扰检查 | GPU 5 外来进程采样点 0；多进程采样点 0 |

本报告对应的原始 JSONL 和 log 位于本目录：

```text
benchmark-prefill-direct-metax-c550-qwen3-8b-input2048-batch1-8-eager-20261205.jsonl
benchmark-prefill-direct-metax-c550-qwen3-8b-input2048-batch1-8-eager-20261205.log
```

## 构建与测试命令

C++ 扩展使用当前源码构建并安装：

```bash
bash build.sh
```

性能测试命令：

```bash
MACA_VISIBLE_DEVICES=5 \
python examples/bench.py \
  --device metax \
  --model /data-aisoft/mechdancer/models/Qwen3-8B \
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
  --benchmark-output benchmark-prefill-direct-metax-c550-qwen3-8b-input2048-batch1-8-eager-20261205.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 执行模式与 Graph 覆盖

请求开启 graph compiling，但当前 paged graph compiler 的 graph key 只匹配 decode-only 形状。packed prefill 形状不匹配该 key，因此本轮 expected execution mode 为 `eager`。

`expected_execution_mode` 是 benchmark 根据 compiler 规则推断的字段，不是 C++ runtime 回传的实际执行模式。

## 资源开销

| 项目 | 值 |
| --- | ---: |
| Workspace allocation | 1944.0 MiB |
| 权重加载时间 | 约 10.06 秒 |
| Paged cache blocks | 64 |
| Total benchmark wall time | 约 73.7 秒 |
| GPU 5 温度范围 | 29C-55C |
| GPU 5 功耗范围 | 52W-354W |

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
| 最高 prefill 吞吐 | batch 8，39,658.81 tok/s |
| batch 1 平均 latency | 58.026 ms |
| batch 8 平均 latency | 413.124 ms |
| 最大 batch 8 吞吐 | 39,658.81 tok/s |

吞吐 Top 10 overall 结果：

| Rank | Batch | Avg ms | Throughput tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 8 | 413.124 | 39,658.81 |
| 2 | 7 | 364.234 | 39,359.30 |
| 3 | 6 | 317.759 | 38,670.82 |
| 4 | 4 | 212.400 | 38,568.79 |
| 5 | 3 | 161.099 | 38,137.95 |
| 6 | 5 | 269.991 | 37,927.21 |
| 7 | 2 | 112.065 | 36,550.15 |
| 8 | 1 | 58.026 | 35,294.69 |

## 数据稳定性

- 8 个 overall summary 换算为报告 duration 后，std 中位数为 0.124 ms。
- 最大 std 为 0.705 ms。
- P50、P95、P99 和 max 普遍接近，整体稳定性较好。
- 每个 batch 只有 30 个 repeat 样本；正式尾部对比建议提高到 100+ repeat。

## 完整结果表

| Batch | Input tokens | Avg ms | Min ms | P50 ms | P95 ms | P99 ms | Max ms | Std ms | Throughput tok/s | Scaling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,048 | 58.026 | 57.886 | 58.030 | 58.087 | 58.131 | 58.148 | 0.049 | 35,294.69 | 1.000x |
| 2 | 4,096 | 112.065 | 111.932 | 112.042 | 112.228 | 112.406 | 112.448 | 0.098 | 36,550.15 | 1.036x |
| 3 | 6,144 | 161.099 | 160.828 | 161.067 | 161.299 | 161.738 | 161.883 | 0.178 | 38,137.95 | 1.081x |
| 4 | 8,192 | 212.400 | 212.072 | 212.368 | 212.631 | 212.736 | 212.774 | 0.139 | 38,568.79 | 1.093x |
| 5 | 10,240 | 269.991 | 269.803 | 269.980 | 270.128 | 270.202 | 270.225 | 0.099 | 37,927.21 | 1.075x |
| 6 | 12,288 | 317.759 | 317.241 | 317.729 | 318.168 | 318.475 | 318.562 | 0.244 | 38,670.82 | 1.096x |
| 7 | 14,336 | 364.234 | 363.130 | 364.205 | 365.419 | 365.792 | 365.923 | 0.705 | 39,359.30 | 1.115x |
| 8 | 16,384 | 413.124 | 412.937 | 413.136 | 413.307 | 413.386 | 413.409 | 0.109 | 39,658.81 | 1.124x |

## 结果分析

1. 吞吐最高出现在 batch 8，为 39,658.81 tok/s。
2. 最大 batch 8 的吞吐为 39,658.81 tok/s，相对峰值变化 0.00%。
3. 本轮数据稳定性较好，std 中位数为 0.124 ms，最大 std 为 0.705 ms。
4. 正式 p99 对比建议将 `BENCHMARK_REPEATS` 提高到 100 或以上。

## 结论与建议

1. 在本轮 input length 2048、batch `1..8` 范围内，**batch 8 吞吐最高**，约 39,658.81 tok/s。
2. 最大 batch 8 平均latency为 413.124 ms。
3. 所有样本均在专用 GPU 5 上采集；监控期间目标卡没有外来进程。

## 数据完整性

```text
config records: 1
sample records: 240
summary records: 8
scaling records: 8
每个 batch repeat 数: 30
```
