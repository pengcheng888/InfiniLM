# Prefill-Direct 性能报告

## 运行环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-05 17:24:05-2026-12-05 17:24:30（Asia/Shanghai） |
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
| 输入长度 | 512 tokens / request |
| Batch size | 1..8，共 8 个形状 |
| Warmup | 每个形状 3 次 repeat |
| 正式样本 | 每个形状 30 次 repeat |
| Batch 执行顺序 | random seed 2026 |
| 干扰检查 | GPU 5 外来进程采样点 0；多进程采样点 0 |

本报告对应的原始 JSONL 和 log 位于本目录：

```text
benchmark-prefill-direct-metax-c550-qwen3-8b-input512-batch1-8-eager-20261205.jsonl
benchmark-prefill-direct-metax-c550-qwen3-8b-input512-batch1-8-eager-20261205.log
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
  --input-len 512 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-metax-c550-qwen3-8b-input512-batch1-8-eager-20261205.jsonl \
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
| 权重加载时间 | 约 9.81 秒 |
| Paged cache blocks | 16 |
| Total benchmark wall time | 约 25.1 秒 |
| GPU 5 温度范围 | 29C-55C |
| GPU 5 功耗范围 | 52W-354W |

## 测试口径

- 每个 sample 是一次物理 prefill forward。
- `token_count = batch_size * 512`。
- `throughput = batch_size * 512 / avg_forward_duration_s`。
- 计时边界为 `engine_forward_including_sampling`，包含 Python wrapper、C++ engine forward、RankWorker forward、model forward/graph replay 和 sampling。
- 不包含 HTTP、JSON parsing、tokenization、scheduler queueing、`build_model_inputs`、detokenization 和 Python `generate()` 循环。
- 输出 token 不用于正确性判断。
- 分位数使用线性插值；每个 batch 30 个 repeat，p99 只能作为尾部参考。

## 核心结论

| 指标 | 结果 |
| --- | ---: |
| 最高 prefill 吞吐 | batch 6，43,318.05 tok/s |
| batch 1 平均 latency | 17.824 ms |
| batch 6 平均 latency | 70.917 ms |
| 最大 batch 8 吞吐 | 43,092.29 tok/s |

吞吐 Top 10 overall 结果：

| Rank | Batch | Avg ms | Throughput tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 6 | 70.917 | 43,318.05 |
| 2 | 8 | 95.052 | 43,092.29 |
| 3 | 7 | 83.412 | 42,967.28 |
| 4 | 4 | 49.525 | 41,352.81 |
| 5 | 3 | 37.942 | 40,482.50 |
| 6 | 5 | 65.821 | 38,893.29 |
| 7 | 2 | 27.088 | 37,802.71 |
| 8 | 1 | 17.824 | 28,724.66 |

## 数据稳定性

- 8 个 overall summary 换算为报告 duration 后，std 中位数为 0.201 ms。
- 最大 std 为 0.374 ms。
- P50、P95、P99 和 max 普遍接近，整体稳定性较好。
- 每个 batch 只有 30 个 repeat 样本；正式尾部对比建议提高到 100+ repeat。

## 完整结果表

| Batch | Input tokens | Avg ms | Min ms | P50 ms | P95 ms | P99 ms | Max ms | Std ms | Throughput tok/s | Scaling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 17.824 | 17.634 | 17.746 | 17.869 | 19.239 | 19.799 | 0.374 | 28,724.66 | 1.000x |
| 2 | 1,024 | 27.088 | 26.814 | 27.066 | 27.214 | 27.229 | 27.231 | 0.091 | 37,802.71 | 1.316x |
| 3 | 1,536 | 37.942 | 37.851 | 37.937 | 38.004 | 38.040 | 38.051 | 0.039 | 40,482.50 | 1.409x |
| 4 | 2,048 | 49.525 | 49.097 | 49.447 | 49.919 | 49.928 | 49.928 | 0.307 | 41,352.81 | 1.440x |
| 5 | 2,560 | 65.821 | 65.601 | 65.845 | 65.992 | 66.083 | 66.113 | 0.138 | 38,893.29 | 1.354x |
| 6 | 3,072 | 70.917 | 70.309 | 70.897 | 71.249 | 71.577 | 71.709 | 0.229 | 43,318.05 | 1.508x |
| 7 | 3,584 | 83.412 | 83.108 | 83.357 | 83.766 | 84.164 | 84.270 | 0.213 | 42,967.28 | 1.496x |
| 8 | 4,096 | 95.052 | 94.753 | 94.994 | 95.397 | 95.582 | 95.619 | 0.189 | 43,092.29 | 1.500x |

## 结果分析

1. 吞吐最高出现在 batch 6，为 43,318.05 tok/s。
2. 最大 batch 8 的吞吐为 43,092.29 tok/s，相对峰值变化 -0.52%。
3. 本轮数据稳定性较好，std 中位数为 0.201 ms，最大 std 为 0.374 ms。
4. 正式 p99 对比建议将 `BENCHMARK_REPEATS` 提高到 100 或以上。

## 结论与建议

1. 在本轮 input length 512、batch `1..8` 范围内，**batch 6 吞吐最高**，约 43,318.05 tok/s。
2. 最大 batch 8 平均latency为 95.052 ms。
3. 所有样本均在专用 GPU 5 上采集；监控期间目标卡没有外来进程。

## 数据完整性

```text
config records: 1
sample records: 240
summary records: 8
scaling records: 8
每个 batch repeat 数: 30
```
