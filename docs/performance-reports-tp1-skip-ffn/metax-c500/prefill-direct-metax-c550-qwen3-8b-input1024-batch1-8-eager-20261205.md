# Prefill-Direct 性能报告

## 运行环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-05 17:24:46-2026-12-05 17:25:25（Asia/Shanghai） |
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
| Max batched tokens | 9,216 |
| Tensor parallel size | 1 |
| 输入长度 | 1,024 tokens / request |
| Batch size | 1..8，共 8 个形状 |
| Warmup | 每个形状 3 次 repeat |
| 正式样本 | 每个形状 30 次 repeat |
| Batch 执行顺序 | random seed 2026 |
| 干扰检查 | GPU 5 外来进程采样点 0；多进程采样点 0 |

本报告对应的原始 JSONL 和 log 位于本目录：

```text
benchmark-prefill-direct-metax-c550-qwen3-8b-input1024-batch1-8-eager-20261205.jsonl
benchmark-prefill-direct-metax-c550-qwen3-8b-input1024-batch1-8-eager-20261205.log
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
  --input-len 1024 \
  --output-len 1 \
  --max-num-batched-tokens 9216 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-metax-c550-qwen3-8b-input1024-batch1-8-eager-20261205.jsonl \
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
| Workspace allocation | 972.0 MiB |
| 权重加载时间 | 约 9.40 秒 |
| Paged cache blocks | 32 |
| Total benchmark wall time | 约 39.1 秒 |
| GPU 5 温度范围 | 29C-55C |
| GPU 5 功耗范围 | 52W-354W |

## 测试口径

- 每个 sample 是一次物理 prefill forward。
- `token_count = batch_size * 1024`。
- `throughput = batch_size * 1024 / avg_forward_duration_s`。
- 计时边界为 `engine_forward_including_sampling`，包含 Python wrapper、C++ engine forward、RankWorker forward、model forward/graph replay 和 sampling。
- 不包含 HTTP、JSON parsing、tokenization、scheduler queueing、`build_model_inputs`、detokenization 和 Python `generate()` 循环。
- 输出 token 不用于正确性判断。
- 分位数使用线性插值；每个 batch 30 个 repeat，p99 只能作为尾部参考。

## 核心结论

| 指标 | 结果 |
| --- | ---: |
| 最高 prefill 吞吐 | batch 8，43,166.35 tok/s |
| batch 1 平均 latency | 28.768 ms |
| batch 8 平均 latency | 189.777 ms |
| 最大 batch 8 吞吐 | 43,166.35 tok/s |

吞吐 Top 10 overall 结果：

| Rank | Batch | Avg ms | Throughput tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 8 | 189.777 | 43,166.35 |
| 2 | 7 | 168.272 | 42,597.76 |
| 3 | 6 | 144.417 | 42,543.36 |
| 4 | 3 | 75.290 | 40,802.37 |
| 5 | 5 | 125.841 | 40,686.22 |
| 6 | 4 | 101.022 | 40,545.70 |
| 7 | 2 | 52.726 | 38,842.03 |
| 8 | 1 | 28.768 | 35,595.68 |

## 数据稳定性

- 8 个 overall summary 换算为报告 duration 后，std 中位数为 0.147 ms。
- 最大 std 为 0.204 ms。
- P50、P95、P99 和 max 普遍接近，整体稳定性较好。
- 每个 batch 只有 30 个 repeat 样本；正式尾部对比建议提高到 100+ repeat。

## 完整结果表

| Batch | Input tokens | Avg ms | Min ms | P50 ms | P95 ms | P99 ms | Max ms | Std ms | Throughput tok/s | Scaling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,024 | 28.768 | 28.557 | 28.751 | 28.983 | 29.318 | 29.413 | 0.158 | 35,595.68 | 1.000x |
| 2 | 2,048 | 52.726 | 52.438 | 52.718 | 52.938 | 52.962 | 52.964 | 0.116 | 38,842.03 | 1.091x |
| 3 | 3,072 | 75.290 | 75.120 | 75.253 | 75.573 | 75.768 | 75.807 | 0.149 | 40,802.37 | 1.146x |
| 4 | 4,096 | 101.022 | 100.740 | 101.014 | 101.323 | 101.401 | 101.418 | 0.145 | 40,545.70 | 1.139x |
| 5 | 5,120 | 125.841 | 125.399 | 125.786 | 126.204 | 126.371 | 126.416 | 0.204 | 40,686.22 | 1.143x |
| 6 | 6,144 | 144.417 | 144.022 | 144.452 | 144.638 | 144.729 | 144.754 | 0.156 | 42,543.36 | 1.195x |
| 7 | 7,168 | 168.272 | 168.088 | 168.254 | 168.501 | 168.551 | 168.555 | 0.120 | 42,597.76 | 1.197x |
| 8 | 8,192 | 189.777 | 189.495 | 189.785 | 189.953 | 190.118 | 190.180 | 0.138 | 43,166.35 | 1.213x |

## 结果分析

1. 吞吐最高出现在 batch 8，为 43,166.35 tok/s。
2. 最大 batch 8 的吞吐为 43,166.35 tok/s，相对峰值变化 0.00%。
3. 本轮数据稳定性较好，std 中位数为 0.147 ms，最大 std 为 0.204 ms。
4. 正式 p99 对比建议将 `BENCHMARK_REPEATS` 提高到 100 或以上。

## 结论与建议

1. 在本轮 input length 1024、batch `1..8` 范围内，**batch 8 吞吐最高**，约 43,166.35 tok/s。
2. 最大 batch 8 平均latency为 189.777 ms。
3. 所有样本均在专用 GPU 5 上采集；监控期间目标卡没有外来进程。

## 数据完整性

```text
config records: 1
sample records: 240
summary records: 8
scaling records: 8
每个 batch repeat 数: 30
```
