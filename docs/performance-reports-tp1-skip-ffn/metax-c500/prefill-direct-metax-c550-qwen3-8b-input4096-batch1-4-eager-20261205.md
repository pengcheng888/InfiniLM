# Prefill-Direct 性能报告

## 运行环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-05 17:27:10-2026-12-05 17:28:02（Asia/Shanghai） |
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
| 输入长度 | 4,096 tokens / request |
| Batch size | 1..4，共 4 个形状 |
| Warmup | 每个形状 3 次 repeat |
| 正式样本 | 每个形状 30 次 repeat |
| Batch 执行顺序 | random seed 2026 |
| 干扰检查 | GPU 5 外来进程采样点 0；多进程采样点 0 |

本报告对应的原始 JSONL 和 log 位于本目录：

```text
benchmark-prefill-direct-metax-c550-qwen3-8b-input4096-batch1-4-eager-20261205.jsonl
benchmark-prefill-direct-metax-c550-qwen3-8b-input4096-batch1-4-eager-20261205.log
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
  --batch-size 1,2,3,4 \
  --input-len 4096 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-metax-c550-qwen3-8b-input4096-batch1-4-eager-20261205.jsonl \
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
| 权重加载时间 | 约 9.69 秒 |
| Paged cache blocks | 64 |
| Total benchmark wall time | 约 52.4 秒 |
| GPU 5 温度范围 | 29C-55C |
| GPU 5 功耗范围 | 52W-354W |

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
| 最高 prefill 吞吐 | batch 4，32,324.08 tok/s |
| batch 1 平均 latency | 135.027 ms |
| batch 4 平均 latency | 506.867 ms |
| 最大 batch 4 吞吐 | 32,324.08 tok/s |

吞吐 Top 10 overall 结果：

| Rank | Batch | Avg ms | Throughput tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 4 | 506.867 | 32,324.08 |
| 2 | 2 | 257.908 | 31,763.26 |
| 3 | 3 | 386.925 | 31,758.08 |
| 4 | 1 | 135.027 | 30,334.77 |

## 数据稳定性

- 4 个 overall summary 换算为报告 duration 后，std 中位数为 0.317 ms。
- 最大 std 为 0.433 ms。
- P50、P95、P99 和 max 普遍接近，整体稳定性较好。
- 每个 batch 只有 30 个 repeat 样本；正式尾部对比建议提高到 100+ repeat。

## 完整结果表

| Batch | Input tokens | Avg ms | Min ms | P50 ms | P95 ms | P99 ms | Max ms | Std ms | Throughput tok/s | Scaling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 135.027 | 134.149 | 135.033 | 135.487 | 135.551 | 135.566 | 0.293 | 30,334.77 | 1.000x |
| 2 | 8,192 | 257.908 | 257.197 | 257.864 | 258.238 | 258.396 | 258.450 | 0.239 | 31,763.26 | 1.047x |
| 3 | 12,288 | 386.925 | 385.963 | 387.102 | 387.319 | 387.323 | 387.324 | 0.433 | 31,758.08 | 1.047x |
| 4 | 16,384 | 506.867 | 506.356 | 506.804 | 507.565 | 507.643 | 507.660 | 0.341 | 32,324.08 | 1.066x |

## 结果分析

1. 吞吐最高出现在 batch 4，为 32,324.08 tok/s。
2. 最大 batch 4 的吞吐为 32,324.08 tok/s，相对峰值变化 0.00%。
3. 本轮数据稳定性较好，std 中位数为 0.317 ms，最大 std 为 0.433 ms。
4. 正式 p99 对比建议将 `BENCHMARK_REPEATS` 提高到 100 或以上。

## 结论与建议

1. 在本轮 input length 4096、batch `1..4` 范围内，**batch 4 吞吐最高**，约 32,324.08 tok/s。
2. 最大 batch 4 平均latency为 506.867 ms。
3. 所有样本均在专用 GPU 5 上采集；监控期间目标卡没有外来进程。

## 数据完整性

```text
config records: 1
sample records: 120
summary records: 4
scaling records: 4
每个 batch repeat 数: 30
```
