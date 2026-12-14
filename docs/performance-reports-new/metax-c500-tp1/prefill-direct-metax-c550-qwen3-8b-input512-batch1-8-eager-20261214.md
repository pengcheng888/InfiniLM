# Prefill-Direct 性能报告

## 运行环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-14 11:06:06-2026-12-14 11:07:45（Asia/Shanghai） |
| 平台 | MetaX |
| 设备 | C550，物理 GPU 5，64 GiB |
| Driver / runtime | MetaX driver 3.3.12 / MACA 3.2.1.10 |
| InfiniLM commit | `8689457`（`add decoder layer attention and mlp env switches`） |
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
| 干扰检查 | 其他 GPU 上的外部进程采样点 38；多进程采样点 0 |

本报告对应的原始 JSONL 和 log 位于本目录：

```text
benchmark-prefill-direct-metax-c550-qwen3-8b-input512-batch1-8-eager-20261214.jsonl
benchmark-prefill-direct-metax-c550-qwen3-8b-input512-batch1-8-eager-20261214.log
```

## 构建与测试命令

C++ 扩展使用当前源码构建并安装：

```bash
bash build.sh
```

性能测试命令：

```bash
INFINILM_USE_ATTN=1 INFINILM_USE_MLP=1 \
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
  --benchmark-output benchmark-prefill-direct-metax-c550-qwen3-8b-input512-batch1-8-eager-20261214.jsonl \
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
| 权重加载时间 | 约 52.24 秒 |
| Paged cache blocks | 16 |
| Total benchmark wall time | 约 99.6 秒 |
| GPU 5 温度范围 | 32C-57C |
| GPU 5 功耗范围 | 54W-365W |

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
| 最高 prefill 吞吐 | batch 7，13,695.60 tok/s |
| batch 1 平均 latency | 52.985 ms |
| batch 7 平均 latency | 261.690 ms |
| 最大 batch 8 吞吐 | 13,345.74 tok/s |

吞吐 Top 10 overall 结果：

| Rank | Batch | Avg ms | Throughput tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 7 | 261.690 | 13,695.60 |
| 2 | 8 | 306.914 | 13,345.74 |
| 3 | 6 | 230.702 | 13,315.86 |
| 4 | 3 | 118.807 | 12,928.51 |
| 5 | 4 | 158.913 | 12,887.58 |
| 6 | 5 | 205.994 | 12,427.57 |
| 7 | 2 | 88.350 | 11,590.21 |
| 8 | 1 | 52.985 | 9,663.17 |

## 数据稳定性

- 8 个 overall summary 换算为报告 duration 后，std 中位数为 0.329 ms。
- 最大 std 为 0.383 ms。
- P50、P95、P99 和 max 普遍接近，整体稳定性较好。
- 每个 batch 只有 30 个 repeat 样本；正式尾部对比建议提高到 100+ repeat。

## 完整结果表

| Batch | Input tokens | Avg ms | Min ms | P50 ms | P95 ms | P99 ms | Max ms | Std ms | Throughput tok/s | Scaling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 52.985 | 52.661 | 52.923 | 53.587 | 53.869 | 53.878 | 0.283 | 9,663.17 | 1.000x |
| 2 | 1,024 | 88.350 | 88.010 | 88.248 | 89.215 | 89.297 | 89.299 | 0.343 | 11,590.21 | 1.199x |
| 3 | 1,536 | 118.807 | 118.366 | 118.722 | 119.384 | 119.571 | 119.640 | 0.347 | 12,928.51 | 1.338x |
| 4 | 2,048 | 158.913 | 158.544 | 158.839 | 159.424 | 159.506 | 159.522 | 0.231 | 12,887.58 | 1.334x |
| 5 | 2,560 | 205.994 | 205.534 | 205.918 | 206.621 | 206.787 | 206.832 | 0.334 | 12,427.57 | 1.286x |
| 6 | 3,072 | 230.702 | 230.209 | 230.605 | 231.409 | 231.455 | 231.474 | 0.383 | 13,315.86 | 1.378x |
| 7 | 3,584 | 261.690 | 261.185 | 261.679 | 262.106 | 262.178 | 262.181 | 0.252 | 13,695.60 | 1.417x |
| 8 | 4,096 | 306.914 | 306.390 | 306.814 | 307.493 | 307.683 | 307.751 | 0.324 | 13,345.74 | 1.381x |

## 结果分析

1. 吞吐最高出现在 batch 7，为 13,695.60 tok/s。
2. 最大 batch 8 的吞吐为 13,345.74 tok/s，相对峰值变化 -2.55%。
3. 本轮数据稳定性较好，std 中位数为 0.329 ms，最大 std 为 0.383 ms。
4. 正式 p99 对比建议将 `BENCHMARK_REPEATS` 提高到 100 或以上。

## 结论与建议

1. 在本轮 input length 512、batch `1..8` 范围内，**batch 7 吞吐最高**，约 13,695.60 tok/s。
2. 最大 batch 8 平均latency为 306.914 ms。
3. 所有样本均在专用 GPU 5 上采集；监控期间目标卡没有外来进程。

## 数据完整性

```text
config records: 1
sample records: 240
summary records: 8
scaling records: 8
每个 batch repeat 数: 30
```
