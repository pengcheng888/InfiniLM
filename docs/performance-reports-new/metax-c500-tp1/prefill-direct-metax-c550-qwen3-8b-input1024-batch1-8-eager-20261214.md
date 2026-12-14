# Prefill-Direct 性能报告

## 运行环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-14 11:08:02-2026-12-14 11:09:42（Asia/Shanghai） |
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
| Max batched tokens | 9,216 |
| Tensor parallel size | 1 |
| 输入长度 | 1,024 tokens / request |
| Batch size | 1..8，共 8 个形状 |
| Warmup | 每个形状 3 次 repeat |
| 正式样本 | 每个形状 30 次 repeat |
| Batch 执行顺序 | random seed 2026 |
| 干扰检查 | 其他 GPU 上的外部进程采样点 38；多进程采样点 0 |

本报告对应的原始 JSONL 和 log 位于本目录：

```text
benchmark-prefill-direct-metax-c550-qwen3-8b-input1024-batch1-8-eager-20261214.jsonl
benchmark-prefill-direct-metax-c550-qwen3-8b-input1024-batch1-8-eager-20261214.log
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
  --input-len 1024 \
  --output-len 1 \
  --max-num-batched-tokens 9216 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-metax-c550-qwen3-8b-input1024-batch1-8-eager-20261214.jsonl \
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
| 权重加载时间 | 约 9.22 秒 |
| Paged cache blocks | 32 |
| Total benchmark wall time | 约 100.7 秒 |
| GPU 5 温度范围 | 32C-57C |
| GPU 5 功耗范围 | 54W-365W |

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
| 最高 prefill 吞吐 | batch 7，13,691.31 tok/s |
| batch 1 平均 latency | 88.660 ms |
| batch 7 平均 latency | 523.544 ms |
| 最大 batch 8 吞吐 | 13,638.84 tok/s |

吞吐 Top 10 overall 结果：

| Rank | Batch | Avg ms | Throughput tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 7 | 523.544 | 13,691.31 |
| 2 | 8 | 600.638 | 13,638.84 |
| 3 | 6 | 452.092 | 13,590.14 |
| 4 | 3 | 233.994 | 13,128.56 |
| 5 | 4 | 312.149 | 13,121.94 |
| 6 | 5 | 393.662 | 13,006.10 |
| 7 | 2 | 161.157 | 12,708.12 |
| 8 | 1 | 88.660 | 11,549.72 |

## 数据稳定性

- 8 个 overall summary 换算为报告 duration 后，std 中位数为 0.500 ms。
- 最大 std 为 0.980 ms。
- P50、P95、P99 和 max 普遍接近，整体稳定性较好。
- 每个 batch 只有 30 个 repeat 样本；正式尾部对比建议提高到 100+ repeat。

## 完整结果表

| Batch | Input tokens | Avg ms | Min ms | P50 ms | P95 ms | P99 ms | Max ms | Std ms | Throughput tok/s | Scaling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,024 | 88.660 | 87.911 | 88.450 | 90.439 | 92.386 | 92.725 | 0.980 | 11,549.72 | 1.000x |
| 2 | 2,048 | 161.157 | 160.075 | 160.903 | 162.405 | 162.542 | 162.567 | 0.618 | 12,708.12 | 1.100x |
| 3 | 3,072 | 233.994 | 231.986 | 234.275 | 234.787 | 234.829 | 234.831 | 0.711 | 13,128.56 | 1.137x |
| 4 | 4,096 | 312.149 | 311.587 | 311.961 | 313.344 | 313.787 | 313.821 | 0.528 | 13,121.94 | 1.136x |
| 5 | 5,120 | 393.662 | 392.254 | 393.649 | 394.198 | 394.647 | 394.808 | 0.471 | 13,006.10 | 1.126x |
| 6 | 6,144 | 452.092 | 451.760 | 451.993 | 452.552 | 452.616 | 452.621 | 0.245 | 13,590.14 | 1.177x |
| 7 | 7,168 | 523.544 | 523.018 | 523.536 | 523.908 | 524.291 | 524.446 | 0.290 | 13,691.31 | 1.185x |
| 8 | 8,192 | 600.638 | 599.284 | 600.707 | 600.972 | 601.001 | 601.011 | 0.349 | 13,638.84 | 1.181x |

## 结果分析

1. 吞吐最高出现在 batch 7，为 13,691.31 tok/s。
2. 最大 batch 8 的吞吐为 13,638.84 tok/s，相对峰值变化 -0.38%。
3. 本轮数据稳定性较好，std 中位数为 0.500 ms，最大 std 为 0.980 ms。
4. 正式 p99 对比建议将 `BENCHMARK_REPEATS` 提高到 100 或以上。

## 结论与建议

1. 在本轮 input length 1024、batch `1..8` 范围内，**batch 7 吞吐最高**，约 13,691.31 tok/s。
2. 最大 batch 8 平均latency为 600.638 ms。
3. 所有样本均在专用 GPU 5 上采集；监控期间目标卡没有外来进程。

## 数据完整性

```text
config records: 1
sample records: 240
summary records: 8
scaling records: 8
每个 batch repeat 数: 30
```
