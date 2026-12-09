# Prefill-Direct 性能报告

## 运行环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-06 14:00:49-2026-12-06 14:02:08（Asia/Shanghai） |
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
| 输入长度 | 512 tokens / request |
| Batch size | 1..8，共 8 个形状 |
| Warmup | 每个形状 3 次 repeat |
| 正式样本 | 每个形状 30 次 repeat |
| Batch 执行顺序 | random seed 2026 |
| 干扰检查 | HCU 2 外来进程采样点 0；HCU 2 多进程采样点 0；其它 HCU 进程采样点 351 |

本报告对应的原始 JSONL 和 log 位于本目录：

```text
benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input512-batch1-8-eager-20261206.jsonl
benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input512-batch1-8-eager-20261206.log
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
  --input-len 512 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input512-batch1-8-eager-20261206.jsonl \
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
| 权重加载时间 | 约 61.92 秒 |
| Paged cache blocks | 16 |
| Total benchmark wall time | 约 79.5 秒 |
| 全轮 HCU 2 显存峰值 | 63,719 MiB |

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
| 最高 prefill 吞吐 | batch 5，39,544.70 tok/s |
| batch 1 平均 latency | 21.220 ms |
| batch 5 平均 latency | 64.737 ms |
| 最大 batch 8 吞吐 | 38,660.78 tok/s |

吞吐 Top 10 overall 结果：

| Rank | Batch | Avg ms | Throughput tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 5 | 64.737 | 39,544.70 |
| 2 | 8 | 105.947 | 38,660.78 |
| 3 | 7 | 93.659 | 38,266.67 |
| 4 | 6 | 82.826 | 37,089.88 |
| 5 | 4 | 57.732 | 35,474.11 |
| 6 | 3 | 44.351 | 34,632.66 |
| 7 | 2 | 32.439 | 31,566.97 |
| 8 | 1 | 21.220 | 24,128.29 |

## 数据稳定性

- 8 个 overall summary 换算为报告 duration 后，std 中位数为 0.063 ms。
- 最大 std 为 0.113 ms。
- P50、P95、P99 和 max 普遍接近，整体稳定性较好。
- 每个 batch 只有 30 个 repeat 样本；正式尾部对比建议提高到 100+ repeat。

## 完整结果表

| Batch | Input tokens | Avg ms | Min ms | P50 ms | P95 ms | P99 ms | Max ms | Std ms | Throughput tok/s | Scaling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 21.220 | 21.128 | 21.223 | 21.317 | 21.458 | 21.496 | 0.067 | 24,128.29 | 1.000x |
| 2 | 1,024 | 32.439 | 32.398 | 32.427 | 32.501 | 32.558 | 32.574 | 0.038 | 31,566.97 | 1.308x |
| 3 | 1,536 | 44.351 | 44.261 | 44.339 | 44.448 | 44.490 | 44.504 | 0.059 | 34,632.66 | 1.435x |
| 4 | 2,048 | 57.732 | 57.528 | 57.729 | 57.924 | 57.955 | 57.958 | 0.113 | 35,474.11 | 1.470x |
| 5 | 2,560 | 64.737 | 64.692 | 64.735 | 64.790 | 64.802 | 64.802 | 0.025 | 39,544.70 | 1.639x |
| 6 | 3,072 | 82.826 | 82.681 | 82.820 | 82.914 | 82.954 | 82.970 | 0.069 | 37,089.88 | 1.537x |
| 7 | 3,584 | 93.659 | 93.592 | 93.644 | 93.725 | 93.764 | 93.779 | 0.039 | 38,266.67 | 1.586x |
| 8 | 4,096 | 105.947 | 105.777 | 105.928 | 106.099 | 106.102 | 106.102 | 0.078 | 38,660.78 | 1.602x |

## 结果分析

1. 吞吐最高出现在 batch 5，为 39,544.70 tok/s。
2. 最大 batch 8 的吞吐为 38,660.78 tok/s，相对峰值变化 -2.24%。
3. 本轮数据稳定性较好，std 中位数为 0.063 ms，最大 std 为 0.113 ms。
4. 正式 p99 对比建议将 `BENCHMARK_REPEATS` 提高到 100 或以上。

## 结论与建议

1. 在本轮 input length 512、batch `1..8` 范围内，**batch 5 吞吐最高**，约 39,544.70 tok/s。
2. 最大 batch 8 平均latency为 105.947 ms。
3. 所有样本均在专用 HCU 2 上采集；监控期间目标卡没有外来进程。

## 数据完整性

```text
config records: 1
sample records: 240
summary records: 8
scaling records: 8
每个 batch repeat 数: 30
```
