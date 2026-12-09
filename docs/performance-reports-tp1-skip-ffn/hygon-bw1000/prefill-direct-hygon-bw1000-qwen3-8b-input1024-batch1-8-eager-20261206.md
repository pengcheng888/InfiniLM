# Prefill-Direct 性能报告

## 运行环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-06 14:02:34-2026-12-06 14:03:13（Asia/Shanghai） |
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
| Max batched tokens | 9,216 |
| Tensor parallel size | 1 |
| 输入长度 | 1,024 tokens / request |
| Batch size | 1..8，共 8 个形状 |
| Warmup | 每个形状 3 次 repeat |
| 正式样本 | 每个形状 30 次 repeat |
| Batch 执行顺序 | random seed 2026 |
| 干扰检查 | HCU 2 外来进程采样点 0；HCU 2 多进程采样点 0；其它 HCU 进程采样点 351 |

本报告对应的原始 JSONL 和 log 位于本目录：

```text
benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input1024-batch1-8-eager-20261206.jsonl
benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input1024-batch1-8-eager-20261206.log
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
  --input-len 1024 \
  --output-len 1 \
  --max-num-batched-tokens 9216 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-hygon-bw1000-qwen3-8b-input1024-batch1-8-eager-20261206.jsonl \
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
| Workspace allocation | 972.0 MiB |
| 权重加载时间 | 约 3.54 秒 |
| Paged cache blocks | 32 |
| Total benchmark wall time | 约 39.4 秒 |
| 全轮 HCU 2 显存峰值 | 63,719 MiB |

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
| 最高 prefill 吞吐 | batch 5，35,941.84 tok/s |
| batch 1 平均 latency | 36.242 ms |
| batch 5 平均 latency | 142.452 ms |
| 最大 batch 8 吞吐 | 35,584.11 tok/s |

吞吐 Top 10 overall 结果：

| Rank | Batch | Avg ms | Throughput tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 5 | 142.452 | 35,941.84 |
| 2 | 8 | 230.215 | 35,584.11 |
| 3 | 7 | 201.865 | 35,508.91 |
| 4 | 6 | 173.733 | 35,364.61 |
| 5 | 4 | 119.062 | 34,402.19 |
| 6 | 3 | 92.582 | 33,181.49 |
| 7 | 2 | 64.830 | 31,590.27 |
| 8 | 1 | 36.242 | 28,254.27 |

## 数据稳定性

- 8 个 overall summary 换算为报告 duration 后，std 中位数为 0.085 ms。
- 最大 std 为 0.121 ms。
- P50、P95、P99 和 max 普遍接近，整体稳定性较好。
- 每个 batch 只有 30 个 repeat 样本；正式尾部对比建议提高到 100+ repeat。

## 完整结果表

| Batch | Input tokens | Avg ms | Min ms | P50 ms | P95 ms | P99 ms | Max ms | Std ms | Throughput tok/s | Scaling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,024 | 36.242 | 36.129 | 36.231 | 36.372 | 36.404 | 36.416 | 0.071 | 28,254.27 | 1.000x |
| 2 | 2,048 | 64.830 | 64.656 | 64.835 | 64.991 | 65.033 | 65.049 | 0.099 | 31,590.27 | 1.118x |
| 3 | 3,072 | 92.582 | 92.352 | 92.581 | 92.711 | 92.761 | 92.771 | 0.085 | 33,181.49 | 1.174x |
| 4 | 4,096 | 119.062 | 118.896 | 119.073 | 119.178 | 119.248 | 119.274 | 0.085 | 34,402.19 | 1.218x |
| 5 | 5,120 | 142.452 | 142.382 | 142.446 | 142.564 | 142.583 | 142.588 | 0.052 | 35,941.84 | 1.272x |
| 6 | 6,144 | 173.733 | 173.633 | 173.726 | 173.831 | 173.930 | 173.957 | 0.062 | 35,364.61 | 1.252x |
| 7 | 7,168 | 201.865 | 201.596 | 201.895 | 202.059 | 202.097 | 202.106 | 0.121 | 35,508.91 | 1.257x |
| 8 | 8,192 | 230.215 | 230.038 | 230.209 | 230.350 | 230.367 | 230.370 | 0.094 | 35,584.11 | 1.259x |

## 结果分析

1. 吞吐最高出现在 batch 5，为 35,941.84 tok/s。
2. 最大 batch 8 的吞吐为 35,584.11 tok/s，相对峰值变化 -1.00%。
3. 本轮数据稳定性较好，std 中位数为 0.085 ms，最大 std 为 0.121 ms。
4. 正式 p99 对比建议将 `BENCHMARK_REPEATS` 提高到 100 或以上。

## 结论与建议

1. 在本轮 input length 1024、batch `1..8` 范围内，**batch 5 吞吐最高**，约 35,941.84 tok/s。
2. 最大 batch 8 平均latency为 230.215 ms。
3. 所有样本均在专用 HCU 2 上采集；监控期间目标卡没有外来进程。

## 数据完整性

```text
config records: 1
sample records: 240
summary records: 8
scaling records: 8
每个 batch repeat 数: 30
```
