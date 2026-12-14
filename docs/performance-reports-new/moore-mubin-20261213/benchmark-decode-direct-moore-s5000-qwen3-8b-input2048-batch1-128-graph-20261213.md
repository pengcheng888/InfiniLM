# Decode-Direct Graph 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-13 23:55:06 - 2026-12-14 00:09:14 |
| 平台 | Moore S5000 |
| 设备 | MTT S5000，物理 GPU 0，80 GiB |
| Driver | 3.3.6-server |
| InfiniLM commit | `8689457` |
| InfiniCore commit | `e6687bf` |
| mate | `0.2.8.post2` |
| torch | `2.7.1` |
| 模型 | Qwen3-8B |
| Attention | `flash-attn` |
| Tensor parallel | 1 |
| KV cache | paged，block size 256 |
| Input length | 2048 |
| Batch range | 1..128 |
| Max batched tokens | 18432 |
| Warmup / repeats | 3 / 30 |
| FFN | 完整模型，`INFINILM_USE_MLP=1` |
| 执行模式 | graph |
| Workspace | 1944 MiB |
| 权重加载 | 29.834 s |
| 单 case wall time | 848.310 s |

## 2. 复现命令

```bash
source /workspace/InfiniCore/scripts/set_env_linux.sh
cd /workspace/InfiniLM
MUSA_VISIBLE_DEVICES=0 \
python examples/bench.py \
  --device moore \
  --model /data-aisoft/mechdancer/models/Qwen3-8B \
  --temperature 1.0 \
  --top-p 0.8 \
  --top-k 1 \
  --port 8100 \
  --tp 1 \
  --block-size 256 \
  --batch-size "$(seq -s, 1 128)" \
  --input-len 2048 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode decode-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-decode-direct-moore-s5000-qwen3-8b-input2048-batch1-128-graph-20261213.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 126 | 128 |
| avg ms | 16.580 | 77.431 | 80.424 |
| p99 ms | 16.605 | 77.487 | 80.590 |
| throughput tok/s | 60.31 | 1,627.26 | 1,591.56 |
| scaling vs batch=1 | 1.000x | 26.980x | 26.388x |

## 4. 代表性 batch 汇总

完整 1..128 结果见 `summary.csv`。

| Batch | avg ms/step | min ms/step | p50 ms/step | p95 ms/step | p99 ms/step | std ms/step | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16.580 | 16.558 | 16.578 | 16.597 | 16.605 | 0.011 | 60.31 | 1.000x |
| 2 | 16.673 | 16.644 | 16.662 | 16.744 | 16.848 | 0.044 | 119.95 | 1.989x |
| 4 | 17.089 | 17.067 | 17.089 | 17.102 | 17.104 | 0.009 | 234.07 | 3.881x |
| 8 | 20.379 | 20.368 | 20.376 | 20.390 | 20.424 | 0.013 | 392.56 | 6.509x |
| 16 | 24.306 | 24.284 | 24.300 | 24.316 | 24.438 | 0.035 | 658.27 | 10.914x |
| 32 | 31.151 | 31.121 | 31.153 | 31.170 | 31.177 | 0.012 | 1,027.27 | 17.032x |
| 64 | 48.309 | 48.266 | 48.303 | 48.343 | 48.351 | 0.020 | 1,324.81 | 21.966x |
| 126 | 77.431 | 77.368 | 77.430 | 77.482 | 77.487 | 0.036 | 1,627.26 | 26.980x |
| 128 | 80.424 | 80.330 | 80.421 | 80.531 | 80.590 | 0.057 | 1,591.56 | 26.388x |

### 4.1 分段平均

| Batch 区间 | avg ms/step | 平均 tok/s |
|---:|---:|---:|
| 1-16 | 19.582 | 412.71 |
| 17-32 | 27.572 | 881.46 |
| 33-48 | 35.200 | 1,147.55 |
| 49-64 | 43.459 | 1,298.65 |
| 65-80 | 54.785 | 1,322.56 |
| 81-96 | 62.457 | 1,416.58 |
| 97-112 | 67.503 | 1,547.67 |
| 113-128 | 76.087 | 1,583.44 |

### 4.2 最佳 batch 的 4 个 decode step

| Step | past KV | avg ms | p50 ms | p99 ms | std ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 2048 | 77.442 | 77.467 | 77.558 | 0.080 |
| 1 | 2049 | 77.430 | 77.422 | 77.684 | 0.094 |
| 2 | 2050 | 77.399 | 77.351 | 77.546 | 0.091 |
| 3 | 2051 | 77.452 | 77.479 | 77.542 | 0.069 |

## 5. 分析

最佳吞吐出现在 batch=126，为 1,627.26 tok/s；相对 batch=1 的 scaling 为 26.980x。
最大 batch=128 的吞吐为 1,591.56 tok/s，与最佳 batch 相比为 0.978x。
decode-direct 的延迟指标按 repeat 总时长除以 4 个 decode step 归一化；吞吐使用 bench.py 输出的 token/s。
本报告是完整模型口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=1`），包含 attention 与 MLP/FFN。

