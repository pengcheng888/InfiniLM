# Decode-Direct Graph 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-13 23:35:01 - 2026-12-13 23:54:57 |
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
| Input length | 1024 |
| Batch range | 1..192 |
| Max batched tokens | 9216 |
| Warmup / repeats | 3 / 30 |
| FFN | 完整模型，`INFINILM_USE_MLP=1` |
| 执行模式 | graph |
| Workspace | 972 MiB |
| 权重加载 | 42.523 s |
| 单 case wall time | 1196.531 s |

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
  --batch-size "$(seq -s, 1 192)" \
  --input-len 1024 \
  --output-len 1 \
  --max-num-batched-tokens 9216 \
  --benchmark-mode decode-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-decode-direct-moore-s5000-qwen3-8b-input1024-batch1-192-graph-20261213.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 188 | 192 |
| avg ms | 15.277 | 73.410 | 75.392 |
| p99 ms | 15.466 | 73.762 | 76.621 |
| throughput tok/s | 65.46 | 2,560.97 | 2,546.70 |
| scaling vs batch=1 | 1.000x | 39.125x | 38.907x |

## 4. 代表性 batch 汇总

完整 1..192 结果见 `summary.csv`。

| Batch | avg ms/step | min ms/step | p50 ms/step | p95 ms/step | p99 ms/step | std ms/step | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15.277 | 15.251 | 15.264 | 15.352 | 15.466 | 0.048 | 65.46 | 1.000x |
| 2 | 15.295 | 15.268 | 15.281 | 15.292 | 15.591 | 0.078 | 130.76 | 1.998x |
| 4 | 15.709 | 15.694 | 15.709 | 15.722 | 15.726 | 0.007 | 254.63 | 3.890x |
| 8 | 17.605 | 17.588 | 17.599 | 17.613 | 17.712 | 0.028 | 454.43 | 6.942x |
| 16 | 19.706 | 19.689 | 19.706 | 19.719 | 19.723 | 0.008 | 811.93 | 12.404x |
| 32 | 24.207 | 24.171 | 24.190 | 24.214 | 24.531 | 0.085 | 1,321.95 | 20.196x |
| 64 | 34.596 | 34.547 | 34.586 | 34.616 | 34.919 | 0.085 | 1,849.90 | 28.262x |
| 128 | 54.037 | 53.958 | 54.038 | 54.097 | 54.107 | 0.038 | 2,368.74 | 36.188x |
| 188 | 73.410 | 73.275 | 73.402 | 73.515 | 73.762 | 0.105 | 2,560.97 | 39.125x |
| 192 | 75.392 | 75.221 | 75.293 | 76.144 | 76.621 | 0.330 | 2,546.70 | 38.907x |

### 4.1 分段平均

| Batch 区间 | avg ms/step | 平均 tok/s |
|---:|---:|---:|
| 1-16 | 17.068 | 480.37 |
| 17-32 | 22.118 | 1,099.40 |
| 33-48 | 26.608 | 1,517.54 |
| 49-64 | 31.746 | 1,777.23 |
| 65-80 | 39.860 | 1,817.53 |
| 81-96 | 45.018 | 1,968.30 |
| 97-112 | 46.629 | 2,241.20 |
| 113-128 | 51.613 | 2,334.06 |
| 129-144 | 58.756 | 2,323.00 |
| 145-160 | 64.742 | 2,356.16 |
| 161-176 | 67.897 | 2,481.46 |
| 177-192 | 73.199 | 2,520.73 |

### 4.2 最佳 batch 的 4 个 decode step

| Step | past KV | avg ms | p50 ms | p99 ms | std ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 1024 | 73.401 | 73.417 | 73.613 | 0.116 |
| 1 | 1025 | 73.368 | 73.410 | 73.604 | 0.146 |
| 2 | 1026 | 73.457 | 73.410 | 74.768 | 0.349 |
| 3 | 1027 | 73.413 | 73.430 | 73.576 | 0.099 |

## 5. 分析

最佳吞吐出现在 batch=188，为 2,560.97 tok/s；相对 batch=1 的 scaling 为 39.125x。
最大 batch=192 的吞吐为 2,546.70 tok/s，与最佳 batch 相比为 0.994x。
decode-direct 的延迟指标按 repeat 总时长除以 4 个 decode step 归一化；吞吐使用 bench.py 输出的 token/s。
本报告是完整模型口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=1`），包含 attention 与 MLP/FFN。

