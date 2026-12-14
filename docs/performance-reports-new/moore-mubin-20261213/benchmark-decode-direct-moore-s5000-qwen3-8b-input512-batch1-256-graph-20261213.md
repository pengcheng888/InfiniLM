# Decode-Direct Graph 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-13 23:10:11 - 2026-12-13 23:34:52 |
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
| Input length | 512 |
| Batch range | 1..256 |
| Max batched tokens | 18432 |
| Warmup / repeats | 3 / 30 |
| FFN | 完整模型，`INFINILM_USE_MLP=1` |
| 执行模式 | graph |
| Workspace | 1944 MiB |
| 权重加载 | 56.945 s |
| 单 case wall time | 1481.600 s |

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
  --batch-size "$(seq -s, 1 256)" \
  --input-len 512 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode decode-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-decode-direct-moore-s5000-qwen3-8b-input512-batch1-256-graph-20261213.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 250 | 256 |
| avg ms | 14.462 | 67.187 | 68.858 |
| p99 ms | 14.474 | 67.473 | 69.243 |
| throughput tok/s | 69.15 | 3,720.95 | 3,717.79 |
| scaling vs batch=1 | 1.000x | 53.814x | 53.768x |

## 4. 代表性 batch 汇总

完整 1..256 结果见 `summary.csv`。

| Batch | avg ms/step | min ms/step | p50 ms/step | p95 ms/step | p99 ms/step | std ms/step | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.462 | 14.453 | 14.462 | 14.470 | 14.474 | 0.005 | 69.15 | 1.000x |
| 2 | 14.554 | 14.541 | 14.554 | 14.566 | 14.570 | 0.007 | 137.42 | 1.987x |
| 4 | 15.008 | 14.992 | 15.007 | 15.021 | 15.025 | 0.008 | 266.53 | 3.855x |
| 8 | 16.196 | 16.173 | 16.185 | 16.214 | 16.386 | 0.049 | 493.96 | 7.144x |
| 16 | 17.566 | 17.551 | 17.566 | 17.581 | 17.603 | 0.011 | 910.85 | 13.173x |
| 32 | 20.520 | 20.482 | 20.509 | 20.567 | 20.792 | 0.069 | 1,559.45 | 22.553x |
| 64 | 27.575 | 27.531 | 27.570 | 27.624 | 27.648 | 0.026 | 2,320.94 | 33.566x |
| 128 | 40.754 | 40.509 | 40.677 | 41.253 | 41.404 | 0.226 | 3,140.76 | 45.423x |
| 250 | 67.187 | 66.987 | 67.191 | 67.293 | 67.473 | 0.098 | 3,720.95 | 53.814x |
| 256 | 68.858 | 68.641 | 68.862 | 68.971 | 69.243 | 0.127 | 3,717.79 | 53.768x |

### 4.1 分段平均

| Batch 区间 | avg ms/step | 平均 tok/s |
|---:|---:|---:|
| 1-16 | 15.879 | 520.59 |
| 17-32 | 18.940 | 1,284.34 |
| 33-48 | 22.164 | 1,821.84 |
| 49-64 | 25.667 | 2,197.87 |
| 65-80 | 32.132 | 2,254.32 |
| 81-96 | 35.139 | 2,519.93 |
| 97-112 | 35.601 | 2,934.85 |
| 113-128 | 39.161 | 3,076.09 |
| 129-144 | 44.725 | 3,051.86 |
| 145-160 | 49.226 | 3,098.95 |
| 161-176 | 50.834 | 3,314.35 |
| 177-192 | 54.249 | 3,400.84 |
| 193-208 | 57.357 | 3,495.45 |
| 209-224 | 60.459 | 3,580.69 |
| 225-240 | 64.023 | 3,631.35 |
| 241-256 | 67.613 | 3,675.46 |

### 4.2 最佳 batch 的 4 个 decode step

| Step | past KV | avg ms | p50 ms | p99 ms | std ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 512 | 67.261 | 67.263 | 67.995 | 0.237 |
| 1 | 513 | 67.170 | 67.241 | 67.433 | 0.159 |
| 2 | 514 | 67.176 | 67.234 | 67.451 | 0.161 |
| 3 | 515 | 67.142 | 67.199 | 67.471 | 0.162 |

## 5. 分析

最佳吞吐出现在 batch=250，为 3,720.95 tok/s；相对 batch=1 的 scaling 为 53.814x。
最大 batch=256 的吞吐为 3,717.79 tok/s，与最佳 batch 相比为 0.999x。
decode-direct 的延迟指标按 repeat 总时长除以 4 个 decode step 归一化；吞吐使用 bench.py 输出的 token/s。
本报告是完整模型口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=1`），包含 attention 与 MLP/FFN。

