# Decode-Direct Graph 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-15 09:25:28 - 2026-12-15 09:36:41 |
| 平台 | Moore S5000 |
| 设备 | MTT S5000，物理 GPU 0，80 GiB |
| Driver | 3.3.6-server |
| InfiniLM commit | `2d36357` |
| InfiniCore commit | `62e03a3` |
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
| FFN | skip-FFN（`INFINILM_USE_MLP=false`） |
| 执行模式 | graph |
| Workspace | 1944 MiB |
| 权重加载 | 23.508 s |
| 单 case wall time | 673.695 s |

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
  --benchmark-output benchmark-decode-direct-moore-s5000-qwen3-8b-input2048-batch1-128-graph-20261214.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 126 | 128 |
| avg ms | 8.217 | 67.162 | 70.073 |
| p99 ms | 8.245 | 67.460 | 70.123 |
| throughput tok/s | 121.69 | 1,876.05 | 1,826.67 |
| scaling vs batch=1 | 1.000x | 15.416x | 15.010x |

## 4. 代表性 batch 汇总

完整 1..128 结果见 `summary.csv`。

| Batch | avg ms/step | min ms/step | p50 ms/step | p95 ms/step | p99 ms/step | std ms/step | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.217 | 8.202 | 8.215 | 8.230 | 8.245 | 0.009 | 121.69 | 1.000x |
| 2 | 8.455 | 8.448 | 8.455 | 8.462 | 8.464 | 0.004 | 236.55 | 1.944x |
| 4 | 8.570 | 8.549 | 8.564 | 8.576 | 8.719 | 0.039 | 466.73 | 3.835x |
| 8 | 11.964 | 11.949 | 11.959 | 11.972 | 12.047 | 0.022 | 668.67 | 5.495x |
| 16 | 15.604 | 15.587 | 15.601 | 15.626 | 15.647 | 0.012 | 1,025.36 | 8.426x |
| 32 | 22.350 | 22.335 | 22.349 | 22.362 | 22.365 | 0.008 | 1,431.79 | 11.766x |
| 64 | 38.863 | 38.825 | 38.861 | 38.891 | 38.919 | 0.022 | 1,646.81 | 13.532x |
| 126 | 67.162 | 67.072 | 67.148 | 67.198 | 67.460 | 0.080 | 1,876.05 | 15.416x |
| 128 | 70.073 | 70.001 | 70.077 | 70.115 | 70.123 | 0.032 | 1,826.67 | 15.010x |

### 4.1 分段平均

| Batch 区间 | avg ms/step | 平均 tok/s |
|---:|---:|---:|
| 1-16 | 11.066 | 717.87 |
| 17-32 | 18.813 | 1,293.91 |
| 33-48 | 26.341 | 1,535.30 |
| 49-64 | 34.175 | 1,652.47 |
| 65-80 | 42.794 | 1,694.01 |
| 81-96 | 50.610 | 1,748.48 |
| 97-112 | 57.537 | 1,816.08 |
| 113-128 | 65.817 | 1,830.72 |

### 4.2 最佳 batch 的 4 个 decode step

| Step | past KV | avg ms | p50 ms | p99 ms | std ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 2048 | 67.227 | 67.180 | 68.420 | 0.300 |
| 1 | 2049 | 67.180 | 67.177 | 67.437 | 0.086 |
| 2 | 2050 | 67.097 | 67.121 | 67.204 | 0.065 |
| 3 | 2051 | 67.147 | 67.160 | 67.272 | 0.073 |

## 5. 分析

最佳吞吐出现在 batch=126，为 1,876.05 tok/s；相对 batch=1 的 scaling 为 15.416x。
最大 batch=128 的吞吐为 1,826.67 tok/s，与最佳 batch 相比为 0.974x。
decode-direct 的延迟指标按 repeat 总时长除以 4 个 decode step 归一化；吞吐使用 bench.py 输出的 token/s。
本报告是 skip-FFN 口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`，跳过 post-attention RMSNorm 和 MLP），用于与 2026-12-08 无 MUBIN 基线对照，不能代表完整模型语义或端到端生成性能。

