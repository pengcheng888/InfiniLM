# Decode-Direct Graph 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-15 09:36:49 - 2026-12-15 09:42:17 |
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
| Input length | 4096 |
| Batch range | 1..64 |
| Max batched tokens | 18432 |
| Warmup / repeats | 3 / 30 |
| FFN | skip-FFN（`INFINILM_USE_MLP=false`） |
| 执行模式 | graph |
| Workspace | 1944 MiB |
| 权重加载 | 16.576 s |
| 单 case wall time | 328.643 s |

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
  --batch-size "$(seq -s, 1 64)" \
  --input-len 4096 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode decode-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-decode-direct-moore-s5000-qwen3-8b-input4096-batch1-64-graph-20261214.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 63 | 64 |
| avg ms | 10.954 | 61.255 | 66.337 |
| p99 ms | 10.986 | 61.895 | 66.547 |
| throughput tok/s | 91.29 | 1,028.49 | 964.76 |
| scaling vs batch=1 | 1.000x | 11.267x | 10.568x |

## 4. 代表性 batch 汇总

完整 1..64 结果见 `summary.csv`。

| Batch | avg ms/step | min ms/step | p50 ms/step | p95 ms/step | p99 ms/step | std ms/step | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.954 | 10.945 | 10.953 | 10.966 | 10.986 | 0.009 | 91.29 | 1.000x |
| 2 | 11.180 | 11.170 | 11.180 | 11.188 | 11.189 | 0.005 | 178.88 | 1.960x |
| 4 | 11.329 | 11.321 | 11.328 | 11.339 | 11.343 | 0.005 | 353.07 | 3.868x |
| 8 | 17.685 | 17.675 | 17.685 | 17.694 | 17.695 | 0.005 | 452.35 | 4.955x |
| 16 | 23.925 | 23.905 | 23.917 | 23.971 | 24.020 | 0.026 | 668.75 | 7.326x |
| 32 | 36.328 | 36.251 | 36.276 | 36.487 | 36.572 | 0.097 | 880.86 | 9.649x |
| 63 | 61.255 | 61.138 | 61.197 | 61.665 | 61.895 | 0.177 | 1,028.49 | 11.267x |
| 64 | 66.337 | 66.286 | 66.329 | 66.351 | 66.547 | 0.056 | 964.76 | 10.568x |

### 4.1 分段平均

| Batch 区间 | avg ms/step | 平均 tok/s |
|---:|---:|---:|
| 1-8 | 12.271 | 356.55 |
| 9-16 | 19.376 | 644.26 |
| 17-24 | 26.317 | 779.92 |
| 25-32 | 33.216 | 859.39 |
| 33-40 | 40.092 | 911.57 |
| 41-48 | 47.007 | 947.39 |
| 49-56 | 53.956 | 973.34 |
| 57-64 | 61.609 | 982.09 |

### 4.2 最佳 batch 的 4 个 decode step

| Step | past KV | avg ms | p50 ms | p99 ms | std ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 4096 | 61.362 | 61.197 | 63.207 | 0.538 |
| 1 | 4097 | 61.218 | 61.209 | 61.529 | 0.084 |
| 2 | 4098 | 61.233 | 61.195 | 62.281 | 0.275 |
| 3 | 4099 | 61.204 | 61.211 | 61.266 | 0.033 |

## 5. 分析

最佳吞吐出现在 batch=63，为 1,028.49 tok/s；相对 batch=1 的 scaling 为 11.267x。
最大 batch=64 的吞吐为 964.76 tok/s，与最佳 batch 相比为 0.938x。
decode-direct 的延迟指标按 repeat 总时长除以 4 个 decode step 归一化；吞吐使用 bench.py 输出的 token/s。
本报告是 skip-FFN 口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`，跳过 post-attention RMSNorm 和 MLP），用于与 2026-12-08 无 MUBIN 基线对照，不能代表完整模型语义或端到端生成性能。

