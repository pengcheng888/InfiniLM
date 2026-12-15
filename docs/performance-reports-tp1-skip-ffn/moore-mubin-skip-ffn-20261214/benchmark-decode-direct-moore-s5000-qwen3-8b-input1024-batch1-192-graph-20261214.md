# Decode-Direct Graph 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-15 09:10:18 - 2026-12-15 09:25:19 |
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
| Input length | 1024 |
| Batch range | 1..192 |
| Max batched tokens | 9216 |
| Warmup / repeats | 3 / 30 |
| FFN | skip-FFN（`INFINILM_USE_MLP=false`） |
| 执行模式 | graph |
| Workspace | 972 MiB |
| 权重加载 | 31.346 s |
| 单 case wall time | 901.722 s |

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
  --benchmark-output benchmark-decode-direct-moore-s5000-qwen3-8b-input1024-batch1-192-graph-20261214.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 189 | 192 |
| avg ms | 6.827 | 60.183 | 61.774 |
| p99 ms | 6.844 | 61.050 | 61.849 |
| throughput tok/s | 146.47 | 3,140.42 | 3,108.08 |
| scaling vs batch=1 | 1.000x | 21.441x | 21.220x |

## 4. 代表性 batch 汇总

完整 1..192 结果见 `summary.csv`。

| Batch | avg ms/step | min ms/step | p50 ms/step | p95 ms/step | p99 ms/step | std ms/step | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.827 | 6.805 | 6.826 | 6.843 | 6.844 | 0.010 | 146.47 | 1.000x |
| 2 | 7.068 | 7.058 | 7.069 | 7.074 | 7.075 | 0.004 | 282.96 | 1.932x |
| 4 | 7.200 | 7.175 | 7.185 | 7.233 | 7.430 | 0.058 | 555.59 | 3.793x |
| 8 | 9.101 | 9.087 | 9.096 | 9.114 | 9.186 | 0.022 | 879.02 | 6.001x |
| 16 | 11.192 | 11.173 | 11.191 | 11.209 | 11.214 | 0.008 | 1,429.56 | 9.760x |
| 32 | 15.352 | 15.326 | 15.346 | 15.361 | 15.506 | 0.040 | 2,084.35 | 14.231x |
| 64 | 25.074 | 25.034 | 25.070 | 25.106 | 25.209 | 0.037 | 2,552.50 | 17.427x |
| 128 | 43.656 | 43.566 | 43.667 | 43.714 | 43.724 | 0.037 | 2,931.99 | 20.018x |
| 189 | 60.183 | 60.025 | 60.134 | 60.315 | 61.050 | 0.223 | 3,140.42 | 21.441x |
| 192 | 61.774 | 61.585 | 61.778 | 61.844 | 61.849 | 0.049 | 3,108.08 | 21.220x |

### 4.1 分段平均

| Batch 区间 | avg ms/step | 平均 tok/s |
|---:|---:|---:|
| 1-16 | 8.599 | 932.38 |
| 17-32 | 13.258 | 1,833.43 |
| 33-48 | 17.695 | 2,283.47 |
| 49-64 | 22.367 | 2,523.86 |
| 65-80 | 27.847 | 2,602.83 |
| 81-96 | 32.432 | 2,727.88 |
| 97-112 | 36.241 | 2,882.99 |
| 113-128 | 41.224 | 2,922.65 |
| 129-144 | 46.191 | 2,954.74 |
| 145-160 | 50.571 | 3,015.75 |
| 161-176 | 54.844 | 3,072.30 |
| 177-192 | 59.670 | 3,092.17 |

### 4.2 最佳 batch 的 4 个 decode step

| Step | past KV | avg ms | p50 ms | p99 ms | std ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 1024 | 60.158 | 60.149 | 60.274 | 0.068 |
| 1 | 1025 | 60.118 | 60.137 | 60.277 | 0.111 |
| 2 | 1026 | 60.335 | 60.151 | 63.683 | 0.830 |
| 3 | 1027 | 60.121 | 60.128 | 60.312 | 0.106 |

## 5. 分析

最佳吞吐出现在 batch=189，为 3,140.42 tok/s；相对 batch=1 的 scaling 为 21.441x。
最大 batch=192 的吞吐为 3,108.08 tok/s，与最佳 batch 相比为 0.990x。
decode-direct 的延迟指标按 repeat 总时长除以 4 个 decode step 归一化；吞吐使用 bench.py 输出的 token/s。
本报告是 skip-FFN 口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`，跳过 post-attention RMSNorm 和 MLP），用于与 2026-12-08 无 MUBIN 基线对照，不能代表完整模型语义或端到端生成性能。

