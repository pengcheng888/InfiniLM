# Decode-Direct Graph 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-15 08:52:30 - 2026-12-15 09:10:10 |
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
| Input length | 512 |
| Batch range | 1..256 |
| Max batched tokens | 18432 |
| Warmup / repeats | 3 / 30 |
| FFN | skip-FFN（`INFINILM_USE_MLP=false`） |
| 执行模式 | graph |
| Workspace | 1944 MiB |
| 权重加载 | 40.027 s |
| 单 case wall time | 1060.176 s |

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
  --benchmark-output benchmark-decode-direct-moore-s5000-qwen3-8b-input512-batch1-256-graph-20261214.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 252 | 256 |
| avg ms | 6.046 | 52.658 | 53.671 |
| p99 ms | 6.066 | 52.756 | 53.980 |
| throughput tok/s | 165.40 | 4,785.63 | 4,769.82 |
| scaling vs batch=1 | 1.000x | 28.934x | 28.838x |

## 4. 代表性 batch 汇总

完整 1..256 结果见 `summary.csv`。

| Batch | avg ms/step | min ms/step | p50 ms/step | p95 ms/step | p99 ms/step | std ms/step | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.046 | 6.027 | 6.043 | 6.065 | 6.066 | 0.012 | 165.40 | 1.000x |
| 2 | 6.356 | 6.345 | 6.356 | 6.366 | 6.369 | 0.006 | 314.66 | 1.902x |
| 4 | 6.484 | 6.473 | 6.484 | 6.495 | 6.496 | 0.006 | 616.89 | 3.730x |
| 8 | 7.708 | 7.700 | 7.708 | 7.715 | 7.719 | 0.004 | 1,037.86 | 6.275x |
| 16 | 9.031 | 9.016 | 9.031 | 9.046 | 9.070 | 0.012 | 1,771.62 | 10.711x |
| 32 | 11.707 | 11.685 | 11.707 | 11.728 | 11.744 | 0.013 | 2,733.40 | 16.526x |
| 64 | 18.093 | 18.039 | 18.093 | 18.121 | 18.128 | 0.019 | 3,537.33 | 21.387x |
| 128 | 30.327 | 30.285 | 30.337 | 30.356 | 30.362 | 0.022 | 4,220.60 | 25.518x |
| 252 | 52.658 | 52.467 | 52.665 | 52.739 | 52.756 | 0.067 | 4,785.63 | 28.934x |
| 256 | 53.671 | 53.420 | 53.665 | 53.822 | 53.980 | 0.114 | 4,769.82 | 28.838x |

### 4.1 分段平均

| Batch 区间 | avg ms/step | 平均 tok/s |
|---:|---:|---:|
| 1-16 | 7.412 | 1,091.07 |
| 17-32 | 10.315 | 2,355.59 |
| 33-48 | 13.260 | 3,045.47 |
| 49-64 | 16.331 | 3,455.52 |
| 65-80 | 20.115 | 3,602.49 |
| 81-96 | 23.235 | 3,807.24 |
| 97-112 | 25.489 | 4,098.61 |
| 113-128 | 28.810 | 4,181.55 |
| 129-144 | 32.121 | 4,248.73 |
| 145-160 | 34.912 | 4,368.30 |
| 161-176 | 37.558 | 4,486.36 |
| 177-192 | 40.631 | 4,540.76 |
| 193-208 | 43.409 | 4,618.75 |
| 209-224 | 46.237 | 4,682.10 |
| 225-240 | 49.500 | 4,696.86 |
| 241-256 | 52.451 | 4,737.69 |

### 4.2 最佳 batch 的 4 个 decode step

| Step | past KV | avg ms | p50 ms | p99 ms | std ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 512 | 52.609 | 52.659 | 52.719 | 0.118 |
| 1 | 513 | 52.684 | 52.713 | 52.785 | 0.107 |
| 2 | 514 | 52.643 | 52.669 | 52.747 | 0.109 |
| 3 | 515 | 52.695 | 52.739 | 52.929 | 0.156 |

## 5. 分析

最佳吞吐出现在 batch=252，为 4,785.63 tok/s；相对 batch=1 的 scaling 为 28.934x。
最大 batch=256 的吞吐为 4,769.82 tok/s，与最佳 batch 相比为 0.997x。
decode-direct 的延迟指标按 repeat 总时长除以 4 个 decode step 归一化；吞吐使用 bench.py 输出的 token/s。
本报告是 skip-FFN 口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`，跳过 post-attention RMSNorm 和 MLP），用于与 2026-12-08 无 MUBIN 基线对照，不能代表完整模型语义或端到端生成性能。

