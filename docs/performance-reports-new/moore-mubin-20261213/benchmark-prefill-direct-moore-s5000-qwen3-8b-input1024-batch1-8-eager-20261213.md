# Prefill-Direct 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-13 23:02:48 - 2026-12-13 23:04:31 |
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
| Batch range | 1..8 |
| Max batched tokens | 9216 |
| Warmup / repeats | 3 / 30 |
| FFN | 完整模型，`INFINILM_USE_MLP=1` |
| 执行模式 | eager |
| Workspace | 972 MiB |
| 权重加载 | 12.152 s |
| 单 case wall time | 103.088 s |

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
  --batch-size 1,2,3,4,5,6,7,8 \
  --input-len 1024 \
  --output-len 1 \
  --max-num-batched-tokens 9216 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-moore-s5000-qwen3-8b-input1024-batch1-8-eager-20261213.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 4 | 8 |
| avg ms | 76.484 | 290.873 | 597.634 |
| p99 ms | 78.036 | 303.405 | 616.735 |
| throughput tok/s | 13,388.40 | 14,081.75 | 13,707.38 |
| scaling vs batch=1 | 1.000x | 1.052x | 1.024x |

## 4. 全部 batch 汇总

| Batch | avg ms | min ms | p50 ms | p95 ms | p99 ms | max ms | std ms | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 76.484 | 74.798 | 76.395 | 77.814 | 78.036 | 78.087 | 0.795 | 13,388.40 | 1.000x |
| 2 | 146.463 | 143.216 | 146.203 | 150.427 | 151.095 | 151.169 | 2.274 | 13,983.09 | 1.044x |
| 3 | 223.784 | 219.869 | 224.532 | 227.537 | 227.733 | 227.796 | 2.656 | 13,727.55 | 1.025x |
| 4 | 290.873 | 286.873 | 288.449 | 299.182 | 303.405 | 304.596 | 4.285 | 14,081.75 | 1.052x |
| 5 | 373.188 | 368.462 | 373.590 | 377.066 | 379.337 | 379.607 | 2.316 | 13,719.61 | 1.025x |
| 6 | 444.966 | 435.773 | 447.013 | 451.900 | 452.816 | 453.105 | 4.964 | 13,807.80 | 1.031x |
| 7 | 529.372 | 524.656 | 529.060 | 532.770 | 534.920 | 535.600 | 2.489 | 13,540.58 | 1.011x |
| 8 | 597.634 | 577.182 | 594.921 | 614.551 | 616.735 | 617.588 | 12.926 | 13,707.38 | 1.024x |

## 5. 分析

最佳吞吐出现在 batch=4，为 14,081.75 tok/s；相对 batch=1 的 scaling 为 1.052x。
最大 batch=8 的吞吐为 13,707.38 tok/s，与最佳 batch 相比为 0.973x。
本 case 是 prefill-direct eager 路径，计时包含 engine forward 和采样，不包含 tokenizer 与权重加载。
本报告是完整模型口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=1`），包含 attention 与 MLP/FFN。

