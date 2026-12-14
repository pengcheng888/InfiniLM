# Prefill-Direct 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-13 23:01:41 - 2026-12-13 23:02:39 |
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
| Batch range | 1..8 |
| Max batched tokens | 18432 |
| Warmup / repeats | 3 / 30 |
| FFN | 完整模型，`INFINILM_USE_MLP=1` |
| 执行模式 | eager |
| Workspace | 1944 MiB |
| 权重加载 | 11.763 s |
| 单 case wall time | 58.690 s |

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
  --input-len 512 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-moore-s5000-qwen3-8b-input512-batch1-8-eager-20261213.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 8 | 8 |
| avg ms | 40.324 | 290.536 | 290.536 |
| p99 ms | 40.884 | 296.608 | 296.608 |
| throughput tok/s | 12,697.07 | 14,098.06 | 14,098.06 |
| scaling vs batch=1 | 1.000x | 1.110x | 1.110x |

## 4. 全部 batch 汇总

| Batch | avg ms | min ms | p50 ms | p95 ms | p99 ms | max ms | std ms | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40.324 | 39.755 | 40.271 | 40.851 | 40.884 | 40.896 | 0.342 | 12,697.07 | 1.000x |
| 2 | 74.819 | 73.491 | 74.426 | 76.853 | 76.900 | 76.906 | 1.108 | 13,686.45 | 1.078x |
| 3 | 111.897 | 111.013 | 111.912 | 112.366 | 112.730 | 112.873 | 0.358 | 13,726.88 | 1.081x |
| 4 | 146.106 | 140.213 | 146.605 | 148.668 | 149.674 | 150.045 | 2.208 | 14,017.18 | 1.104x |
| 5 | 185.776 | 181.169 | 186.118 | 189.039 | 189.663 | 189.881 | 2.237 | 13,780.03 | 1.085x |
| 6 | 222.351 | 219.391 | 221.191 | 226.340 | 226.962 | 227.128 | 2.245 | 13,816.02 | 1.088x |
| 7 | 257.233 | 249.707 | 256.927 | 264.443 | 264.545 | 264.557 | 4.061 | 13,932.88 | 1.097x |
| 8 | 290.536 | 287.454 | 288.433 | 296.414 | 296.608 | 296.653 | 3.180 | 14,098.06 | 1.110x |

## 5. 分析

最佳吞吐出现在 batch=8，为 14,098.06 tok/s；相对 batch=1 的 scaling 为 1.110x。
最大 batch=8 的吞吐为 14,098.06 tok/s，与最佳 batch 相比为 1.000x。
本 case 是 prefill-direct eager 路径，计时包含 engine forward 和采样，不包含 tokenizer 与权重加载。
本报告是完整模型口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=1`），包含 attention 与 MLP/FFN。

