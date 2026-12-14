# Prefill-Direct 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-13 23:08:04 - 2026-12-13 23:10:03 |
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
| Input length | 4096 |
| Batch range | 1..4 |
| Max batched tokens | 18432 |
| Warmup / repeats | 3 / 30 |
| FFN | 完整模型，`INFINILM_USE_MLP=1` |
| 执行模式 | eager |
| Workspace | 1944 MiB |
| 权重加载 | 10.751 s |
| 单 case wall time | 119.125 s |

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
  --batch-size 1,2,3,4 \
  --input-len 4096 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-moore-s5000-qwen3-8b-input4096-batch1-4-eager-20261213.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 1 | 4 |
| avg ms | 306.729 | 306.729 | 1296.547 |
| p99 ms | 317.791 | 317.791 | 1300.750 |
| throughput tok/s | 13,353.79 | 13,353.79 | 12,636.64 |
| scaling vs batch=1 | 1.000x | 1.000x | 0.946x |

## 4. 全部 batch 汇总

| Batch | avg ms | min ms | p50 ms | p95 ms | p99 ms | max ms | std ms | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 306.729 | 288.235 | 308.606 | 317.709 | 317.791 | 317.814 | 9.358 | 13,353.79 | 1.000x |
| 2 | 644.369 | 634.133 | 643.570 | 655.683 | 655.997 | 656.040 | 6.382 | 12,713.22 | 0.952x |
| 3 | 953.038 | 944.013 | 953.636 | 957.521 | 958.968 | 959.549 | 3.641 | 12,893.51 | 0.966x |
| 4 | 1296.547 | 1288.933 | 1296.393 | 1300.441 | 1300.750 | 1300.769 | 3.035 | 12,636.64 | 0.946x |

## 5. 分析

最佳吞吐出现在 batch=1，为 13,353.79 tok/s；相对 batch=1 的 scaling 为 1.000x。
最大 batch=4 的吞吐为 12,636.64 tok/s，与最佳 batch 相比为 0.946x。
本 case 是 prefill-direct eager 路径，计时包含 engine forward 和采样，不包含 tokenizer 与权重加载。
本报告是完整模型口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=1`），包含 attention 与 MLP/FFN。

