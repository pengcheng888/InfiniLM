# Prefill-Direct 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-15 08:48:43 - 2026-12-15 08:49:33 |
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
| Batch range | 1..8 |
| Max batched tokens | 9216 |
| Warmup / repeats | 3 / 30 |
| FFN | skip-FFN（`INFINILM_USE_MLP=false`） |
| 执行模式 | eager |
| Workspace | 972 MiB |
| 权重加载 | 11.676 s |
| 单 case wall time | 50.661 s |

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
  --benchmark-output benchmark-prefill-direct-moore-s5000-qwen3-8b-input1024-batch1-8-eager-20261214.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 2 | 8 |
| avg ms | 31.594 | 59.006 | 248.439 |
| p99 ms | 31.639 | 59.225 | 253.149 |
| throughput tok/s | 32,411.62 | 34,708.14 | 32,973.90 |
| scaling vs batch=1 | 1.000x | 1.071x | 1.017x |

## 4. 全部 batch 汇总

| Batch | avg ms | min ms | p50 ms | p95 ms | p99 ms | max ms | std ms | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 31.594 | 31.547 | 31.599 | 31.638 | 31.639 | 31.640 | 0.028 | 32,411.62 | 1.000x |
| 2 | 59.006 | 58.832 | 59.025 | 59.191 | 59.225 | 59.229 | 0.105 | 34,708.14 | 1.071x |
| 3 | 90.317 | 89.829 | 90.221 | 91.045 | 91.286 | 91.293 | 0.348 | 34,013.63 | 1.049x |
| 4 | 119.668 | 118.491 | 119.264 | 121.469 | 121.642 | 121.711 | 0.923 | 34,228.08 | 1.056x |
| 5 | 147.973 | 147.595 | 147.987 | 148.278 | 148.470 | 148.532 | 0.213 | 34,601.00 | 1.068x |
| 6 | 179.913 | 177.829 | 179.911 | 181.701 | 182.628 | 182.764 | 0.972 | 34,149.75 | 1.054x |
| 7 | 213.562 | 209.258 | 212.797 | 217.811 | 218.262 | 218.387 | 2.966 | 33,564.06 | 1.036x |
| 8 | 248.439 | 242.002 | 249.309 | 251.244 | 253.149 | 253.875 | 2.657 | 32,973.90 | 1.017x |

## 5. 分析

最佳吞吐出现在 batch=2，为 34,708.14 tok/s；相对 batch=1 的 scaling 为 1.071x。
最大 batch=8 的吞吐为 32,973.90 tok/s，与最佳 batch 相比为 0.950x。
本 case 是 prefill-direct eager 路径，计时包含 engine forward 和采样，不包含 tokenizer 与权重加载。
本报告是 skip-FFN 口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`，跳过 post-attention RMSNorm 和 MLP），用于与 2026-12-08 无 MUBIN 基线对照，不能代表完整模型语义或端到端生成性能。

