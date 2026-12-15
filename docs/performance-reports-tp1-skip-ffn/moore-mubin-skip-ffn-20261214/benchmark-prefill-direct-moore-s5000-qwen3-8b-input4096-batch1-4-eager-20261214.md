# Prefill-Direct 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-15 08:51:21 - 2026-12-15 08:52:22 |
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
| Batch range | 1..4 |
| Max batched tokens | 18432 |
| Warmup / repeats | 3 / 30 |
| FFN | skip-FFN（`INFINILM_USE_MLP=false`） |
| 执行模式 | eager |
| Workspace | 1944 MiB |
| 权重加载 | 11.882 s |
| 单 case wall time | 61.215 s |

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
  --benchmark-output benchmark-prefill-direct-moore-s5000-qwen3-8b-input4096-batch1-4-eager-20261214.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 1 | 4 |
| avg ms | 132.369 | 132.369 | 577.412 |
| p99 ms | 134.286 | 134.286 | 580.889 |
| throughput tok/s | 30,943.84 | 30,943.84 | 28,374.87 |
| scaling vs batch=1 | 1.000x | 1.000x | 0.917x |

## 4. 全部 batch 汇总

| Batch | avg ms | min ms | p50 ms | p95 ms | p99 ms | max ms | std ms | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 132.369 | 131.145 | 132.315 | 133.774 | 134.286 | 134.325 | 0.783 | 30,943.84 | 1.000x |
| 2 | 286.616 | 276.758 | 287.912 | 290.592 | 290.699 | 290.711 | 4.398 | 28,581.75 | 0.924x |
| 3 | 421.599 | 410.195 | 419.190 | 435.143 | 435.529 | 435.573 | 7.606 | 29,146.16 | 0.942x |
| 4 | 577.412 | 569.402 | 578.992 | 580.813 | 580.889 | 580.896 | 3.389 | 28,374.87 | 0.917x |

## 5. 分析

最佳吞吐出现在 batch=1，为 30,943.84 tok/s；相对 batch=1 的 scaling 为 1.000x。
最大 batch=4 的吞吐为 28,374.87 tok/s，与最佳 batch 相比为 0.917x。
本 case 是 prefill-direct eager 路径，计时包含 engine forward 和采样，不包含 tokenizer 与权重加载。
本报告是 skip-FFN 口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`，跳过 post-attention RMSNorm 和 MLP），用于与 2026-12-08 无 MUBIN 基线对照，不能代表完整模型语义或端到端生成性能。

