# Prefill-Direct 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-15 08:48:04 - 2026-12-15 08:48:35 |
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
| Batch range | 1..8 |
| Max batched tokens | 18432 |
| Warmup / repeats | 3 / 30 |
| FFN | skip-FFN（`INFINILM_USE_MLP=false`） |
| 执行模式 | eager |
| Workspace | 1944 MiB |
| 权重加载 | 11.734 s |
| 单 case wall time | 31.917 s |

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
  --benchmark-output benchmark-prefill-direct-moore-s5000-qwen3-8b-input512-batch1-8-eager-20261214.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 7 | 8 |
| avg ms | 17.429 | 100.126 | 117.125 |
| p99 ms | 17.527 | 101.806 | 117.896 |
| throughput tok/s | 29,376.54 | 35,794.84 | 34,971.29 |
| scaling vs batch=1 | 1.000x | 1.218x | 1.190x |

## 4. 全部 batch 汇总

| Batch | avg ms | min ms | p50 ms | p95 ms | p99 ms | max ms | std ms | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.429 | 17.298 | 17.423 | 17.520 | 17.527 | 17.529 | 0.059 | 29,376.54 | 1.000x |
| 2 | 30.138 | 30.084 | 30.106 | 30.135 | 30.781 | 31.041 | 0.168 | 33,977.46 | 1.157x |
| 3 | 44.983 | 44.948 | 44.972 | 45.052 | 45.080 | 45.083 | 0.032 | 34,146.12 | 1.162x |
| 4 | 57.766 | 57.607 | 57.718 | 57.982 | 58.143 | 58.193 | 0.128 | 35,453.28 | 1.207x |
| 5 | 72.552 | 72.232 | 72.487 | 73.073 | 73.384 | 73.466 | 0.289 | 35,285.23 | 1.201x |
| 6 | 88.211 | 87.835 | 88.117 | 88.753 | 88.912 | 88.973 | 0.311 | 34,825.55 | 1.185x |
| 7 | 100.126 | 99.214 | 100.232 | 100.761 | 101.806 | 102.207 | 0.616 | 35,794.84 | 1.218x |
| 8 | 117.125 | 116.369 | 117.070 | 117.848 | 117.896 | 117.900 | 0.379 | 34,971.29 | 1.190x |

## 5. 分析

最佳吞吐出现在 batch=7，为 35,794.84 tok/s；相对 batch=1 的 scaling 为 1.218x。
最大 batch=8 的吞吐为 34,971.29 tok/s，与最佳 batch 相比为 0.977x。
本 case 是 prefill-direct eager 路径，计时包含 engine forward 和采样，不包含 tokenizer 与权重加载。
本报告是 skip-FFN 口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`，跳过 post-attention RMSNorm 和 MLP），用于与 2026-12-08 无 MUBIN 基线对照，不能代表完整模型语义或端到端生成性能。

