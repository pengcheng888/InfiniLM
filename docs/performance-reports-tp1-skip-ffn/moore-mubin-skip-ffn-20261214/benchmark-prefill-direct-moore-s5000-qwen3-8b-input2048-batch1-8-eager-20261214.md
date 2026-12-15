# Prefill-Direct 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-15 08:49:41 - 2026-12-15 08:51:13 |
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
| Batch range | 1..8 |
| Max batched tokens | 18432 |
| Warmup / repeats | 3 / 30 |
| FFN | skip-FFN（`INFINILM_USE_MLP=false`） |
| 执行模式 | eager |
| Workspace | 1944 MiB |
| 权重加载 | 12.596 s |
| 单 case wall time | 92.420 s |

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
  --input-len 2048 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode prefill-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-prefill-direct-moore-s5000-qwen3-8b-input2048-batch1-8-eager-20261214.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 1 | 8 |
| avg ms | 61.617 | 61.617 | 536.082 |
| p99 ms | 61.890 | 61.890 | 548.981 |
| throughput tok/s | 33,237.73 | 33,237.73 | 30,562.49 |
| scaling vs batch=1 | 1.000x | 1.000x | 0.920x |

## 4. 全部 batch 汇总

| Batch | avg ms | min ms | p50 ms | p95 ms | p99 ms | max ms | std ms | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61.617 | 61.432 | 61.573 | 61.854 | 61.890 | 61.902 | 0.147 | 33,237.73 | 1.000x |
| 2 | 123.809 | 122.521 | 123.585 | 125.699 | 125.816 | 125.817 | 0.965 | 33,083.30 | 0.995x |
| 3 | 187.749 | 185.124 | 187.790 | 189.013 | 189.778 | 190.053 | 0.992 | 32,724.46 | 0.985x |
| 4 | 252.770 | 249.597 | 251.374 | 259.024 | 260.841 | 261.224 | 3.209 | 32,408.94 | 0.975x |
| 5 | 322.236 | 316.576 | 322.179 | 327.160 | 329.172 | 329.915 | 3.451 | 31,777.98 | 0.956x |
| 6 | 389.708 | 385.260 | 389.047 | 394.688 | 395.614 | 395.981 | 2.759 | 31,531.31 | 0.949x |
| 7 | 457.780 | 449.205 | 458.097 | 463.118 | 465.166 | 465.853 | 4.219 | 31,316.34 | 0.942x |
| 8 | 536.082 | 526.622 | 534.271 | 547.819 | 548.981 | 549.233 | 6.754 | 30,562.49 | 0.920x |

## 5. 分析

最佳吞吐出现在 batch=1，为 33,237.73 tok/s；相对 batch=1 的 scaling 为 1.000x。
最大 batch=8 的吞吐为 30,562.49 tok/s，与最佳 batch 相比为 0.920x。
本 case 是 prefill-direct eager 路径，计时包含 engine forward 和采样，不包含 tokenizer 与权重加载。
本报告是 skip-FFN 口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`，跳过 post-attention RMSNorm 和 MLP），用于与 2026-12-08 无 MUBIN 基线对照，不能代表完整模型语义或端到端生成性能。

