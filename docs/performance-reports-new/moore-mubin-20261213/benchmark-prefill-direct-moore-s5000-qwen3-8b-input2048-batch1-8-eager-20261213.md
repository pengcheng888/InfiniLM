# Prefill-Direct 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-13 23:04:39 - 2026-12-13 23:07:56 |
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
| Input length | 2048 |
| Batch range | 1..8 |
| Max batched tokens | 18432 |
| Warmup / repeats | 3 / 30 |
| FFN | 完整模型，`INFINILM_USE_MLP=1` |
| 执行模式 | eager |
| Workspace | 1944 MiB |
| 权重加载 | 11.521 s |
| 单 case wall time | 197.326 s |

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
  --benchmark-output benchmark-prefill-direct-moore-s5000-qwen3-8b-input2048-batch1-8-eager-20261213.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 2 | 8 |
| avg ms | 147.995 | 291.944 | 1256.498 |
| p99 ms | 151.857 | 301.981 | 1278.835 |
| throughput tok/s | 13,838.29 | 14,030.07 | 13,039.42 |
| scaling vs batch=1 | 1.000x | 1.014x | 0.942x |

## 4. 全部 batch 汇总

| Batch | avg ms | min ms | p50 ms | p95 ms | p99 ms | max ms | std ms | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 147.995 | 144.099 | 148.344 | 151.377 | 151.857 | 151.995 | 2.014 | 13,838.29 | 1.000x |
| 2 | 291.944 | 287.477 | 288.451 | 301.661 | 301.981 | 302.049 | 5.162 | 14,030.07 | 1.014x |
| 3 | 451.931 | 438.922 | 451.450 | 460.184 | 461.789 | 462.415 | 5.529 | 13,595.01 | 0.982x |
| 4 | 621.526 | 579.864 | 625.756 | 629.478 | 632.249 | 633.340 | 11.971 | 13,180.47 | 0.952x |
| 5 | 771.494 | 767.232 | 770.536 | 775.302 | 777.045 | 777.435 | 2.439 | 13,272.94 | 0.959x |
| 6 | 918.505 | 876.159 | 922.834 | 931.455 | 933.624 | 933.828 | 12.748 | 13,378.26 | 0.967x |
| 7 | 1091.403 | 1074.796 | 1091.352 | 1102.485 | 1104.051 | 1104.069 | 6.720 | 13,135.38 | 0.949x |
| 8 | 1256.498 | 1241.226 | 1254.026 | 1275.025 | 1278.835 | 1280.220 | 11.033 | 13,039.42 | 0.942x |

## 5. 分析

最佳吞吐出现在 batch=2，为 14,030.07 tok/s；相对 batch=1 的 scaling 为 1.014x。
最大 batch=8 的吞吐为 13,039.42 tok/s，与最佳 batch 相比为 0.929x。
本 case 是 prefill-direct eager 路径，计时包含 engine forward 和采样，不包含 tokenizer 与权重加载。
本报告是完整模型口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=1`），包含 attention 与 MLP/FFN。

