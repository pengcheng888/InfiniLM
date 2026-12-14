# Decode-Direct Graph 性能报告

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 时间 | 2026-12-14 00:09:23 - 2026-12-14 00:16:08 |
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
| Batch range | 1..64 |
| Max batched tokens | 18432 |
| Warmup / repeats | 3 / 30 |
| FFN | 完整模型，`INFINILM_USE_MLP=1` |
| 执行模式 | graph |
| Workspace | 1944 MiB |
| 权重加载 | 19.181 s |
| 单 case wall time | 405.250 s |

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
  --batch-size "$(seq -s, 1 64)" \
  --input-len 4096 \
  --output-len 1 \
  --max-num-batched-tokens 18432 \
  --benchmark-mode decode-direct \
  --benchmark-repeats 30 \
  --benchmark-output benchmark-decode-direct-moore-s5000-qwen3-8b-input4096-batch1-64-graph-20261213.jsonl \
  --enable-paged-attn \
  --attn flash-attn \
  --enable-graph \
  --warmup
```

## 3. 核心结果

| 指标 | batch=1 | 最佳 batch | 最大 batch |
|---|---:|---:|---:|
| Batch | 1 | 63 | 64 |
| avg ms | 19.306 | 70.682 | 75.845 |
| p99 ms | 19.322 | 70.945 | 76.200 |
| throughput tok/s | 51.80 | 891.31 | 843.83 |
| scaling vs batch=1 | 1.000x | 17.208x | 16.291x |

## 4. 代表性 batch 汇总

完整 1..64 结果见 `summary.csv`。

| Batch | avg ms/step | min ms/step | p50 ms/step | p95 ms/step | p99 ms/step | std ms/step | tok/s | scaling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19.306 | 19.286 | 19.307 | 19.319 | 19.322 | 0.008 | 51.80 | 1.000x |
| 2 | 19.388 | 19.360 | 19.375 | 19.396 | 19.673 | 0.074 | 103.16 | 1.992x |
| 4 | 19.838 | 19.822 | 19.836 | 19.852 | 19.862 | 0.009 | 201.64 | 3.893x |
| 8 | 26.249 | 26.233 | 26.247 | 26.266 | 26.273 | 0.009 | 304.77 | 5.884x |
| 16 | 32.643 | 32.615 | 32.633 | 32.661 | 32.856 | 0.055 | 490.15 | 9.463x |
| 32 | 45.072 | 45.051 | 45.072 | 45.090 | 45.100 | 0.011 | 709.98 | 13.707x |
| 63 | 70.682 | 70.614 | 70.665 | 70.813 | 70.945 | 0.075 | 891.31 | 17.208x |
| 64 | 75.845 | 75.786 | 75.828 | 75.860 | 76.200 | 0.093 | 843.83 | 16.291x |

### 4.1 分段平均

| Batch 区间 | avg ms/step | 平均 tok/s |
|---:|---:|---:|
| 1-8 | 20.741 | 211.49 |
| 9-16 | 28.029 | 444.02 |
| 17-24 | 35.072 | 583.82 |
| 25-32 | 41.956 | 679.23 |
| 33-40 | 48.860 | 747.27 |
| 41-48 | 55.941 | 795.70 |
| 49-56 | 63.096 | 832.18 |
| 57-64 | 70.974 | 852.42 |

### 4.2 最佳 batch 的 4 个 decode step

| Step | past KV | avg ms | p50 ms | p99 ms | std ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 4096 | 70.665 | 70.658 | 70.944 | 0.077 |
| 1 | 4097 | 70.717 | 70.675 | 71.722 | 0.263 |
| 2 | 4098 | 70.661 | 70.671 | 70.741 | 0.040 |
| 3 | 4099 | 70.687 | 70.671 | 71.191 | 0.131 |

## 5. 分析

最佳吞吐出现在 batch=63，为 891.31 tok/s；相对 batch=1 的 scaling 为 17.208x。
最大 batch=64 的吞吐为 843.83 tok/s，与最佳 batch 相比为 0.947x。
decode-direct 的延迟指标按 repeat 总时长除以 4 个 decode step 归一化；吞吐使用 bench.py 输出的 token/s。
本报告是完整模型口径（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=1`），包含 attention 与 MLP/FFN。

