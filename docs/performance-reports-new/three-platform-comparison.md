# Qwen3-8B TP1 full-model three-platform comparison

## 结论

本报告横向对比 Moore S5000、MetaX C550 和 NVIDIA A100 上 Qwen3-8B TP1
full-model（`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=1`，attention 与
MLP/FFN 均执行）的 `prefill-direct` 与 `decode-direct` 性能。三平台的
InfiniLM 均为 `8689457`。

整体结论：

- NVIDIA A100 在全部 8 个 input/模式组合中峰值吞吐均为第一。
- Moore S5000 prefill 峰值反超 MetaX C550：单 input 为 `1.029x ~ 1.078x`，
  几何平均 `1.047x`。Moore 的 `mha_varlen_mubin_` 无前缀 prefill fast path
  是主要贡献，但缺少关闭 MUBIN 的 full-model 对照运行。
- decode 排名为 A100 > MetaX > Moore：Moore 为 A100 的 `0.494x`（几何平均），
  MetaX 为 A100 的 `0.758x`。
- 三平台 prefill 峰值吞吐对 input 长度均不敏感（Moore `13.4k ~ 14.1k`、
  MetaX `12.4k ~ 13.7k`、A100 `14.9k ~ 15.9k` tok/s），说明 full-model
  prefill 由 MLP 计算主导，attention 的长度依赖被摊薄。

| 平台 | Prefill 峰值范围 tok/s | Decode 峰值范围 tok/s | Prefill geo / A100 | Decode geo / A100 |
| --- | ---: | ---: | ---: | ---: |
| NVIDIA A100 | 14,937.08 ~ 15,943.89 | 1,759.16 ~ 7,111.27 | 1.000x | 1.000x |
| Moore S5000 | 13,353.79 ~ 14,098.06 | 891.31 ~ 3,720.95 | 0.891x | 0.494x |
| MetaX C550 | 12,382.56 ~ 13,695.60 | 1,397.14 ~ 5,403.36 | 0.850x | 0.758x |

`geo / A100` 为 4 个 input 的峰值吞吐几何平均后，再除以 A100 的同几何平均。

## 数据来源

| 平台 | 日期 | 报告 |
| --- | --- | --- |
| Moore S5000 | 2026-12-13 ~ 2026-12-14 | [moore-mubin-20261213/README.md](moore-mubin-20261213/README.md) |
| MetaX C550 | 2026-12-14 | [metax-c500-tp1/README.md](metax-c500-tp1/README.md) |
| NVIDIA A100 | 2026-12-14 | [nvidia-a100-tp1-20261214/README.md](nvidia-a100-tp1-20261214/README.md) |

## 测试口径

共同口径：

- 模型：Qwen3-8B
- TP：1
- full-model：attention 与 MLP/FFN 均执行（Moore/MetaX 显式设置
  `INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=1`，A100 依赖默认值）
- Attention backend：flash-attn
- KV cache：paged，block size 256
- Warmup / 正式 repeat：3 / 30
- prefill-direct：eager
- decode-direct：graph，每个 repeat 4 个 step，`Avg Step ms` 为 repeat 总时长除以 4
- direct 计时包含 engine forward 和采样，不包含 tokenizer 与权重加载
- input 1024 使用 `max_num_batched_tokens=9216`，其余 input 使用 `18432`
- 每个 case 重新加载权重，加载时间不计入统计

差异与限制：

- 三平台 InfiniCore 提交不同（Moore `e6687bf`、MetaX `a4574b5`、A100
  `14bf769`），因此这不是纯硬件对比。
- Moore 的无前缀 prefill 走 `mha_varlen_mubin_`（连续 K/V）fast path，为
  Moore 专属优化；其余平台的 prefill 与全部平台的 decode 均走 paged
  FmhaFwd 路径。
- decode input 1024 的 batch 覆盖：A100 为 `1..256`，Moore / MetaX 为
  `1..192`；MetaX 的最优 batch 恰为覆盖上限 192，其真实最优可能更高。本
  报告比较的是各平台自身覆盖范围内的实测峰值。
- A100 数据相对其更早基线（`docs/performance-reports/nvidia-a100-tp1`）
  prefill 平均提速约 `1.25x`，已包含依赖更新收益。
- 各平台使用各自专用物理卡，测试前做空闲检查，测试期间每 10 秒采样
  GPU 监控；型号与驱动见平台摘要。

## Prefill 峰值吞吐

单位 `tok/s`，括号内为最优 batch。

| Input | Moore S5000 | MetaX C550 | NVIDIA A100 |
| ---: | ---: | ---: | ---: |
| 512 | 14,098.06 (b8) | 13,695.60 (b7) | 15,943.89 (b8) |
| 1024 | 14,081.75 (b4) | 13,691.31 (b7) | 15,880.63 (b8) |
| 2048 | 14,030.07 (b2) | 13,312.87 (b8) | 15,639.23 (b8) |
| 4096 | 13,353.79 (b1) | 12,382.56 (b4) | 14,937.08 (b4) |

### Prefill 相对 A100

| Input | Moore / A100 | MetaX / A100 | Moore / MetaX |
| ---: | ---: | ---: | ---: |
| 512 | 0.884x | 0.859x | 1.029x |
| 1024 | 0.887x | 0.862x | 1.029x |
| 2048 | 0.897x | 0.851x | 1.054x |
| 4096 | 0.894x | 0.829x | 1.078x |
| Geomean | 0.891x | 0.850x | 1.047x |

Prefill 排名在全部 input 上一致：A100 > Moore > MetaX。

## Decode 峰值吞吐

单位 `tok/s`，括号内为最优 batch。

| Input | Moore S5000 | MetaX C550 | NVIDIA A100 |
| ---: | ---: | ---: | ---: |
| 512 | 3,720.95 (b250) | 5,403.36 (b256) | 7,111.27 (b256) |
| 1024 | 2,560.97 (b188) | 3,872.99 (b192) | 5,451.94 (b256) |
| 2048 | 1,627.26 (b126) | 2,619.06 (b104) | 3,404.44 (b128) |
| 4096 | 891.31 (b63) | 1,397.14 (b64) | 1,759.16 (b64) |

### Decode 相对 A100

| Input | Moore / A100 | MetaX / A100 | Moore / MetaX |
| ---: | ---: | ---: | ---: |
| 512 | 0.523x | 0.760x | 0.689x |
| 1024 | 0.470x | 0.710x | 0.661x |
| 2048 | 0.478x | 0.769x | 0.621x |
| 4096 | 0.507x | 0.794x | 0.638x |
| Geomean | 0.494x | 0.758x | 0.652x |

Decode 排名在全部 input 上一致：A100 > MetaX > Moore。

## Batch 1 延迟

### Prefill-direct Avg ms

| Input | Moore S5000 | MetaX C550 | NVIDIA A100 |
| ---: | ---: | ---: | ---: |
| 512 | 40.324 | 52.985 | 41.303 |
| 1024 | 76.484 | 88.660 | 80.302 |
| 2048 | 147.995 | 167.068 | 144.645 |
| 4096 | 306.729 | 346.374 | 284.944 |

batch=1 时 Moore 在 512 / 1024 上延迟最低，A100 在 2048 / 4096 上最低。

### Decode-direct Avg Step ms

| Input | Moore S5000 | MetaX C550 | NVIDIA A100 |
| ---: | ---: | ---: | ---: |
| 512 | 14.462 | 13.173 | 11.778 |
| 1024 | 15.277 | 13.271 | 12.162 |
| 2048 | 16.580 | 13.306 | 12.949 |
| 4096 | 19.306 | 13.558 | 14.515 |

## 平台摘要

| 平台 | InfiniLM | InfiniCore | Torch / runtime | 驱动 | GPU |
| --- | --- | --- | --- | --- | --- |
| NVIDIA A100 | `8689457` | `14bf769` | Torch 2.13.0 + CUDA 13.0，FlashAttention 2.8.3 | 535.161.08 | A100-SXM4-80GB |
| Moore S5000 | `8689457` | `e6687bf`（含 `mha_varlen_mubin_`） | Torch 2.7.1 + mate 0.2.8.post2 | 3.3.6-server | MTT S5000 80 GiB，物理 GPU 0 |
| MetaX C550 | `8689457` | `a4574b5` | Torch 2.4.0 + MACA 3.2.1.10，flash-attn 2.6.3 | 3.3.12 | C550 64 GiB，物理 GPU 5 |

## 观察

1. A100 prefill 峰值约为 Moore 的 `1.12x`、MetaX 的 `1.18x`；decode 优势更
   大，约为 Moore 的 `2.0x`、MetaX 的 `1.3x`。
2. Moore prefill 峰值反超 MetaX（`1.029x ~ 1.078x`）与 `mha_varlen_mubin_`
   无前缀 prefill fast path 直接相关；该路径只作用于 attention operator，
   且缺少 full-model 关闭 MUBIN 的对照，模型级净收益无法从现有数据严格
   分离。
3. batch=1 时 Moore prefill 延迟在 512/1024 上低于 A100（40.324ms vs
   41.303ms、76.484ms vs 80.302ms），但峰值仍落后：input 512 上 Moore 从
   b1 到 b8 仅提升 `1.11x`，A100 提升 `1.29x`。Moore 的 prefill batch
   扩展性是峰值差距的直接原因（2048/4096 的最优 batch 分别只有 2/1）。
4. full-model 下三平台 prefill 峰值对 input 长度均不敏感，MLP 计算主导；
   decode 吞吐随 input 长度上升明显衰减（KV cache 读写量增长）。
5. decode batch=1 延迟：A100 `11.8 ~ 14.5 ms`、MetaX `13.2 ~ 13.6 ms`、
   Moore `14.5 ~ 19.3 ms`。MetaX 的 decode 单步延迟对 input 长度几乎不
   敏感，衰减最小；Moore 衰减最明显。
6. 与 skip-FFN 口径（[../performance-reports-tp1-skip-ffn/four-platform-comparison.md](../performance-reports-tp1-skip-ffn/four-platform-comparison.md)）
   相比，平台相对位置发生变化：skip-FFN 下 Moore prefill 约为 MetaX 的
   `0.78x ~ 0.89x`，full-model 下反超为 `1.03x ~ 1.08x`。两种口径的软件
   版本与计算范围不同，不可直接混用。

## 复现

本报告不引入新的 benchmark。各平台复现方式见对应目录：

- [Moore S5000](moore-mubin-20261213/README.md)
- [MetaX C550](metax-c500-tp1/README.md)
- [NVIDIA A100](nvidia-a100-tp1-20261214/README.md)
