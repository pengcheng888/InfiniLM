# Qwen3-8B TP1 skip-FFN four-platform comparison

## 结论

本报告横向对比 Hygon BW1000、MetaX C550、Moore S5000 和 NVIDIA
A100 上 Qwen3-8B TP1 `skip_ffn=true` 的 `prefill-direct` 与
`decode-direct` 性能。

整体结论：

- NVIDIA A100 在全部 8 个 input/模式组合中均为第一。
- MetaX C550 稳定第二：prefill 峰值吞吐约为 A100 的 `0.783x`，decode 约为 `0.754x`。
- Moore S5000 与 Hygon BW1000 在 A100 的 `0.41x ~ 0.64x` 区间内。Moore 的 prefill 综合略高于 Hygon，decode 两者接近。
- Moore 的 RoPE warp-per-row 优化使 prefill 相对自身旧基线提升 `1.135x ~ 1.177x`，但 decode 基本持平；因此 Moore 的跨平台 decode 排名没有明显改变。

| 平台 | Prefill 峰值范围 tok/s | Decode 峰值范围 tok/s | Prefill geo / A100 | Decode geo / A100 |
| --- | ---: | ---: | ---: | ---: |
| NVIDIA A100 | 43,669.61 ~ 53,915.00 | 2,277.12 ~ 11,600.56 | 1.000x | 1.000x |
| MetaX C550 | 32,324.08 ~ 43,318.05 | 1,736.09 ~ 8,775.47 | 0.783x | 0.754x |
| Moore S5000 | 28,842.87 ~ 34,834.88 | 992.45 ~ 4,795.67 | 0.641x | 0.418x |
| Hygon BW1000 | 21,765.72 ~ 39,544.70 | 939.67 ~ 5,082.56 | 0.617x | 0.413x |

`geo / A100` 是 4 个 input 的峰值吞吐几何平均后，再除以 A100 的同
几何平均值。

## 数据来源

| 平台 | 日期 | 报告 |
| --- | --- | --- |
| NVIDIA A100 | 2026-12-08 | [nvidia-a100/README.md](nvidia-a100/README.md) |
| MetaX C550 | 2026-12-05 | [metax-c500/README.md](metax-c500/README.md) |
| Moore S5000 | 2026-12-08 | [moore-rope-e6687bf-20261208/README.md](moore-rope-e6687bf-20261208/README.md) |
| Hygon BW1000 | 2026-12-06 | [hygon-bw1000/README.md](hygon-bw1000/README.md) |

## 测试口径

共同口径：

- 模型：Qwen3-8B
- TP：1
- `skip_ffn=true`
- Attention：flash-attn
- KV cache：paged，block size 256
- Warmup / 正式 repeat：3 / 30
- prefill-direct：eager
- decode-direct：graph，每个 repeat 4 个 step，`Avg Step ms` 已除以 4
- direct 计时包含 engine forward 和采样，不包含 tokenizer 与权重加载
- input 1024 使用 `max_num_batched_tokens=9216`，其余 input 使用 `18432`

差异与限制：

- 四个平台的 InfiniLM、InfiniCore、Torch、FlashAttention 与驱动版本并不完全一致，因此这不是纯硬件对比。
- Moore 使用 InfiniCore `e6687bf`，包含 warp-only RoPE 优化；其他平台不是同一 InfiniCore 提交。
- NVIDIA decode input 1024 的 batch 覆盖为 `1..256`，Hygon/MetaX/Moore 为 `1..192`；本报告比较的是各自实测峰值，因此仍可比，但 batch 覆盖范围并非完全一致。
- Moore 测试开始时目标 GPU 有 `107 MiB` 外部上下文，但计算利用率为 0%；NVIDIA 的 2048/4096 decode 曾受干扰后完整重跑；Hygon 与 MetaX 目标卡无外部计算进程。

## Prefill 峰值吞吐

单位为 `tok/s`，括号内为最优 batch。

| Input | Hygon BW1000 | MetaX C550 | Moore S5000 | NVIDIA A100 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 39,544.70 (b5) | 43,318.05 (b6) | 34,834.88 (b7) | 53,492.81 (b8) |
| 1024 | 35,941.84 (b5) | 43,166.35 (b8) | 33,666.37 (b5) | 53,915.00 (b5) |
| 2048 | 29,805.81 (b5) | 39,658.81 (b8) | 31,904.55 (b1) | 50,638.68 (b8) |
| 4096 | 21,765.72 (b4) | 32,324.08 (b4) | 28,842.87 (b1) | 43,669.61 (b4) |

### Prefill 相对 A100

| Input | Hygon / A100 | MetaX / A100 | Moore / A100 |
| ---: | ---: | ---: | ---: |
| 512 | 0.739x | 0.810x | 0.651x |
| 1024 | 0.667x | 0.800x | 0.625x |
| 2048 | 0.589x | 0.783x | 0.630x |
| 4096 | 0.499x | 0.740x | 0.660x |
| Geomean | 0.617x | 0.783x | 0.641x |

Prefill 排名：

| Input | 排名 |
| ---: | --- |
| 512 | A100 > MetaX > Hygon > Moore |
| 1024 | A100 > MetaX > Hygon > Moore |
| 2048 | A100 > MetaX > Moore > Hygon |
| 4096 | A100 > MetaX > Moore > Hygon |

## Decode 峰值吞吐

单位为 `tok/s`，括号内为最优 batch。

| Input | Hygon BW1000 | MetaX C550 | Moore S5000 | NVIDIA A100 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 5,082.56 (b255) | 8,775.47 (b253) | 4,795.67 (b256) | 11,600.56 (b256) |
| 1024 | 3,135.99 (b190) | 5,793.70 (b192) | 3,155.89 (b189) | 7,825.29 (b256) |
| 2048 | 1,792.55 (b120) | 3,380.68 (b100) | 1,877.16 (b126) | 4,458.69 (b128) |
| 4096 | 939.67 (b60) | 1,736.09 (b64) | 992.45 (b62) | 2,277.12 (b54) |

### Decode 相对 A100

| Input | Hygon / A100 | MetaX / A100 | Moore / A100 |
| ---: | ---: | ---: | ---: |
| 512 | 0.438x | 0.756x | 0.413x |
| 1024 | 0.401x | 0.740x | 0.403x |
| 2048 | 0.402x | 0.758x | 0.421x |
| 4096 | 0.413x | 0.762x | 0.436x |
| Geomean | 0.413x | 0.754x | 0.418x |

Decode 排名：

| Input | 排名 |
| ---: | --- |
| 512 | A100 > MetaX > Hygon > Moore |
| 1024 | A100 > MetaX > Moore > Hygon |
| 2048 | A100 > MetaX > Moore > Hygon |
| 4096 | A100 > MetaX > Moore > Hygon |

## Batch 1 延迟

### Prefill-direct Avg ms

| Input | Hygon BW1000 | MetaX C550 | Moore S5000 | NVIDIA A100 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 21.220 | 17.824 | 17.942 | 12.980 |
| 1024 | 36.242 | 28.768 | 32.348 | 24.394 |
| 2048 | 78.634 | 58.026 | 64.191 | 46.621 |
| 4096 | 197.499 | 135.027 | 142.011 | 99.410 |

### Decode-direct Avg Step ms

| Input | Hygon BW1000 | MetaX C550 | Moore S5000 | NVIDIA A100 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 7.430 | 5.708 | 6.298 | 4.926 |
| 1024 | 9.059 | 5.739 | 7.140 | 5.264 |
| 2048 | 12.227 | 5.873 | 8.447 | 6.116 |
| 4096 | 18.644 | 6.075 | 11.383 | 7.640 |

## 平台摘要

| 平台 | InfiniLM | InfiniCore | Torch / runtime | 主要观察 |
| --- | --- | --- | --- | --- |
| NVIDIA A100 | `2795cf9` | `14bf769` | Torch 2.13.0 + CUDA 13.0 | 全部组合第一；prefill 峰值最高约 `53.9k tok/s`，decode 峰值最高约 `11.6k tok/s`。 |
| MetaX C550 | `8bda279` | `a4574b5` | Torch 2.4.0 + MACA 3.2.1.10 | 稳定第二；prefill 与 decode 均约为 A100 的 `0.75x ~ 0.78x`。 |
| Moore S5000 | `de82d8f` | `e6687bf` | Torch 2.7.1 + mate 0.2.8.post2 | warp-only RoPE 优化对 prefill 有效；2048/4096 prefill 和 decode 1024/2048/4096 略高于 Hygon。 |
| Hygon BW1000 | `2795cf9` | `14bf769` | Torch 2.9.0 + DTK 26.04-rc4 | 512/1024 prefill 高于 Moore，但 2048/4096 衰减更明显；decode 与 Moore 接近。 |

## 观察

1. A100 与 MetaX 的差距比其他平台更接近：MetaX 在 prefill 和 decode 的几何平均分别约为 A100 的 `0.783x` 与 `0.754x`。
2. Moore 与 Hygon 的整体差距较小。Moore 在长 input prefill 和大部分 decode 场景略优；Hygon 在 512/1024 prefill 与 512 decode 略优。
3. Moore 的 2048/4096 prefill 最优 batch 为 1，说明当前 batch 扩展性受限；Hygon/MetaX/A100 的长 input 最优 batch 更高。
4. Moore 的 RoPE 优化显著改善了自身 prefill，但仍未改变其与 A100/MetaX 的绝对差距。
5. decode 中 Moore 与 Hygon 都约在 A100 的 `0.41x ~ 0.42x`，说明 decode-direct 的主要瓶颈大概率不在 RoPE 单点，而与 graph replay、固定开销和算子调度相关。

## 复现

本报告不引入新的 benchmark。各平台复现方式见对应目录：

- [NVIDIA A100](nvidia-a100/README.md)
- [MetaX C550](metax-c500/README.md)
- [Moore S5000](moore-rope-e6687bf-20261208/README.md)
- [Hygon BW1000](hygon-bw1000/README.md)
