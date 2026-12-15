# Qwen3-8B TP1 skip-FFN four-platform comparison

## 结论

本报告横向对比 Hygon BW1000、MetaX C550、Moore S5000 和 NVIDIA A100 上
Qwen3-8B TP1 `skip_ffn=true` 的 `prefill-direct` 与 `decode-direct` 性能。
共 5 组模型级数据：Hygon / MetaX / A100 各一组，Moore 为 `mha_varlen_mubin_`
前后两组；另附一组 Moore 专属的 operator 级 MUBIN 测试。

整体结论：

- NVIDIA A100 在全部 8 个 input/模式组合中均为第一。
- MetaX C550 稳定第二：prefill 峰值吞吐约为 A100 的 `0.783x`，decode 约为 `0.754x`。
- Moore S5000 与 Hygon BW1000 在 A100 的 `0.41x ~ 0.67x` 区间内。Moore 的 prefill 综合略高于 Hygon，decode 两者接近。
- Moore 的 RoPE warp-per-row 优化使 prefill 相对自身旧基线提升 `1.135x ~ 1.177x`，但 decode 基本持平。
- Moore 的 `mha_varlen_mubin_` fast path 使 skip-FFN prefill 峰值再提升 `1.028x ~ 1.073x`（同 batch 全量几何平均 `1.0373x`），随 input 变长收益增大；decode 持平（`1.0120x`，噪声级）。MUBIN 后 Moore prefill geo/A100 从 `0.641x` 升至 `0.669x`，跨平台排名不变。

| 平台 | Prefill 峰值范围 tok/s | Decode 峰值范围 tok/s | Prefill geo / A100 | Decode geo / A100 |
| --- | ---: | ---: | ---: | ---: |
| NVIDIA A100 | 43,669.61 ~ 53,915.00 | 2,277.12 ~ 11,600.56 | 1.000x | 1.000x |
| MetaX C550 | 32,324.08 ~ 43,318.05 | 1,736.09 ~ 8,775.47 | 0.783x | 0.754x |
| Moore S5000（MUBIN） | 30,943.84 ~ 35,794.84 | 1,028.49 ~ 4,785.63 | 0.669x | 0.421x |
| Moore S5000（MUBIN 前基线） | 28,842.87 ~ 34,834.88 | 992.45 ~ 4,795.67 | 0.641x | 0.418x |
| Hygon BW1000 | 21,765.72 ~ 39,544.70 | 939.67 ~ 5,082.56 | 0.617x | 0.413x |

`geo / A100` 是 4 个 input 的峰值吞吐几何平均后，再除以 A100 的同
几何平均值。

## 数据来源

| 数据组 | 平台 | 日期 | 报告 |
| --- | --- | --- | --- |
| 1 | NVIDIA A100 | 2026-12-08 | [nvidia-a100/README.md](nvidia-a100/README.md) |
| 2 | MetaX C550 | 2026-12-05 | [metax-c500/README.md](metax-c500/README.md) |
| 3 | Moore S5000（基线） | 2026-12-08 | [moore-rope-e6687bf-20261208/README.md](moore-rope-e6687bf-20261208/README.md) |
| 4 | Moore S5000 + MUBIN | 2026-12-15 | [moore-mubin-skip-ffn-20261214/README.md](moore-mubin-skip-ffn-20261214/README.md) |
| 5 | Hygon BW1000 | 2026-12-06 | [hygon-bw1000/README.md](hygon-bw1000/README.md) |
| 补充 | Moore operator 级 MUBIN | 2026-12-11 | [../../mubin_bench_results/README.md](../../mubin_bench_results/README.md) |

## 测试口径

共同口径：

- 模型：Qwen3-8B
- TP：1
- skip-FFN：跳过 post-attention RMSNorm 和 MLP
- Attention：flash-attn
- KV cache：paged，block size 256
- Warmup / 正式 repeat：3 / 30
- prefill-direct：eager
- decode-direct：graph，每个 repeat 4 个 step，`Avg Step ms` 已除以 4
- direct 计时包含 engine forward 和采样，不包含 tokenizer 与权重加载
- input 1024 使用 `max_num_batched_tokens=9216`，其余 input 使用 `18432`

差异与限制：

- 五组数据的 InfiniLM、InfiniCore、Torch、FlashAttention 与驱动版本并不完全一致，因此这不是纯硬件对比。
- Moore 基线（数据组 3）使用源码级硬编码 `skip_ffn=true`；Moore MUBIN 组（数据组 4）通过 `INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0` 环境开关实现，两者语义等价。
- Moore MUBIN 组的 InfiniLM 为 `2d36357`（含显式 `prefill_no_prefix` 元数据与 MUBIN prefill fast path），InfiniCore 为 `62e03a3`；Moore 基线为 InfiniCore `e6687bf`，包含 warp-only RoPE 优化；其他平台不是同一 InfiniCore 提交。
- NVIDIA decode input 1024 的 batch 覆盖为 `1..256`，Hygon/MetaX/Moore 为 `1..192`；本报告比较的是各自实测峰值，因此仍可比，但 batch 覆盖范围并非完全一致。
- Moore 基线测试开始时目标 GPU 有 `107 MiB` 外部上下文，但计算利用率为 0%；Moore MUBIN 组测试前后目标 GPU 均无进程、期间无外部负载；NVIDIA 的 2048/4096 decode 曾受干扰后完整重跑；Hygon 与 MetaX 目标卡无外部计算进程。

## Prefill 峰值吞吐

单位为 `tok/s`，括号内为最优 batch。

| Input | Hygon BW1000 | MetaX C550 | Moore S5000 | Moore S5000 MUBIN | NVIDIA A100 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 39,544.70 (b5) | 43,318.05 (b6) | 34,834.88 (b7) | 35,794.84 (b7) | 53,492.81 (b8) |
| 1024 | 35,941.84 (b5) | 43,166.35 (b8) | 33,666.37 (b5) | 34,708.14 (b2) | 53,915.00 (b5) |
| 2048 | 29,805.81 (b5) | 39,658.81 (b8) | 31,904.55 (b1) | 33,237.73 (b1) | 50,638.68 (b8) |
| 4096 | 21,765.72 (b4) | 32,324.08 (b4) | 28,842.87 (b1) | 30,943.84 (b1) | 43,669.61 (b4) |

### Prefill 相对 A100

| Input | Hygon / A100 | MetaX / A100 | Moore / A100 | Moore MUBIN / A100 | Moore MUBIN / Moore |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.739x | 0.810x | 0.651x | 0.669x | 1.028x |
| 1024 | 0.667x | 0.800x | 0.625x | 0.644x | 1.031x |
| 2048 | 0.589x | 0.783x | 0.630x | 0.656x | 1.042x |
| 4096 | 0.499x | 0.740x | 0.660x | 0.709x | 1.073x |
| Geomean | 0.617x | 0.783x | 0.641x | 0.669x | 1.043x |

Prefill 排名（MUBIN 前后一致）：

| Input | 排名 |
| ---: | --- |
| 512 | A100 > MetaX > Hygon > Moore |
| 1024 | A100 > MetaX > Hygon > Moore |
| 2048 | A100 > MetaX > Moore > Hygon |
| 4096 | A100 > MetaX > Moore > Hygon |

## Decode 峰值吞吐

单位为 `tok/s`，括号内为最优 batch。

| Input | Hygon BW1000 | MetaX C550 | Moore S5000 | Moore S5000 MUBIN | NVIDIA A100 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 5,082.56 (b255) | 8,775.47 (b253) | 4,795.67 (b256) | 4,785.63 (b252) | 11,600.56 (b256) |
| 1024 | 3,135.99 (b190) | 5,793.70 (b192) | 3,155.89 (b189) | 3,140.42 (b189) | 7,825.29 (b256) |
| 2048 | 1,792.55 (b120) | 3,380.68 (b100) | 1,877.16 (b126) | 1,876.05 (b126) | 4,458.69 (b128) |
| 4096 | 939.67 (b60) | 1,736.09 (b64) | 992.45 (b62) | 1,028.49 (b63) | 2,277.12 (b54) |

### Decode 相对 A100

| Input | Hygon / A100 | MetaX / A100 | Moore / A100 | Moore MUBIN / A100 | Moore MUBIN / Moore |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.438x | 0.756x | 0.413x | 0.413x | 0.998x |
| 1024 | 0.401x | 0.740x | 0.403x | 0.401x | 0.995x |
| 2048 | 0.402x | 0.758x | 0.421x | 0.421x | 0.999x |
| 4096 | 0.413x | 0.762x | 0.436x | 0.452x | 1.036x |
| Geomean | 0.413x | 0.754x | 0.418x | 0.421x | 1.007x |

Decode 排名（MUBIN 前后一致）：

| Input | 排名 |
| ---: | --- |
| 512 | A100 > MetaX > Hygon > Moore |
| 1024 | A100 > MetaX > Moore > Hygon |
| 2048 | A100 > MetaX > Moore > Hygon |
| 4096 | A100 > MetaX > Moore > Hygon |

## Moore `mha_varlen_mubin_` 补充测试

本节是 Moore S5000 专属测试，不是第五个平台，也不与上表的模型级
`prefill-direct` / `decode-direct` 直接混表。测试对象为 InfiniCore 新增的
`mha_varlen_mubin_` 连续 K/V + MATE MUBIN varlen causal 路径。

### operator 级：`mha_varlen_mubin_` vs `mha_varlen_`（paged FmhaFwd）

测试口径：

- Q heads / KV heads / head dim：`32 / 8 / 128`
- dtype：`bfloat16`
- warmup / repeat：`3 / 30`
- batch 覆盖：与 Moore operator 测试一致，`512/1024/2048: 1..8`，
  `4096: 1..4`，`8192: 1..2`，`16384: 1`
- 输入长度：`512、1024、2048、4096、8192、16384`
- 总 case 数：`31`

31 个 case 的几何平均加速：

```text
mha_varlen_mubin_ / mha_varlen_ = 1.499x
```

各输入长度峰值如下：

| Input | Best batch | Avg ms | Throughput tok/s | TFLOPS | MUBIN / paged |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 7 | 0.142 | 25,270,995.83 | 105.994 | 1.525x |
| 1024 | 7 | 0.378 | 18,957,011.81 | 159.023 | 1.528x |
| 2048 | 7 | 1.156 | 12,402,428.46 | 208.078 | 1.474x |
| 4096 | 2 | 1.162 | 7,050,828.17 | 236.587 | 1.485x |
| 8192 | 1 | 2.153 | 3,804,904.46 | 255.343 | 1.437x |
| 16384 | 1 | 8.243 | 1,987,671.84 | 266.781 | 1.362x |

说明：

- 该测试只测 attention operator，不包含 QKV projection、RMSNorm、RoPE、
  paged cache 写入、o_proj 和采样，因此不能与模型级 `prefill-direct`
  的吞吐直接比较。
- `mha_varlen_mubin_` 使用连续 K/V，不传 `block_table`；对照组
  `mha_varlen_` 使用 paged KV cache 和 `block_table`。
- 该项数据来自
  [../../mubin_bench_results/README.md](../../mubin_bench_results/README.md)，
  原始数据见
  [../../mubin_bench_results/summary.csv](../../mubin_bench_results/summary.csv)。

### 模型级：skip-FFN + MUBIN vs 2026-12-08 基线

2026-12-15 在相同测试矩阵下复测了 skip-FFN + MUBIN（InfiniLM `2d36357`、
InfiniCore `62e03a3`，`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`），
对照 2026-12-08 的无 MUBIN 基线（即本报告数据组 3）：

| Input | 模式 | 基线峰值 tok/s | MUBIN 峰值 tok/s | MUBIN / 基线 |
| ---: | --- | ---: | ---: | ---: |
| 512 | prefill-direct | 34,834.88 | 35,794.84 | 1.028x |
| 1024 | prefill-direct | 33,666.37 | 34,708.14 | 1.031x |
| 2048 | prefill-direct | 31,904.55 | 33,237.73 | 1.042x |
| 4096 | prefill-direct | 28,842.87 | 30,943.84 | 1.073x |
| 512 | decode-direct | 4,795.67 | 4,785.63 | 0.998x |
| 1024 | decode-direct | 3,155.89 | 3,140.42 | 0.995x |
| 2048 | decode-direct | 1,877.16 | 1,876.05 | 0.999x |
| 4096 | decode-direct | 992.45 | 1,028.49 | 1.036x |

- 同 batch 全量配对的吞吐几何平均：prefill `1.0373x`（28 对），decode
  `1.0120x`（640 对）。
- 4096 / batch=1 的 prefill 平均延迟从 `142.011 ms` 降至 `132.369 ms`。
- 解读：operator 级 `1.5x` 的加速在模型级被摊薄——skip-FFN prefill 中
  attention 算子之外还有 QKV/o projection、RoPE、RMSNorm 与 paged cache
  写入等开销，attention 算子占比约 `11% ~ 20%` 且随 input 变长增大，因此
  模型级收益为峰值 `+2.8% ~ +7.3%`、同 batch 几何平均 `1.0373x`。
- decode 不经过 MUBIN 路径，变化在运行噪声与 InfiniLM `de82d8f` ->
  `2d36357` 其他代码变化范围内，不应解读为 MUBIN 收益。
- 数据与完整报告见
  [moore-mubin-skip-ffn-20261214/README.md](moore-mubin-skip-ffn-20261214/README.md)。

## Batch 1 延迟

### Prefill-direct Avg ms

| Input | Hygon BW1000 | MetaX C550 | Moore S5000 | Moore S5000 MUBIN | NVIDIA A100 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 21.220 | 17.824 | 17.942 | 17.429 | 12.980 |
| 1024 | 36.242 | 28.768 | 32.348 | 31.594 | 24.394 |
| 2048 | 78.634 | 58.026 | 64.191 | 61.617 | 46.621 |
| 4096 | 197.499 | 135.027 | 142.011 | 132.369 | 99.410 |

### Decode-direct Avg Step ms

| Input | Hygon BW1000 | MetaX C550 | Moore S5000 | Moore S5000 MUBIN | NVIDIA A100 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 7.430 | 5.708 | 6.298 | 6.046 | 4.926 |
| 1024 | 9.059 | 5.739 | 7.140 | 6.827 | 5.264 |
| 2048 | 12.227 | 5.873 | 8.447 | 8.217 | 6.116 |
| 4096 | 18.644 | 6.075 | 11.383 | 10.954 | 7.640 |

## 平台摘要

| 平台 | InfiniLM | InfiniCore | Torch / runtime | 主要观察 |
| --- | --- | --- | --- | --- |
| NVIDIA A100 | `2795cf9` | `14bf769` | Torch 2.13.0 + CUDA 13.0 | 全部组合第一；prefill 峰值最高约 `53.9k tok/s`，decode 峰值最高约 `11.6k tok/s`。 |
| MetaX C550 | `8bda279` | `a4574b5` | Torch 2.4.0 + MACA 3.2.1.10 | 稳定第二；prefill 与 decode 均约为 A100 的 `0.75x ~ 0.78x`。 |
| Moore S5000（MUBIN） | `2d36357` | `62e03a3` | Torch 2.7.1 + mate 0.2.8.post2 | `mha_varlen_mubin_` prefill fast path；模型级 prefill 峰值 `+2.8% ~ +7.3%`，decode 持平。 |
| Moore S5000（基线） | `de82d8f` | `e6687bf` | Torch 2.7.1 + mate 0.2.8.post2 | warp-only RoPE 优化对 prefill 有效；2048/4096 prefill 和 decode 1024/2048/4096 略高于 Hygon。 |
| Hygon BW1000 | `2795cf9` | `14bf769` | Torch 2.9.0 + DTK 26.04-rc4 | 512/1024 prefill 高于 Moore，但 2048/4096 衰减更明显；decode 与 Moore 接近。 |

## 观察

1. A100 与 MetaX 的差距比其他平台更接近：MetaX 在 prefill 和 decode 的几何平均分别约为 A100 的 `0.783x` 与 `0.754x`。
2. Moore 与 Hygon 的整体差距较小。Moore 在长 input prefill（2048/4096）和大部分 decode 场景略优；Hygon 在 512/1024 prefill 与 512 decode 略优。MUBIN 使 Moore 1024 prefill 与 Hygon 的差距从 `-6.3%` 收窄到 `-3.4%`，但未改变排序。
3. Moore 两组数据的 2048/4096 prefill 最优 batch 均为 1（MUBIN 组 1024 为 2），说明 batch 扩展性受限与 MUBIN 无关；Hygon/MetaX/A100 的长 input 最优 batch 更高。
4. Moore 的两轮自身优化叠加（RoPE `1.135x ~ 1.177x` + MUBIN `1.028x ~ 1.073x`）合计使 prefill 峰值较 2026-12-06 基线提升约 `1.21x ~ 1.22x`，但仍未改变其与 A100/MetaX 的绝对差距。
5. MUBIN 的 operator 级 `1.5x` 加速在模型级被摊薄为 `1.037x`（同 batch 几何平均）：attention 算子只占 skip-FFN prefill 时间的约 `11% ~ 20%`，其余为 QKV/o projection、RoPE、RMSNorm 与 paged cache 写入。
6. decode 中 Moore 与 Hygon 都约在 A100 的 `0.41x ~ 0.42x`，MUBIN 前后无变化，说明 decode-direct 的主要瓶颈不在 attention operator，而与 graph replay、固定开销和算子调度相关。

## 复现

本报告不引入新的 benchmark。各数据组复现方式见对应目录：

- [NVIDIA A100](nvidia-a100/README.md)
- [MetaX C550](metax-c500/README.md)
- [Moore S5000 基线](moore-rope-e6687bf-20261208/README.md)
- [Moore S5000 MUBIN](moore-mubin-skip-ffn-20261214/README.md)
- [Hygon BW1000](hygon-bw1000/README.md)
