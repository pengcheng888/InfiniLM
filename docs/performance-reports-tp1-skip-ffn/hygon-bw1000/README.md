# Hygon BW1000 TP1 skip-FFN direct benchmark

## 结论

本轮在 Hygon BW1000 的 HCU 2 上重测了 Qwen3-8B TP=1 的
`prefill-direct` 和 `decode-direct` 性能。测试源码提交为
`2795cf9f1282bc9a412699b24fec0108d86cffbc`，`skip_ffn=true`。

相比仓库根目录的 2026-11-23 完整模型基线，按相同
`(mode, input_len, batch)` 交集对齐后：

- `prefill-direct` 分组平均延迟加速约 `2.59x ~ 3.67x`
- `decode-direct` 分组平均延迟加速约 `5.60x ~ 7.45x`
- prefill 峰值吞吐为 `21,766 ~ 39,545 tok/s`
- decode 峰值吞吐为 `940 ~ 5,083 tok/s`

`input1024` 当前使用 `max_num_batched_tokens=9216`，完整模型基线为
`18432`；该组跨基线加速同时包含 skip-FFN 与运行配置差异，不宜把该差异
完全归因于 skip-FFN。其余形状的 batched-token 配置相同。当前测试期间
HCU 2 无外部计算进程干扰。

## 环境

| 项目 | 值 |
| --- | --- |
| 日期 | 2026-12-06 14:00-14:59（Asia/Shanghai） |
| 平台 | Hygon BW1000，64 GB HBM |
| Driver / runtime | 6.3.30-V1.4.1a / DTK 26.04-rc4 |
| InfiniLM commit | `2795cf9f1282bc9a412699b24fec0108d86cffbc` |
| InfiniCore commit | `14bf769ccb70af3b7d5c4ceda48314628f56f376` |
| Torch | 2.9.0 |
| FlashAttention | 2.8.3 |
| 模型 | `/data/shared/.infinifabric-models-20261027-fef304a05440/Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218` |
| TP | 1 |
| Attention | flash-attn |
| Cache | paged KV cache，block size 256 |
| Warmup / 正式 repeat | 每形状 3 次 / 30 次 |
| Decode step | 每 repeat 4 step |
| Batch 顺序 | benchmark 固定 random seed 2026 |
| 测试卡 | HCU 2 |

测试前 HCU 2 无进程；HCU 0/1 各有 482 MiB 常驻进程，未参与测试。
测试期间每 10 秒采样一次 `hy-smi`，HCU 2 只有本轮 benchmark 进程，
多进程采样点为 0。

## 测试矩阵

| 模式 | Input | Batch | 执行模式 |
| --- | ---: | ---: | --- |
| prefill-direct | 512 | 1..8 | eager |
| prefill-direct | 1024 | 1..8 | eager |
| prefill-direct | 2048 | 1..8 | eager |
| prefill-direct | 4096 | 1..4 | eager |
| decode-direct | 512 | 1..256 | graph |
| decode-direct | 1024 | 1..192 | graph |
| decode-direct | 2048 | 1..128 | graph |
| decode-direct | 4096 | 1..64 | graph |

prefill input 1024 使用 `max_num_batched_tokens=9216`，其余组使用
`18432`。decode 每个 repeat 固定 4 个 step；本报告的 decode
`Avg Step ms` 已除以 4。

## Prefill 结果

| Input | Batch 1 Avg ms | 最优 batch | 最优吞吐 tok/s | 最大 batch | 最大 batch Avg ms | 最大 batch 吞吐 tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 21.220 | 5 | 39,544.70 | 8 | 105.947 | 38,660.78 |
| 1024 | 36.242 | 5 | 35,941.84 | 8 | 230.215 | 35,584.11 |
| 2048 | 78.634 | 5 | 29,805.81 | 8 | 550.551 | 29,759.25 |
| 4096 | 197.499 | 4 | 21,765.72 | 4 | 752.743 | 21,765.72 |

## Prefill 与完整模型基线对比

基线来自仓库根目录的
`benchmark-hygon-bw-tp1-prefill-direct-input*.jsonl`。延迟加速定义为
`baseline avg ms / current avg ms`；平均加速是同 input 内所有相同 batch
加速的算术平均值。峰值比定义为 `current peak / baseline peak`。

| Input | Batch 1 基线 Avg ms | Batch 1 当前 Avg ms | Batch 1 加速 | 平均加速 | 基线峰值 tok/s | 当前峰值 tok/s | 峰值比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 76.040 | 21.220 | 3.583x | 3.669x | 10,441.88 | 39,544.70 | 3.787x |
| 1024 | 111.705 | 36.242 | 3.082x | 3.483x | 10,252.30 | 35,941.84 | 3.506x |
| 2048 | 226.750 | 78.634 | 2.884x | 3.143x | 9,674.84 | 29,805.81 | 3.081x |
| 4096 | 494.376 | 197.499 | 2.503x | 2.588x | 8,640.70 | 21,765.72 | 2.519x |

## Decode 结果

| Input | Batch 1 Avg Step ms | 最优 batch | 最优吞吐 tok/s | 最大 batch | 最大 batch Avg Step ms | 最大 batch 吞吐 tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 7.430 | 255 | 5,082.56 | 256 | 50.484 | 5,070.94 |
| 1024 | 9.059 | 190 | 3,135.99 | 192 | 62.493 | 3,072.32 |
| 2048 | 12.227 | 120 | 1,792.55 | 128 | 73.196 | 1,748.74 |
| 4096 | 18.644 | 60 | 939.67 | 64 | 74.308 | 861.28 |

decode input 512 的最优 batch 是 255；batch 256 比最优值低约
`0.23%`。

## Decode 与完整模型基线对比

基线来自仓库根目录的
`benchmark-hygon-bw-tp1-decode-direct-input*.jsonl`。基线 4-step
duration 已除以 4；延迟加速与峰值比的定义和 prefill 相同。

| Input | Batch 1 基线 Avg Step ms | Batch 1 当前 Avg Step ms | Batch 1 加速 | 平均加速 | 基线峰值 tok/s | 当前峰值 tok/s | 峰值比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 22.554 | 7.430 | 12.142x | 7.451x | 3,176.67 | 5,082.56 | 1.600x |
| 1024 | 24.308 | 9.059 | 10.733x | 6.706x | 2,183.33 | 3,135.99 | 1.436x |
| 2048 | 27.359 | 12.227 | 8.950x | 6.062x | 1,393.35 | 1,792.55 | 1.287x |
| 4096 | 33.854 | 18.644 | 7.263x | 5.600x | 757.36 | 939.67 | 1.241x |

## 干扰检查

监控文件为 8 个 `benchmark-*.monitor.log`，由运行脚本逐 case 写入。

- 监控间隔：10 秒。
- 采样点：343 个。
- 时间范围：2026-12-06 14:00:40-14:59:07（Asia/Shanghai）。
- HCU 2 目标进程采样点：335。
- HCU 2 多进程采样点：0。
- 其它 HCU 进程采样点：351，均为 HCU 0/1 常驻进程。
- HCU 2 进程显存峰值：63,719 MiB。
- HCU 2 可用显存下限：1,723 MiB。

## 单项报告

| Input length | 模式 | Batch range | Max batched tokens | 执行模式 | 报告 |
| ---: | --- | --- | ---: | --- | --- |
| 512 | `prefill-direct` | 1..8 | 18,432 | eager | [prefill 512](prefill-direct-hygon-bw1000-qwen3-8b-input512-batch1-8-eager-20261206.md) |
| 1024 | `prefill-direct` | 1..8 | 9,216 | eager | [prefill 1024](prefill-direct-hygon-bw1000-qwen3-8b-input1024-batch1-8-eager-20261206.md) |
| 2048 | `prefill-direct` | 1..8 | 18,432 | eager | [prefill 2048](prefill-direct-hygon-bw1000-qwen3-8b-input2048-batch1-8-eager-20261206.md) |
| 4096 | `prefill-direct` | 1..4 | 18,432 | eager | [prefill 4096](prefill-direct-hygon-bw1000-qwen3-8b-input4096-batch1-4-eager-20261206.md) |
| 512 | `decode-direct` | 1..256 | 18,432 | graph | [decode 512](decode-direct-hygon-bw1000-qwen3-8b-input512-batch1-256-graph-20261206.md) |
| 1024 | `decode-direct` | 1..192 | 9,216 | graph | [decode 1024](decode-direct-hygon-bw1000-qwen3-8b-input1024-batch1-192-graph-20261206.md) |
| 2048 | `decode-direct` | 1..128 | 18,432 | graph | [decode 2048](decode-direct-hygon-bw1000-qwen3-8b-input2048-batch1-128-graph-20261206.md) |
| 4096 | `decode-direct` | 1..64 | 18,432 | graph | [decode 4096](decode-direct-hygon-bw1000-qwen3-8b-input4096-batch1-64-graph-20261206.md) |

## 数据完整性

| 模式 | Input | Batch 覆盖 | Sample 数 |
| --- | ---: | ---: | ---: |
| prefill-direct | 512 | 8/8 | 240 |
| prefill-direct | 1024 | 8/8 | 240 |
| prefill-direct | 2048 | 8/8 | 240 |
| prefill-direct | 4096 | 4/4 | 120 |
| decode-direct | 512 | 256/256 | 30,720 |
| decode-direct | 1024 | 192/192 | 23,040 |
| decode-direct | 2048 | 128/128 | 15,360 |
| decode-direct | 4096 | 64/64 | 7,680 |

每个 batch 均有 30 个正式 repeat。decode 每个 batch 有
`30 * 4 = 120` 个 step sample。

## 产物

| 文件 | 说明 |
| --- | --- |
| [summary.csv](summary.csv) | 逐 batch 延迟和吞吐汇总 |
| [peaks.csv](peaks.csv) | 8 组峰值汇总 |
| 8 个单项 `*.md` | 每 `(mode, input_len)` 的详细结果 |
| `benchmark-*.jsonl` | 原始 config、sample、summary 和 scaling |
| `benchmark-*.log` | 原始运行日志 |
| `benchmark-*.monitor.log` | HCU 状态监控日志 |
| [run_tp1_skip_ffn_bench.sh](run_tp1_skip_ffn_bench.sh) | 复测脚本 |
| [analyze_results.py](analyze_results.py) | 汇总、单项报告和 README 生成脚本 |

当前仓库 `.gitignore` 会忽略 `benchmark-*` 和 `*.log`；原始 JSONL、运行
日志和监控日志保留在本机目录中。

## 复现

```bash
xmake build -y _infinilm && xmake install -y _infinilm
bash docs/performance-reports-tp1-skip-ffn/hygon-bw1000/run_tp1_skip_ffn_bench.sh
python docs/performance-reports-tp1-skip-ffn/hygon-bw1000/analyze_results.py
```

`run_tp1_skip_ffn_bench.sh` 会检查源码中 `skip_ffn=true`，避免把非
skip-FFN 结果写入本目录。注意：重新执行 `analyze_results.py` 会覆盖本
README；若要保留这里的基线对比，需要先把生成逻辑同步到脚本中。
