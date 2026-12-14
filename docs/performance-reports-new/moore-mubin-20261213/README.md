# Moore S5000 TP=1 full-model MUBIN direct benchmark 报告

本目录收录 Moore S5000、TP=1 上 InfiniLM 完整模型的 `prefill-direct` 和 `decode-direct` 测试结果。当前 InfiniLM 已接入 `mha_varlen_mubin_`，并且 `INFINILM_USE_ATTN` / `INFINILM_USE_MLP` 默认开启，因此不是 skip-FFN 基线。

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 日期 | 2026-12-13 23:01:41 - 2026-12-14 00:16:08 |
| 平台 | Moore S5000，80 GiB |
| GPU | 全部 case 使用物理 GPU 0 |
| Driver | 3.3.6-server |
| InfiniLM commit | `8689457`，decoder 层 attention/MLP 环境开关，默认全开 |
| InfiniCore commit | `e6687bf`，已完整重编译并安装，含 `mha_varlen_mubin_` |
| mate | `0.2.8.post2` AOT exact |
| torch | `2.7.1` |
| 模型 | `/data-aisoft/mechdancer/models/Qwen3-8B` |
| Attention | `flash-attn` |
| Tensor parallel | 1 |
| KV cache | paged，block size 256 |
| Warmup / 正式 repeat | 每形状 3 / 30 |
| Decode step | 每 repeat 4 step |
| FFN | 完整模型，`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=1` |

## 2. 测试过程

1. 使用当前已安装的 InfiniLM / InfiniCore。
2. 在 GPU 0 上运行 4 个 prefill-direct 和 4 个 decode-direct case。
3. 测试期间每 10 秒采样 GPU 0 的利用率、显存、温度和功耗，并同时记录进程监控。
4. 运行 `analyze_results.py` 生成 `summary.csv`、`peaks.csv`、8 个单项报告和本 README。

复现入口：

```bash
GPU_ID=0 bash docs/performance-reports-new/moore-mubin-20261213/run_tp1_full_model_bench.sh
python docs/performance-reports-new/moore-mubin-20261213/analyze_results.py
```

## 3. 报告索引

| Input | 模式 | Batch range | 执行模式 | 报告 |
|---:|---|---:|---|---|
| 512 | `prefill-direct` | 1..8 | eager | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input512-batch1-8-eager-20261213](benchmark-prefill-direct-moore-s5000-qwen3-8b-input512-batch1-8-eager-20261213.md) |
| 1024 | `prefill-direct` | 1..8 | eager | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input1024-batch1-8-eager-20261213](benchmark-prefill-direct-moore-s5000-qwen3-8b-input1024-batch1-8-eager-20261213.md) |
| 2048 | `prefill-direct` | 1..8 | eager | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input2048-batch1-8-eager-20261213](benchmark-prefill-direct-moore-s5000-qwen3-8b-input2048-batch1-8-eager-20261213.md) |
| 4096 | `prefill-direct` | 1..4 | eager | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input4096-batch1-4-eager-20261213](benchmark-prefill-direct-moore-s5000-qwen3-8b-input4096-batch1-4-eager-20261213.md) |
| 512 | `decode-direct` | 1..256 | graph | [benchmark-decode-direct-moore-s5000-qwen3-8b-input512-batch1-256-graph-20261213](benchmark-decode-direct-moore-s5000-qwen3-8b-input512-batch1-256-graph-20261213.md) |
| 1024 | `decode-direct` | 1..192 | graph | [benchmark-decode-direct-moore-s5000-qwen3-8b-input1024-batch1-192-graph-20261213](benchmark-decode-direct-moore-s5000-qwen3-8b-input1024-batch1-192-graph-20261213.md) |
| 2048 | `decode-direct` | 1..128 | graph | [benchmark-decode-direct-moore-s5000-qwen3-8b-input2048-batch1-128-graph-20261213](benchmark-decode-direct-moore-s5000-qwen3-8b-input2048-batch1-128-graph-20261213.md) |
| 4096 | `decode-direct` | 1..64 | graph | [benchmark-decode-direct-moore-s5000-qwen3-8b-input4096-batch1-64-graph-20261213](benchmark-decode-direct-moore-s5000-qwen3-8b-input4096-batch1-64-graph-20261213.md) |

## 4. 核心结果

| Input | 模式 | 最佳 batch | Moore 吞吐 | MetaX full 吞吐 | Moore / MetaX | A100 full 吞吐 | Moore / A100 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | `prefill-direct` | 8 | 14,098.06 | 13,695.60 | 1.029x | 15,943.89 | 0.884x |
| 1024 | `prefill-direct` | 4 | 14,081.75 | 13,691.31 | 1.029x | 15,880.63 | 0.887x |
| 2048 | `prefill-direct` | 2 | 14,030.07 | 13,312.87 | 1.054x | 15,639.23 | 0.897x |
| 4096 | `prefill-direct` | 1 | 13,353.79 | 12,382.56 | 1.078x | 14,937.08 | 0.894x |
| 512 | `decode-direct` | 250 | 3,720.95 | 5,403.36 | 0.689x | 7,111.27 | 0.523x |
| 1024 | `decode-direct` | 188 | 2,560.97 | 3,872.99 | 0.661x | 5,451.94 | 0.470x |
| 2048 | `decode-direct` | 126 | 1,627.26 | 2,619.06 | 0.621x | 3,404.44 | 0.478x |
| 4096 | `decode-direct` | 63 | 891.31 | 1,397.14 | 0.638x | 1,759.16 | 0.507x |

对比口径：三平台均为 full-model（attention + MLP/FFN）TP1 direct benchmark，InfiniLM 均为 `8689457`。MetaX 数据来自 [metax-c500-tp1](../metax-c500-tp1/README.md)，A100 数据来自 [nvidia-a100-tp1-20261214](../nvidia-a100-tp1-20261214/README.md)；三平台 InfiniCore 提交不同（Moore `e6687bf`、MetaX `a4574b5`、A100 `14bf769`），因此不是纯硬件对比。


## 5. GPU 监控

监控文件：`benchmark-gpu-monitor-20261213.log`、`benchmark-process-monitor-20261213.log`。

| 指标 | 值 |
|---|---:|
| 采样数 | 447 |
| GPU 利用率范围 | 0%-99% |
| 非零利用率采样数 | 446 |
| 显存范围 | 0-64,041 MiB |
| 温度范围 | 38C-63C |
| 功耗范围 | 425.38-728.59 W |
| 目标卡进程检查 | 测试前后 GPU 0 均无进程、0 MiB；测试期间仅有本轮 benchmark 进程 |

## 6. 分析

1. 完整模型下，Moore prefill 峰值吞吐按 input 512/1024/2048/4096 分别为 14,098.06、14,081.75、14,030.07、13,353.79 tok/s。
2. Moore decode 峰值吞吐按 input 512/1024/2048/4096 分别为 3,720.95、2,560.97、1,627.26、891.31 tok/s。
3. full-model 口径下，Moore prefill 峰值为 MetaX C550 的 1.029x ~ 1.078x，decode 为 0.621x ~ 0.689x。
4. 相对 A100 full-model，Moore prefill 峰值为 0.884x ~ 0.897x，decode 为 0.470x ~ 0.523x。
5. `mha_varlen_mubin_` 只作用于 Moore 上纯 prefill 无前缀的 attention operator（连续 K/V），decode 仍走 paged FmhaFwd；prefill 的跨平台表现与该路径直接相关，但缺少 full-model 无 MUBIN 的对照运行，MUBIN 在模型级的净收益暂无法从现有数据严格分离。
6. 本轮是完整模型口径，不能与 2026-12-08 的 skip-FFN 基线（`docs/performance-reports-tp1-skip-ffn/moore-rope-e6687bf-20261208/`）直接对比。
7. 模型级 direct 计时包含 engine forward 和采样，不包含 tokenizer 与权重加载；每个 case 均重新加载权重，加载时间未计入统计。

## 7. 原始产物

- 原始 JSONL：`benchmark-*.jsonl`。
- 原始 log：`benchmark-*.log` 和 `benchmark-all-20261213.log`。
- GPU 监控：`benchmark-gpu-monitor-20261213.log`、`benchmark-process-monitor-20261213.log`。
- 聚合数据：`summary.csv` 和 `peaks.csv`。
- 测试前后 GPU 状态：`gpu-before-*.log`、`gpu-after-*.log`、`process-before-*.log`、`process-after-*.log`。
