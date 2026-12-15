# Moore S5000 TP=1 skip-FFN MUBIN direct benchmark 报告

本目录是 skip-FFN 口径下 `mha_varlen_mubin_` 的模型级对照测试：与 2026-12-08 的无 MUBIN 基线（`../moore-rope-e6687bf-20261208/`）使用相同测试矩阵，通过 `INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0` 显式跳过 post-attention RMSNorm 和 MLP，其余口径与 `metax-c500` 目录一致。2026-12-14 一次被外部负载中断的运行保存在 `interrupted-gpu0-20261214/`，不用于本报告。

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 日期 | 2026-12-15 08:48:04 - 2026-12-15 09:42:17 |
| 平台 | Moore S5000，80 GiB |
| GPU | 全部 case 使用物理 GPU 0 |
| Driver | 3.3.6-server |
| InfiniLM commit | `2d36357`，显式 `prefill_no_prefix` 元数据 + MUBIN prefill fast path |
| InfiniCore commit | `62e03a3`，`feat(moore): add MUBIN varlen prefill fast path` |
| mate | `0.2.8.post2` AOT exact |
| torch | `2.7.1` |
| 模型 | `/data-aisoft/mechdancer/models/Qwen3-8B` |
| Attention | `flash-attn` |
| Tensor parallel | 1 |
| KV cache | paged，block size 256 |
| Warmup / 正式 repeat | 每形状 3 / 30 |
| Decode step | 每 repeat 4 step |
| FFN | skip-FFN，`INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0` |

## 2. 测试过程

1. 使用当前已安装的 InfiniLM / InfiniCore（`xmake build/install` 校验一致）。
2. 在 GPU 0 上运行 `run_tp1_skip_ffn_bench.sh`（显式 `INFINILM_USE_ATTN=1`、`INFINILM_USE_MLP=0`），完成 4 个 prefill-direct 和 4 个 decode-direct case。
3. 测试期间每 10 秒采样 GPU 0 的利用率、显存、温度和功耗，并同时记录进程监控。
4. 运行 `analyze_results.py` 生成 `summary.csv`、`peaks.csv`、8 个单项报告和本 README。

复现入口：

```bash
GPU_ID=0 bash docs/performance-reports-tp1-skip-ffn/moore-mubin-skip-ffn-20261214/run_tp1_skip_ffn_bench.sh
python docs/performance-reports-tp1-skip-ffn/moore-mubin-skip-ffn-20261214/analyze_results.py
```

## 3. 报告索引

| Input | 模式 | Batch range | 执行模式 | 报告 |
|---:|---|---:|---|---|
| 512 | `prefill-direct` | 1..8 | eager | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input512-batch1-8-eager-20261214](benchmark-prefill-direct-moore-s5000-qwen3-8b-input512-batch1-8-eager-20261214.md) |
| 1024 | `prefill-direct` | 1..8 | eager | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input1024-batch1-8-eager-20261214](benchmark-prefill-direct-moore-s5000-qwen3-8b-input1024-batch1-8-eager-20261214.md) |
| 2048 | `prefill-direct` | 1..8 | eager | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input2048-batch1-8-eager-20261214](benchmark-prefill-direct-moore-s5000-qwen3-8b-input2048-batch1-8-eager-20261214.md) |
| 4096 | `prefill-direct` | 1..4 | eager | [benchmark-prefill-direct-moore-s5000-qwen3-8b-input4096-batch1-4-eager-20261214](benchmark-prefill-direct-moore-s5000-qwen3-8b-input4096-batch1-4-eager-20261214.md) |
| 512 | `decode-direct` | 1..256 | graph | [benchmark-decode-direct-moore-s5000-qwen3-8b-input512-batch1-256-graph-20261214](benchmark-decode-direct-moore-s5000-qwen3-8b-input512-batch1-256-graph-20261214.md) |
| 1024 | `decode-direct` | 1..192 | graph | [benchmark-decode-direct-moore-s5000-qwen3-8b-input1024-batch1-192-graph-20261214](benchmark-decode-direct-moore-s5000-qwen3-8b-input1024-batch1-192-graph-20261214.md) |
| 2048 | `decode-direct` | 1..128 | graph | [benchmark-decode-direct-moore-s5000-qwen3-8b-input2048-batch1-128-graph-20261214](benchmark-decode-direct-moore-s5000-qwen3-8b-input2048-batch1-128-graph-20261214.md) |
| 4096 | `decode-direct` | 1..64 | graph | [benchmark-decode-direct-moore-s5000-qwen3-8b-input4096-batch1-64-graph-20261214](benchmark-decode-direct-moore-s5000-qwen3-8b-input4096-batch1-64-graph-20261214.md) |

## 4. 核心结果

| Input | 模式 | 最佳 batch | Moore 吞吐 | 2026-12-08 基线 | MUBIN / 基线 | MetaX 吞吐 | Moore / MetaX |
|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | `prefill-direct` | 7 | 35,794.84 | 34,834.88 | 1.028x | 43,318.05 | 0.826x |
| 1024 | `prefill-direct` | 2 | 34,708.14 | 33,666.37 | 1.031x | 43,166.35 | 0.804x |
| 2048 | `prefill-direct` | 1 | 33,237.73 | 31,904.55 | 1.042x | 39,658.81 | 0.838x |
| 4096 | `prefill-direct` | 1 | 30,943.84 | 28,842.87 | 1.073x | 32,324.08 | 0.957x |
| 512 | `decode-direct` | 252 | 4,785.63 | 4,795.67 | 0.998x | 8,775.47 | 0.545x |
| 1024 | `decode-direct` | 189 | 3,140.42 | 3,155.89 | 0.995x | 5,793.70 | 0.542x |
| 2048 | `decode-direct` | 126 | 1,876.05 | 1,877.16 | 0.999x | 3,380.68 | 0.555x |
| 4096 | `decode-direct` | 63 | 1,028.49 | 992.45 | 1.036x | 1,736.09 | 0.592x |

### 与 2026-12-08 基线同 batch 全量对比

- `prefill-direct`：28 个同 batch 配对的吞吐几何平均为 `1.0373x`。
- `decode-direct`：640 个同 batch 配对的吞吐几何平均为 `1.0120x`。

## 5. GPU 监控

监控文件：`benchmark-gpu-monitor-20261214.log`、`benchmark-process-monitor-20261214.log`。

| 指标 | 值 |
|---|---:|
| 采样数 | 326 |
| GPU 利用率范围 | 0%-99% |
| 非零利用率采样数 | 325 |
| 显存范围 | 0-64,029 MiB |
| 温度范围 | 38C-59C |
| 功耗范围 | 424.89-729.69 W |
| 目标卡进程检查 | 测试前后 GPU 0 均无进程、0 MiB；测试期间仅有本轮 benchmark 进程 |

## 6. 分析

1. skip-FFN + MUBIN 下，Moore prefill 峰值吞吐按 input 512/1024/2048/4096 分别为 35,794.84、34,708.14、33,237.73、30,943.84 tok/s。
2. Moore decode 峰值吞吐按 input 512/1024/2048/4096 分别为 4,785.63、3,140.42、1,876.05、1,028.49 tok/s。
3. 与 2026-12-08 无 MUBIN 基线相比，prefill 峰值提升 `1.028x ~ 1.073x`，decode 峰值变化 `0.995x ~ 1.036x`。
4. 与 MetaX C550（同 skip-FFN 口径）相比，prefill 峰值为 0.804x ~ 0.957x，decode 为 0.542x ~ 0.592x。
5. `mha_varlen_mubin_` 只作用于 Moore 上纯 prefill 无前缀的 attention operator（连续 K/V）；decode 与基线路径一致，因此 decode 的差异反映的是运行间噪声与 InfiniLM `de82d8f` -> `2d36357` 的其他代码变化（GIL 死锁修复、显式元数据），不应解读为 MUBIN 收益。
6. skip-FFN 跳过 post-attention RMSNorm 和 MLP，但仍包含 QKV/o projection、q/k RMSNorm、RoPE、paged cache 和 attention；不能作为完整模型语义或端到端生成性能。
7. 模型级 direct 计时包含 engine forward 和采样，不包含 tokenizer 与权重加载；每个 case 均重新加载权重，加载时间未计入统计。

## 7. 原始产物

- 原始 JSONL：`benchmark-*.jsonl`。
- 原始 log：`benchmark-*.log` 和 `benchmark-all-20261214.log`。
- GPU 监控：`benchmark-gpu-monitor-20261214.log`、`benchmark-process-monitor-20261214.log`。
- 聚合数据：`summary.csv` 和 `peaks.csv`。
- 测试前后 GPU 状态：`gpu-before-*.log`、`gpu-after-*.log`、`process-before-*.log`、`process-after-*.log`。
