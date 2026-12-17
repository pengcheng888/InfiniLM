# InfiniLM Prefill Graph Mode 早期实现记录

> **当前默认关闭 Prefill Graph。** Moore97 预热后的推理没有显示显著性能优势。下文第 1 至 6 节保留早期设计和历史测量，当前实现、默认值及并发限制见[默认关闭 Prefill Graph 的说明](prefill-graph-default-off.md)。

日期：2026-12-16
Commit：`c81e35b`
分支：`pd-v0.2.9-v1-tp`

## 1. 改动背景

Moore S5000 上 InfiniLM 的 prefill（首 token 生成前的编码阶段）默认以
eager 模式执行，每层每算子独立 launch kernel，存在以下开销：

- 每层约 6 次 kernel launch（~20μs/次），36 层累计 ~4.3ms
- kernel 间 GPU 空闲间隙（CPU launch 速度跟不上 GPU 消费速度）
- MUBIN attention 首次调用包含 MATE Python bootstrap（~2 秒）

vLLM 在相同硬件上通过 PIECEWISE CUDA Graph 获得了显著更优的 prefill
吞吐（attn-only 模式约为 InfiniLM 的 2.2 倍）。本改动借鉴该思路，
为 InfiniLM 的 `PagedCompiler` 添加 bucketed prefill graph 模式。

## 2. 方案设计

### 2.1 核心思路

将 prefill 按 **总 token 数** 分桶（bucket），每个桶在初始化阶段捕获
一次 CUDA graph，推理时通过 graph replay 一次性执行全部 36 层的算子。

```
┌──────────────────────────────────────────────────────┐
│  Compile 阶段（一次性，初始化时执行）                    │
├──────────────────────────────────────────────────────┤
│  for bucket in [512, 1024, 2048, 4096, 8192, 16384]: │
│    input = make_prefill_input(bucket)                │
│    warmup (eager, bootstrap MATE/MUBIN)              │
│    reset workspace                                   │
│    startGraphRecording()                             │
│    model->forward(input)  ← 全部算子被记录             │
│    stopGraphRecording() → Graph 对象                  │
│    compiled_map_prefill_[bucket] = {input, graph}     │
└──────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────┐
│  Replay 阶段（每次 prefill 请求）                      │
├──────────────────────────────────────────────────────┤
│  total_tokens = sum(所有请求的序列长度)                │
│  bucket = find_prefill_bucket(total_tokens)          │
│  if bucket 匹配:                                     │
│    copy 实际输入数据到 graph input tensors            │
│    更新动态元数据（cu_seqlens 等，含零长度 padding）    │
│    graph->run()  ← 一次调用执行全部 36 层              │
│  else:                                              │
│    fallback 到 eager 模式（原有路径）                  │
└──────────────────────────────────────────────────────┘
```

### 2.2 Bucket 策略

- 早期版本自动创建了 512、1024、2048、4096、8192 和 16384 六个桶。当前版本已取消这一默认设置。
- 环境变量 `INFINILM_PREFILL_BUCKETS` 可自定义，如 `"512,1024,2048"`
- `find_prefill_bucket(total_tokens)` 返回 ≥ total_tokens 的最小桶
- 桶不匹配（total_tokens > 最大桶）→ fallback 到 eager

### 2.3 多请求支持（零长度 padding）

**问题**：graph capture 时 tensor 形状必须固定，但 prefill batch 中
的请求数量（batch_size）每次不同，导致 `cu_seqlens` 形状不匹配。

**方案**：固定大小元数据 + 零长度 padding。

```
Graph capture（固定形状）:
  cu_seqlens = [0, 512, 512, 512, ..., 512]   ← [1, max_batch+1]
  含义：第 1 个请求占满全部 token，其余请求零长度

Graph replay（N 个请求，共 T 个 token）:
  cu_seqlens = [0, t₁, t₁+t₂, ..., T, T, T, ..., T]
  含义：前 N 个为实际值，第 N+1 到 max_batch 个请求零长度
  MUBIN kernel 正确处理零长度请求（已验证）
```

**MUBIN 零长度验证**：通过 5 组测试确认 MUBIN kernel 在零长度请求
出现在开头/中间/结尾/多零长度等场景下均不崩溃且非零请求输出正确。

Replay 时的元数据更新流程：
1. D2H 读取实际 `cu_seqlens` / `input_offsets` / `total_seq_lens`
2. 构建固定大小的 padded 数组（实际值 + 零长度填充）
3. H2D 写回 graph input 的元数据 tensor

## 3. 修改文件

| 文件 | 行数 | 内容 |
|---|---:|---|
| `csrc/engine/compiler/paged_compiler.cpp` | +356 | Prefill graph capture / replay 完整实现 |
| `csrc/engine/compiler/paged_compiler.hpp` | +12 | `prefill_token_buckets_`、`compiled_map_prefill_`、`find_prefill_bucket()` |
| `csrc/layers/attention/backends/flash_attn.cpp` | +1 | `#include "infinicore/context/context.hpp"` |

### 3.1 paged_compiler.hpp 新增

```cpp
std::vector<size_t> prefill_token_buckets_;       // 桶列表
std::unordered_map<size_t, CompiledResult>
    compiled_map_prefill_;                         // bucket → graph
size_t find_prefill_bucket(size_t total_tokens) const;
```

### 3.2 paged_compiler.cpp 核心函数

| 函数 | 位置 | 作用 |
|---|---|---|
| `make_prefill_input(bucket)` | compile() 内 lambda | 构建固定形状的 dummy prefill 输入 |
| `copy_token_tensor(src, dst, n)` | get_compiled() 内 lambda | 处理 1D/2D shape 不匹配的 token tensor 复制 |
| `find_prefill_bucket(n)` | 类方法 | 查找 ≥ n 的最小桶 |
| get_compiled() prefill 分支 | get_compiled() | replay 入口：copy 输入 + 更新元数据 + 返回 graph |

### 3.3 OOM 保护

Prefill graph capture 被包裹在 `try-catch` 中。GPU 内存不足时清空
`compiled_map_prefill_`，自动降级为 eager prefill，不影响服务可用性。

## 4. 依赖关系

本改动依赖 InfiniCore 的 **MubinGraphOperator**（InfiniCore commit
`231a38c7` / `f937851d`）。该组件使 `mha_varlen_mubin_()` 在 graph
recording 时被正确记录为 GraphOperator，replay 时通过 `run()` 调用
`execute_mubin()`，确保 MUBIN attention 在 graph 内正确执行。

## 5. 已知限制与后续优化

| # | 限制 | 影响 | 建议方案 |
|---|---|---|---|
| 1 | Replay 路径的 D2H/H2D 元数据拷贝 | 每次 replay 增加约 0.3-1ms | 改用 `bind_host_int_array`（decode 已用此机制） |
| 2 | Bucket padding 浪费 | 513 token 会 pad 到 1024（2x 浪费） | 增加更多 bucket 或使用 PIECEWISE 模式 |
| 3 | 单一 max_batch_slots 上限 | 超过 128 请求的 prefill 走 eager | 提高上限或动态管理 |
| 4 | 首次 graph capture 增加初始化时间 | 每个 bucket 增加 ~2 秒（MATE bootstrap） | 惰性 capture（首次使用时） |

## 6. 早期测试结果

以下记录的是请求总时间，包含首次初始化等影响。表中的加速倍数不能用于估算预热后的持续吞吐。

环境：Moore S5000 80GB，MUSA 5.2.0，Qwen3-8B bf16，TP=1，GPU 1

| 测试 | total_time | 说明 |
|---|---:|---|
| Eager prefill（基线） | 4261 ms | 52 token 生成 |
| **Prefill graph** | **2374 ms** | **1.8x 加速** |
| 短 prompt（4 token） | 795 ms | vs eager 3028ms，3.8x |
| Batch=2 | 832 ms | +4%（近零开销） |
| Batch=4 | 745 ms | -7%（高效批处理） |
| 输出正确性 | ✅ | 单请求 & 多请求均验证通过 |
| OOM fallback | ✅ | try-catch 正确降级 |

## 7. 当前配置

默认无需配置桶。即使启用图编译，Prefill 也按普通前向执行，Decode Graph 保持独立。如果启动环境继承了旧的桶列表，可在启动服务前清空 `INFINILM_PREFILL_BUCKETS`。

完整配置规则见[当前默认行为](prefill-graph-default-off.md#默认行为)。
