# Moore Qwen3 方案 D · 融合 Q/K RMSNorm、RoPE 和 KV Cache 写入

**方案 D 默认关闭。** 在 Moore97 的 Qwen3-8B 单机历史对照中，D 相比方案 C 在 12 档普通服务负载中有 11 档输出吞吐提高，增幅中位数为 0.84%。收益最大的是 4096 个输入 token、并发 16，吞吐从 107.59 提高到 110.01 tok/s（+2.25%）。独立引擎按输入长度降序运行时曾在退出阶段崩溃，根因尚未确定。建议保留 C 作为默认路径，按进程选择 D。

## 每层如何写入 KV

| 环节 | 方案 C（基线） | 方案 D（本次优化） |
|---|---|---|
| QKV 投影后 | 融合 Q/K RMSNorm 与 RoPE，输出独立 Q、K | 在同一次调用中输出 Q、K，并将旋转后的 K 和原始 V 写入缓存 |
| Flash Attention 更新缓存 | `update=true`，执行 `paged_caching_` | 仅当本层融合写入成功时传 `update=false`，跳过 `paged_caching_` |
| 无前缀 Prefill 注意力 | 使用本批 Q、K、V | 仍向 `mha_varlen_mubin_` 提供本批 Q、K、V |
| Decode | 由后端更新 KV | 保留原流程 |

1. `csrc/models/qwen3/qwen3_attention.cpp` 在 `forward_paged_` 中确认设备为 Moore、合并的 cos/sin 位置表已就绪、`prefill_no_prefix` 为真且 Q/K 的 `eps` 相等。满足条件时先尝试 D。
2. `csrc/layers/attention/backends/attention_layer.cpp` 取出当前层的 `kv_cache_vec[layer_idx_]` 和本批 `slot_mapping`。仅对 Flash Attention 的连续 BF16 缓存 `[2, num_blocks, block_size, 8, 128]` 分别创建 K、V 的二维视图 `[num_blocks × block_size, 1024]`。直接使用原始 BSHD 存储，无需复制或转置。
3. InfiniCore 的 `try_vllm_qk_rope_cache` 在同一设备上检查形状、步长、对齐和类型。当前支持全维 NeoX 文本旋转，每卡 Q 为 `[T, 32, 128]`，K、V 为 `[T, 8, 128]`。`T` 为本批总 token 数。连续 INT64 向量 `slot_mapping[T]` 给出物理槽位 `block_id × block_size + offset`。负槽位跳过写入，调度器负责保证有效槽位不越界且互不冲突。
4. `AttentionLayer::forward(..., bool update = true)` 将本次调用的标志传给 Flash Attention。`csrc/layers/attention/backends/flash_attn.cpp` 中的 `do_kv_cache_update` 始终返回 K/V 缓存视图，仅在 `update` 为真时调用 `paged_caching_`。这使每层 Prefill 少一次独立写入调用，其他批次仍会更新缓存。

条件不满足或缺少 D 入口时，先尝试 C。C 也不可用时，按原来的分立算子计算 Q/K。两条回退路径均保留独立的缓存写入。外部内核一旦开始执行，异常直接上报，避免部分写入后重复执行。

## 动态链接与开关

InfiniLM 依赖配套的 InfiniCore 提交 `5e7fc3414e72b42dabe6f004494dee774b8d5a33`。先更新 InfiniCore 头文件和 `libinfinicore_cpp_api.so`，再编译 InfiniLM。InfiniCore 同时启用 `moore-gpu`、`aten` 和 `flash-attn` 时，现有 xmake 配置会定义 `ENABLE_MOORE_MATE_FLASH_ATTN`，链接 `tvm_ffi` 与 `dl`。未启用该宏时，两个融合接口均返回 `false`。

`src/infinicore/ops/moore/vllm_qk_rope.cc` 读取可信插件的绝对路径，通过 `dlopen(path, RTLD_NOW | RTLD_LOCAL)` 加载一次，保持句柄常驻。两个入口分别通过 `dlsym` 解析并缓存。

| 模式 | 可用性检查 | TVM FFI 导出符号 |
|---|---|---|
| C | `vllm_qk_rope_available()` | `__tvm_ffi_sgl_musa_fused_qk_rmsnorm_mrope` |
| D | `vllm_qk_rope_cache_available()` | `__tvm_ffi_sgl_musa_fused_qk_rmsnorm_mrope_cache_out` |

`src/infinicore/nn/rope.cc` 在任一入口可用且旋转配置匹配时准备共享的 BF16 cos/sin 表。适配层通过 DLPack 视图传递张量，借助 `TvmStreamGuard` 在 InfiniCore 当前流上调用 `InvokeExternC`，随后恢复原流。选择 `cache_out` 是为了同时取得供注意力使用的独立 K 输出。两种模式使用同一份外部 vLLM MUSA 插件，无需启动 vLLM 服务。两个仓库都不包含该外部内核源码或二进制。

在 Moore97 容器中启用 D 时，在创建模型前设置以下变量。更改配置后需重启服务进程。

```bash
export INFINICORE_MOORE_QK_ROPE_SO=/root/.infini/lib/vllm_musa_norm_qk_mrope.so
export INFINICORE_MOORE_QK_ROPE_CACHE=1
export INFINILM_PREFILL_BUCKETS=''
```

- **切回 C** 可保留插件路径，将 `INFINICORE_MOORE_QK_ROPE_CACHE` 设为 `0` 或取消该变量。只有字符串 `1` 启用 D。
- **同时关闭 C 和 D** 可显式设置 `INFINICORE_MOORE_QK_ROPE_SO=''`。Moore97 本机的 `run_server.sh` 在未设置路径时会代填默认值，直接启动 Python 服务需自行指定插件路径。
- **Prefill Graph** 独立控制。本次历史对照始终关闭 Prefill Graph。**Moore97 物理 2 号卡不可用。**

## 方案 C 与 D 的历史性能对比

2026-12-17 在 Moore97 的 MTT S5000 物理 5 号卡上测量。Qwen3-8B BF16、TP1、完整 FFN、Flash Attention、页长 256，每批最多 16,384 个 token。C 与 D 使用同一构建，按 C、D、D、C 顺序切换进程。基线 C 已融合 Q/K RMSNorm 和 RoPE，以下百分比衡量增加 KV 写入融合后的变化，按未舍入数据计算。本次提交仅整理已有记录，未重新测试。

### 完整 Prefill 前向

采用 Eager 模式，每个进程每档预热 3 次、同步计时 12 次，合并两轮共 24 次取中位数。时间包含引擎采样。输入吞吐等于整批输入 token 数除以前向耗时。

| 输入 token × 请求数 | C 前向 ms | D 前向 ms | C 输入 tok/s | D 输入 tok/s | 吞吐变化 | 两轮各自变化 |
|---|---:|---:|---:|---:|---:|---:|
| 512 × 7 | 192.383 | 188.087 | 18,629.5 | 19,055.1 | +2.28% | +2.90% / +1.38% |
| 2048 × 8 | 872.117 | 871.972 | 18,786.5 | 18,789.6 | +0.02% | +0.04% / −0.002% |
| 4096 × 4 | 928.980 | 908.114 | 17,636.5 | 18,041.8 | +2.30% | +2.36% / +2.72% |

**退出异常及样本选择。** 独立引擎按 4096、2048、512 降序测试时，D 的首次运行和两次补测都完成了前向，随后在进程退出的 `Runtime::~Runtime()` → `musaStreamDestroy` 阶段发生段错误。同顺序的 C 正常退出。为保持配对，整个降序组均已排除。表中只使用按 512、2048、4096 升序且正常退出的两对进程（`c1/d1` 和 `d3/c3`）。两轮采样 token 一致。退出故障尚未定位。

### 普通 HTTP 服务

关闭前缀缓存，启用 Decode Graph，每个进程先预热。每档每轮发送 `max(8, 3 × 并发数)` 条流式请求，忽略 EOS，固定输出 32 个 token。第二轮反向遍历负载。两组各 552 条计时请求，校准和预热不计入。

输出吞吐为两轮输出 token 总数除以各轮从首个请求发出到最后一个完成的时长之和。首字延迟（TTFT）从客户端发出请求计至收到首个非空文本片段，包含排队和传输。P50 和 P95 合并两轮样本计算。箭头均表示 C → D。

| 输入 token | 并发 | 输出 tok/s | 吞吐变化 | 两轮分别变化 | TTFT P50 (ms) | TTFT P95 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 66.46 → 66.36 | -0.15% | -0.19% / -0.11% | 35.2 → 34.8 | 37.3 → 39.4 |
| 512 | 4 | 218.78 → 219.54 | +0.35% | +0.99% / -0.29% | 119.8 → 117.3 | 123.7 → 122.5 |
| 512 | 8 | 346.96 → 348.75 | +0.51% | +0.95% / +0.08% | 226.6 → 221.4 | 230.3 → 228.2 |
| 512 | 16 | 505.53 → 512.98 | +1.48% | +2.10% / +0.85% | 393.0 → 362.2 | 459.5 → 445.8 |
| 2048 | 1 | 50.44 → 50.76 | +0.65% | +0.74% / +0.56% | 120.7 → 118.2 | 124.0 → 120.1 |
| 2048 | 4 | 129.65 → 130.77 | +0.86% | +1.05% / +0.68% | 454.4 → 448.6 | 464.9 → 453.7 |
| 2048 | 8 | 164.94 → 166.86 | +1.17% | +0.80% / +1.53% | 908.0 → 893.7 | 918.6 → 900.4 |
| 2048 | 16 | 200.89 → 202.52 | +0.81% | +0.61% / +1.01% | 1022.6 → 1010.2 | 1791.4 → 1773.2 |
| 4096 | 1 | 37.79 → 37.93 | +0.37% | +0.63% / +0.11% | 248.5 → 245.4 | 258.8 → 252.6 |
| 4096 | 4 | 81.67 → 82.46 | +0.97% | +1.51% / +0.44% | 944.2 → 928.3 | 972.0 → 951.2 |
| 4096 | 8 | 95.02 → 96.24 | +1.29% | +1.48% / +1.10% | 1192.9 → 1170.3 | 1881.7 → 1865.7 |
| 4096 | 16 | 107.59 → 110.01 | +2.25% | +2.30% / +2.20% | 2131.5 → 2072.4 | 3747.8 → 3650.1 |

按这 12 档的固定工作量合计，两组各输出 17,664 个 token，总计时时长从 130.07 s 降到 128.64 s，吞吐提高 1.11%。10 档两轮均提高，512 × 1 略有回退，512 × 4 两轮方向不一致。4096 × 16 的 TTFT P50 缩短约 59 ms，P95 缩短约 98 ms。D 仍需写入 K/V 并输出独立 K，节省的是一次独立调度和部分中间读取。只有两轮数据，完整前向或服务的差值不能直接归因于某个内核，也不能外推到跨机 PD。

## 历史正确性与调用计数

- **调用次数**　独立普通服务对 512、2048、4096 三档各请求一次，每次生成 8 个 token。计数进程额外关闭 Decode Graph，未参与计时。三个请求的 108 层 Prefill 均命中对应融合入口。独立 PagedCaching 调用由 C 的 108 次降为 D 的 0 次，Decode 两组均为 756 次。
- **缓存内容**　9 组数据覆盖 1 至 16,384 个 token、随机槽位、页边界和负槽位。缓存 K 与 D 输出的 K、缓存 V 与原始 V 逐元素一致，未写区域保持原值。两种模式的 Q/K 合并张量最大相对 L2 误差约为 1.61 × 10⁻⁵，存在细微数值差异。
- **服务输出**　52 对正确性请求的原始输出完全一致，两组各 51 个固定答案全部正确。三档长输入并发关键词复述均为 16/16。另有 552 对计时请求的输出逐条一致。8 个普通服务进程均记录了正常关闭。

Moore97 容器的历史归档位于 `/workspace/moore-qkd-20261217/`。`prefill.csv`、`summary.csv` 和 `rounds.csv` 保存前向及服务数据，`probe.log`、`check.log`、`report.log` 分别记录调用次数、缓存核验和配对结果。退出异常见 `d2.direct.log`、`d2.retry1.log` 和 `d2.retry2.log`。已纳入的第二对前向进程见 `same.log`。
