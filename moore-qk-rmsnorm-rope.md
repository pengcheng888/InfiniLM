# Moore Qwen3 方案 C · 融合 Q/K RMSNorm 与 RoPE

**Moore97 的 Qwen3-8B 历史对照中，开启方案 C 后，完整 Prefill 前向的输入吞吐提高 8.68%～13.81%，普通 HTTP 服务的输出吞吐提高 1.63%～8.39%。** 服务提升最大的一档是每请求输入 2048 个 token、并发 16，输出吞吐从 185.16 提高到 200.69 tok/s，首字延迟中位数缩短约 128 ms。

方案 C 只融合 Q 和 K 的归一化与旋转。V、注意力计算和 PagedCaching 的 KV 写入均保持原流程。无需启动 vLLM 服务，两个仓库都不包含外部内核源码、目标文件或共享库。

## 每层如何执行

[Qwen3Attention::forward_paged_](csrc/models/qwen3/qwen3_attention.cpp) 在 QKV 投影后将批内请求展平为 `T` 个 token。原路径分别对 Q、K 执行 RMSNorm，再分别对两者应用 RoPE。满足条件时，这四次算子调用合为一次外部调用。Qwen3-8B 共 36 层，因此每批这部分的调用从 144 次减少到 36 次，并省去归一化中间结果的一次写出和一次读回。

| 组件 | 作用 |
|---|---|
| InfiniLM · `csrc/models/qwen3/qwen3_attention.cpp` | 仅对 Moore 分页注意力中 `prefill_no_prefix` 为真的文本 Prefill 尝试融合。要求已有合并位置表，且 Q、K 的 `eps` 相同。 |
| InfiniCore · `include/infinicore/nn/rope.hpp` 和 `src/infinicore/nn/rope.cc` | 插件可用且为头维 128 的全维 GPT-NeoX 文本旋转时，初始化共享的 BF16 `[max_seq_len, 128]` 表，每行依次为 64 个 cos 和 64 个 sin。保留分立的表，供普通路径使用。 |
| InfiniCore · `include/infinicore/ops/vllm_qk_rope.hpp` 和 `src/infinicore/ops/moore/vllm_qk_rope.cc` | `vllm_qk_rope_available()` 检查插件。`try_vllm_qk_rope()` 验证输入并在当前流上调用插件，成功后将 Q、K 替换为独立输出。 |

算子按**每卡实际形状**判断。Q 为 `[T, 32, 128]`，K 为 `[T, 8, 128]`，两个权重均为 `[128]`。Q、K、权重和位置表须为同卡 BF16，地址按 16 字节对齐。Q/K 头内连续，行步长可为投影切片的 6144 个元素。位置索引为同卡连续 INT64 向量。适配层借用原张量地址和步长构造 DLPack 视图，将一维位置索引按步长 `[0, 1]` 广播成 `[3, T]`，以 `(64, 0, 0)` 表示纯文本旋转。无需复制三份位置数据。

Decode、命中前缀缓存的批次以及不满足上述条件的输入都走原有算子。静态注意力路径不变。方案 C 可独立于 [Prefill Graph](prefill-graph-default-off.md) 使用，后者默认关闭。

## 动态链接和部署

1. **先更新 InfiniCore，再构建 InfiniLM。** 配套 InfiniCore 提交为 `865e06bf8a7adae566fc33e58c3006fe25e51d9c`。使用配套的头文件和 `libinfinicore_cpp_api.so` 编译、运行 InfiniLM。InfiniCore 的 `moore-gpu`、`aten` 和 `flash-attn` 同时启用时，已有 xmake 配置定义 `ENABLE_MOORE_MATE_FLASH_ATTN`，链接 `tvm_ffi` 和 `dl`。未启用该宏时，融合接口返回 `false`。
2. **选择兼容的外部库。** Moore97 使用 `/root/.infini/lib/vllm_musa_norm_qk_mrope.so`。来自 Moore96 的 vLLM MUSA JIT 原库依赖 `libmusart.so.5`，Moore97 容器的 MUSA 4.3.6 提供 `libmusart.so.4`。历史验证使用原始 `norm_qk_mrope.musa.o` 在 Moore97 重新链接，保留外部二进制形式。其他环境需单独确认运行时和 TVM FFI 兼容性。
3. **在创建模型前指定可信共享库的绝对路径。** 首次查询时，InfiniCore 调用 `dlopen(path, RTLD_NOW | RTLD_LOCAL)`，再用 `dlsym` 解析 `__tvm_ffi_sgl_musa_fused_qk_rmsnorm_mrope`。解析结果在进程内缓存，成功后保持库常驻。`TvmStreamGuard` 将 TVM 流切到 InfiniCore 当前流，`InvokeExternC` 调用完成后恢复原流。此处不调用带 KV 写入的 `cache_out` 入口。

直接启动服务前，按需选择以下一条命令。修改后须重启服务进程。

```bash
# 开启方案 C
export INFINICORE_MOORE_QK_ROPE_SO=/root/.infini/lib/vllm_musa_norm_qk_mrope.so
```

```bash
# 关闭方案 C
export INFINICORE_MOORE_QK_ROPE_SO=''
```

InfiniCore 在变量未设置或为空时使用分立算子。Moore97 本机的 `run_server.sh` 在变量未设置时会代填 `$INFINI_ROOT/lib/vllm_musa_norm_qk_mrope.so`，显式空值可关闭融合。该脚本由 Git 忽略，其他部署需自行设置变量。**Moore97 物理 2 号卡不可用。**

相对路径、加载失败或缺少入口符号时，适配层打印诊断并返回 `false`，InfiniLM 随即执行原路径。输入布局不兼容也会返回 `false`。进入外部算子后发生的执行异常会向上传递。`/proc/<pid>/maps` 可核对已加载的文件，判断具体批次是否调用还需查看入口调用记录。

<details>
<summary>Moore97 历史重链接命令和插件校验值</summary>

在已有的 vLLM MUSA JIT 目标文件所在目录执行，以下命令生成独立的输出文件。已有兼容插件时可直接指定其路径。

```bash
T=/usr/local/lib/python3.10/dist-packages/tvm_ffi
g++ norm_qk_mrope.musa.o -shared -L"$T/lib" -ltvm_ffi \
    -L/usr/local/musa/lib -lmusa -lmusart -Wl,-rpath,"$T/lib" -Wl,-z,defs \
    -o vllm_musa_norm_qk_mrope_rt4.so
```

Moore97 已安装插件的 SHA-256 为 `7c4722dcc31b4dc0fc30daa3742b605a00413dee75de96294f1cad17c701209c`。

</details>

## 历史性能对照

以下数据来自 2026-12-17 的 Moore97 单机记录，使用 MTT S5000、Qwen3-8B BF16、TP1 和完整 FFN。每组都在同一构建上只切换方案 C，按未舍入数据计算吞吐增幅。各表的箭头均为**关闭 → 开启**。本次提交沿用历史数据，未重新测试。

### 完整 Prefill 前向

物理 3 号卡，Eager，无前缀命中。每档每进程预热 3 次，计时 8 次，每种状态两轮共 16 次取中位数。耗时包含引擎采样，输入吞吐等于整批输入 token 数除以前向耗时。比较使用正常退出的同一候选构建，已排除旧安装在退出时出现 `musaStreamDestroy` 异常的三次记录。

| 每请求输入 token 数 | 批量 | 前向耗时 (ms) | 输入吞吐 (tok/s) | 吞吐提升 |
|---:|---:|---:|---:|---:|
| 512 | 7 | 207.65 → 190.66 | 17,260 → 18,798 | +8.91% |
| 2048 | 8 | 992.20 → 871.78 | 16,513 → 18,794 | +13.81% |
| 4096 | 4 | 1015.38 → 934.29 | 16,136 → 17,536 | +8.68% |

早期分项计时中，2048 × 8 时 36 层分立 Q/K RMSNorm 与 RoPE 共用 143.13 ms，占完整前向的 14.43%。历史记录没有同口径的方案 C 融合内核独立计时。上表 120.42 ms 的节省是整批前向的差值，不能据此反推单个内核的加速倍数。

### 安装后的普通 HTTP 服务

物理 5 号卡，启用 Paged Attention 和 Decode Graph，关闭前缀缓存和 Prefill Graph。每批最多 16,384 个 token，每请求固定输出 32 个 token。按关、开、开、关的顺序重启并预热服务，每轮每档请求数为 `max(8, 3 × 并发数)`。共 1,104 个计时请求，开关各 552 个。

输出吞吐为两轮总输出 token 数除以两轮各自从首个请求发出到最后一个完成的时长之和。首字延迟（TTFT）从客户端发送请求计至收到首个非空文本片段，包含排队和传输。P50 和 P95 合并两轮请求计算。

| 输入 token 数 | 并发 | 输出吞吐 (tok/s) | 吞吐提升 | TTFT P50 (ms) | TTFT P95 (ms) |
|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 64.50 → 65.99 | +2.31% | 39.6 → 35.6 | 50.3 → 46.5 |
| 512 | 4 | 214.29 → 217.94 | +1.71% | 131.3 → 121.5 | 132.8 → 124.8 |
| 512 | 8 | 337.95 → 346.41 | +2.50% | 243.6 → 226.5 | 251.2 → 230.3 |
| 512 | 16 | 489.07 → 506.22 | +3.51% | 489.5 → 392.6 | 496.0 → 454.8 |
| 2048 | 1 | 49.58 → 50.38 | +1.63% | 130.7 → 119.9 | 134.9 → 122.6 |
| 2048 | 4 | 124.08 → 129.01 | +3.97% | 497.1 → 458.1 | 507.3 → 463.4 |
| 2048 | 8 | 155.59 → 165.25 | +6.21% | 999.8 → 904.6 | 1004.8 → 914.1 |
| 2048 | 16 | 185.16 → 200.69 | +8.39% | 1152.9 → 1024.5 | 2015.1 → 1799.2 |
| 4096 | 1 | 36.80 → 37.60 | +2.19% | 269.9 → 250.7 | 276.2 → 258.6 |
| 4096 | 4 | 77.59 → 81.69 | +5.29% | 1027.0 → 944.3 | 1038.8 → 953.5 |
| 4096 | 8 | 89.44 → 94.63 | +5.80% | 1298.5 → 1201.2 | 2052.4 → 1889.7 |
| 4096 | 16 | 100.30 → 106.36 | +6.04% | 2323.3 → 2173.2 | 4091.2 → 3789.9 |

两轮中 12 档的输出吞吐均有提升。2048 × 16 的 TTFT P50 降低 11.14%。4096 × 16 的输入合计 65,536 个 token，至少需要四批，启用融合后 TTFT P95 仍约 3.79 秒。方案 C 只缩短 Prefill 的一部分，服务吞吐还受排队和 Decode 影响。结果仅覆盖上述两轮单机负载，不能直接外推到跨机 PD。

## 正确性和数据来源

- 独立计数进程记录到 1,188 次成功的外部调用，符合 3 档 × 11 次 × 36 层的预期。该进程未参与性能统计。
- 7 组算子对照中，Q/K 最低余弦相似度为 0.999995141，最大相对 L2 误差为 0.0031206。BF16 舍入存在差异，无法保证逐位相同。
- 上述普通服务配置下，开关两组的 52 对正确性请求原始输出全部一致，双方各 51 个固定答案全部正确。552 对计时请求输出也一致。另一次开启 Prefill Graph 的长输入并发对照中，两组均出现过答错，未将该配置纳入性能表。

Moore97 容器中的历史归档位于 `/workspace/moore-qkc-20261217/`，其中的路径均相对于该目录。

| 记录 | 内容 |
|---|---|
| `InfiniCore.patch`、`InfiniLM.patch` | 与本次提交对应的方案 C 代码差异 |
| `records/verify.log`、`records/abi.log`、`records/trace1.log` | 完整前向、数值误差与外部调用计数 |
| `installed-ab/decode_graph/summary.csv`、`installed-ab/decode_graph/rounds.csv` | 服务汇总与分轮结果 |
| `installed-ab/verify_service.log` | 正确性与计时请求的输出比对 |
