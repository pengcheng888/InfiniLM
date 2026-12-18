# MetaX49 双卡 PD 机会式中继设计与测试方案

**2026-12-18 修订**　初稿日期为 2026-12-17。本文对应 MetaX49 的 `wangpengcheng_metax:/workspace_v0.2.9/InfiniLM-v0.2.9`，分支 `pd-v0.2.9-v1`，基线 `d2a9518` 加当前工作树中的中继实现、清理和 P0、P1 修复。仅检出该提交无法复现本文版本。适用范围为动态调度器、同机双卡、1P1D、TP1、DP1。静态调度器不在 PD 支持范围内。

**核心策略**　代理在派发前检查所选 P 的在途请求。P 忙时，本次走普通 PD，由 D 从第一个 token 开始输出。P 空闲且请求满足准入条件时，P 在 Prefill 后登记异步传输，并在等待 Prompt KV 写完的过程中生成和输出正文。写入完成、新 Prefill 到来或达到上限都可以结束 P 段。D 需要续写时，先用已收到的 Prompt KV 和 P 的输出 ID 补算，再从下一个 token 接续。

**验证结论**　当前实现已通过 25 项 CPU 测试和 63 个正常双卡请求。两项直连故障用例按预期报错。真实传输下的高并发性能收益尚待同版本配对测试。生产默认值仍为关闭。

[调度与交接技术分析](METAX_METAX_PD_TECH_ANALYSIS_20261218.md) · [过程记录](METAX_METAX_PD_RELAY_PROCESS_RECORD.md)

## 1　配置、准入与预算

### 1.1　当前开关

| 环境变量 | 默认值 | 当前作用 |
|---|---|---|
| `INFINILM_PD_RELAY_ENABLE` | `0` | 代理、P、D 分别解析。接受 0、1、true、false，忽略大小写。开启后使用机会式中继 |
| `INFINILM_PD_RELAY_MAX_TOKENS` | `128` | P 的输出硬上限 H，正整数。未设或空值使用默认值。非法值导致配置解析失败 |
| `INFINILM_MOONCAKE_KV_TRANSFER_BYPASS_DELAY_MS` | 未设置 | 未设、空值或 none 走真实写入。正整数让 P 的发送线程睡眠指定毫秒并模拟成功，0 无效。仅用于隔离测试 |
| `INFINILM_MOONCAKE_GET_FINISHED_MODE` | D 启动脚本为 `lock_snapshot` | 可切换 `legacy` 复核接收轮询。两者都一次取走接收完成集合和失败子集 |

中继只读取前两项策略参数。初稿的 32 token 续配步长已取消。`INFINILM_PD_RELAY_TOKENS`、`INFINILM_PD_RELAY_DECODE_STEPS` 和 `INFINILM_PD_RELAY_POLICY` 不参与当前调度。`INFINILM_TEST_KV_WRITE_DELAY_MS` 没有对应实现。

以下配置适用于真实 KV 测试。代理和两个推理进程启动前均应使用同一份代码和配置。

```bash
export INFINILM_PD_RELAY_ENABLE=1
export INFINILM_PD_RELAY_MAX_TOKENS=128
export INFINILM_MOONCAKE_GET_FINISHED_MODE=lock_snapshot
unset INFINILM_MOONCAKE_KV_TRANSFER_BYPASS_DELAY_MS
unset INFINILM_FORWARD_BYPASS_DELAY_MS
```

### 1.2　代理如何选路

1. 启动时，代理检查 P 的 `/health`，从 bootstrap 的 `/query` 获取 rank 与 engine_id 映射，再检查每个 D 的 `/health`。就绪前生成接口返回 HTTP 503。启用中继的 D 通过响应头 `X-InfiniLM-Default-Max-Tokens` 公布有效的默认输出上限。代理按 D 实例保存，变更服务默认值后需重新握手。当前握手不会自动核对三端的 H、全部协议能力、模型和模板。
2. 代理轮询选择 P 实例及 rank、D 实例，再决定本次能否中继。中继开关开启、请求为流式、能确定全局预算 L、所选 P rank 无在途请求，四项同时满足才走中继。未指定长度且缺少有效默认值时走普通 PD。开启 `INFINILM_TIMING` 的推理服务要求流式请求，非流式兼容测试需关闭 timing。
3. 开启中继时，每个代理进程按 P 实例及 rank 维护一个 `PrefillAdmission`。在派发前同步检查并占位，普通请求也占位。P 任务结束即释放，中继任务包含交接 POST 处理，无需等 D 生成完。此计数看不到其他代理、设备利用率及尚未排空的 KV 写入。
4. 若新请求在已有中继期间到达，代理可以把新请求派为普通 PD。P 发现等待队列非空时，让原请求提前交接，已输出的正文仍属于原请求。两种决策发生在不同阶段。

### 1.3　输出归属

| 符号 | 定义 |
|---|---|
| N、S | 模板处理后的 Prompt token 数和每个 KV 块容纳的 token 数。本次 S=256 |
| L | 所选 D 对该请求生效的总输出预算，包含 P 和 D 的全部生成 token |
| H、C | 配置的中继上限 H，本次 P 上限 C=min(H,L) |
| K | P 已提交的生成 ID 数，含 Prefill 采出的 T1。成功中继通常在 P 上执行 K−1 次单 token Decode |

启用中继的流式请求依次选择第一个非空值，优先级为 `max_tokens` → `sampling_params.max_tokens` → `max_new_tokens` → `sampling_params.max_new_tokens` → 所选 D 默认值。显式值必须是正整数，布尔值、零或负数返回 HTTP 400。当前预算解析不读取 `max_completion_tokens`。中继派发时 P 使用 `max_tokens=C`、`kv_transfer_params.relay_user_limit=L`，D 使用 `max_tokens=L`。

| 场景 | P 实际提供 | D 如何处理 |
|---|---|---|
| 普通 PD | 跳过 Prefill 采样，负 ID 仅作内部哨兵 | 取得可信 KV 后输入最后一个 Prompt token，采出 T1 |
| H=1、L=320 且获准中继 | K=1，仅 T1，无额外 Decode | 补 1 个位置，采出 T2。若希望 Prefill 后最多再做一次 Decode，可设 H=2 |
| H=128、L=320，T7 后主动让出 | K=7，无需等到 32 | 即使 ID 先到，也要等 KV 成功后才补算并生成 T8 |
| H=32、L=320，P 用完 C | K=32，含 31 步 Decode | 先补 32 个位置并生成 T33，再做 287 步，合计输出 320 个 |
| H=128、L=192，传输慢且无新 Prefill | 最多 K=128 | 若 K=128，补算后还需输出 64 个，含 T129 |
| 用户省略长度，D 默认 L=1 | C=1、K=1 | 预算耗尽，结束用户流，D 无新 token |

表中除实测另有说明外均为事件示例。H 只规定上限，K 随写入、调度压力和自然结束变化。没有必须先生成 32 个 token 的阶段。

## 2　数据流和调度

```text
用户 ──HTTP/SSE── 代理 ──并发派发──┬── P  计算 Prompt、采样 T1、登记原始 Prompt 块
                                  └── D  分配目标块、向 P 发起 Mooncake 拉取
P ═══════════════════════ Prompt KV 写入 D 的未命中块 ═══════════════════════▶ D
P ──正文 SSE──▶ 代理 ──▶ 用户                  T1 … TK 中可见的正文
P ──最终帧────▶ 代理 ──一次 HTTP POST──▶ D     K 个 ID、停止原因及文本边界
D ──正文 SSE──▶ 代理 ──▶ 用户                  非终态时从 T(K+1) 开始
```

D 发起拉取控制请求，P 根据 D 的目标块表执行写入。代理不搬运 KV。中继只增加一次交接 POST，沿用 Mooncake 原有控制通道，不新增 D→P 的中继就绪通知。需要续写时，P 已生成的 K 个 token 对应的 KV 由 D 重建，无需追加传输它们的 KV。

### 2.1　P 的采样、发布与停止

- 普通 P 收到 `do_remote_decode=True` 和 `max_tokens=1`，跳过采样。中继 P 额外收到 `pd_relay=True`，恢复正常采样。调度器分开组织两类 Prefill 批。
- `LLMEngine.step` 先执行前向并处理连接器结果，在该次 Prefill 返回后调用 `maybe_publish_relay_prompt_kv`。该函数在 Prompt 块齐全时复制 `block_table[:ceil(N/S)]` 的块号并登记一次。实际写入还需等待连接器处理元数据、D 的目标块表和发送线程可用。
- P 沿用 `waiting_queue` 和 `running_queue`，另用 `relay_active_requests` 追踪活跃请求。没有单独的 `relay_ready` 轮转队列。等待队列为空时，中继可逐步 Decode。检测到新 Prefill 时，`_yield_relay_to_prefill` 先处理运行中的中继，通过连接器空步和 `relay_seal_pending` 有序送出终帧，再开始后续 Prefill。
- 发送成功由 `update_from_output` 置 `relay_write_done`，在调度或前向结果处理边界生效。已观察到写成功时不再为该请求调度下一步。当前不可撤销的步可提交一次结果。若同时看到新 Prefill，优先记录 `write_done`。仅有排队压力时记录 `yield_prefill`。发送失败单独处理，不能伪造写成功。
- 预算耗尽、EOS、停止串也能结束 P 段。代码没有在传输线程中抢占 GPU、立即撤销已选行或直接提交终帧。物理写返回与调度器观察到事件之间可能有间隔。验收时以调度器首次观察到完成事件的步骤为准。

### 2.2　D 的等待、补算与续写

D 将等候远端 KV 的请求放在 `remote_kv_requests`，状态为 `WAITING_FOR_REMOTE_KVS`。交接可以早于 D 生成请求登记，也可以晚于 KV 到达。

| D 当前看到的事件 | 动作 |
|---|---|
| 仅收到 KV 成功 | 中继继续等 ID。普通 PD 可进入常规 Decode |
| 仅收到合法非终态交接 | 等待 KV 结果，禁止提前使用目标块 |
| 合法非终态交接且 KV 成功 | 消费交接、解除等待预留，准备一次 Extend，进入 `extend_ready` |
| 已收到合法终态交接 | 无需补算。D 可先结束用户流，块回收另按接收状态处理 |
| 绑定或预算矛盾，或仍需续写时接收失败 | 中继报错，禁止从头生成。普通 PD 的接收失败处理见第 4 节 |

普通 D 的逻辑已计算长度最多为 N−1，中继 D 在成功接收后可用到 N。物理传输均按 D 未命中块后缀计算。例如 N=528，已命中前 512 个 token，两条路径都可能拉取 1 个尾块，逻辑边界分别为 527 和 528。若 K=16，中继 D 在位置 528…543 输入 T1…T16。这里的 16 个中继 ID 与 Prompt 尾部的 16 个 token 是两段不同的输入。

1. `_prepare_relay_extend` 将完整 K 个 ID 导入生成序列，恢复文本边界。调用一基接口 `append_slots(block_table, N+1, K)` 为位置 N…N+K−1 分配 slot。
2. 补算批标记 `is_prefill=True`、`is_extend=True`。处理器读取 `relay_extend_ids`，使用 varlen Prefill 路径，已有长度 N，处理后总长度 N+K。每条序列只在最后位置采出 T(K+1)，它计入剩余 L−K。无需重新分词，不向用户重放已输出的 K 个 ID。
3. 有可调度的普通 Prefill 批时仍先处理该批。进入补算与 Decode 选择阶段后，若两者都可运行，交替选批。只有补算时可以连续执行。补算按就绪映射顺序取最多 `min(4,max_batch_size)` 条，总 K 的软预算为 `min(128,max_num_batched_tokens)`。首条可单独越过 128，超过引擎硬限制则报错。

### 2.3　容量计算与公平性

`can_accept_request` 按 `ceil((N−本地已命中长度+本端输出预算)/S)` 估算新请求所需块。普通 P 预算为 1、中继 P 为 C、D 为 L。还计入运行中请求、`pending_kv_decode_blocks`、补算就绪请求的剩余需求和本批已准入请求的额外预留。等待请求离开映射时扣回预留。补算就绪项只追加尚缺的块预算。

初稿的 P 端 1∶4、D 端 4∶1 固定轮换和 Prefill 分块限额都未采用。持续高压下可能很少有请求获得中继机会，已获准的请求也可能在 K=1 就交接。分析时分别统计准入比例、让出原因和停顿，不能用低 K 单独判定调度饥饿。

## 3　交接协议和文本连续性

### 3.1　两条 SSE 流与一次 POST

代理为一次请求生成 `cmpl-…` 标识，两端共用 `X-Request-Id` 和 `xfer-{request_id}`。中继路径并发运行 `pump_producer` 与 `pump_decode`。P 的正文帧带 `relay_seq` 和 `relay_token_id`。序号从 0 开始，随实际生成位置递增。没有可见文本的位置可能没有正文帧，所以序号允许跳跃。

P 的最终帧携带 `relay_handoff` 和完整 ID 列表。代理校验请求 ID、版本、K、上限、停止原因及已出现序号对应的 ID。对用户只转发去掉 `relay_*` 字段的正文，P 的内部 length 不直接终止用户流。代理将交接发送给本次选中的 D，路径为 `POST /internal/pd/relay/handoff`。当前 POST 设置 `timeout=10.0`，没有自动重试循环。

| 字段 | 用途与检查 |
|---|---|
| `version`、`request_id`、`transfer_id` | 协议版本为 1。D 按请求 ID 登记，调度器核对传输标识 |
| `prompt_len` | 非异常交接要求正整数且与 D 的原始 N 相同。异常结束可以缺省 |
| `k`、`token_ids` | 代理传完整列表，K 等于列表长度，ID 为非负整数。非异常要求 K>0。D 注册层在缺省 k 时可按列表推导 |
| `reason`、`terminal` | 代理计算布尔终态，D 按本地请求复核，见下表 |
| `decoded_tokens`、`pending_text` | 已完成增量文本解码的 ID 数，范围 0…K，以及暂未交付的文本。缺省分别取 K 和空串 |

D 从 `decoded_tokens` 继续处理未完整的 UTF-8 序列，从 `pending_text` 接续可能构成停止串的前缀。测试跨边界停止串时去掉两端的 `--ignore-eos`，该选项也会跳过停止串判定。协议不携带初稿设想的 attempt、Prompt 摘要、采样参数摘要或随机数状态。长度相同无法证明 Prompt 内容相同。部署时需保持模型、分词器和模板一致。随机采样不承诺与单实例逐 ID 相同。

### 3.2　终态判定和幂等

先校验绑定、H 和 L。K>H 或 K>L 均拒绝，未知 reason 在注册时拒绝。以下规则仅用于已通过前置检查的请求。

| 交接条件 | D 的处理 |
|---|---|
| `eos_token`、`stop_string`、`stop` | 必须为终态，按自然停止结束 |
| `error`、`timeout`、`canceled` | 必须为终态，进入失败处理。允许 K=0 |
| `length`、`write_done`、`yield_prefill` 且 K<L | 需要续写。若标为 terminal=true，拒绝提前结束 |
| 上述三种原因且 K=L | 预算耗尽。兼容旧代理标成 terminal=false 的情况，D 仍按终态收尾 |

**交接 HTTP 200 只表示登记成功或内容重复。** 载荷格式错误返回 400，相同请求 ID 内容冲突返回 409。即使已返回 `registered`，D 的调度校验仍可能失败。调用方需要检查生成流的最终状态。

登记表由同一 D 进程内的锁保护。重复提交相同的规范化载荷返回 `duplicate`。未消费载荷与已消费指纹按 1,200 秒窗口在后续注册或消费操作中清理，已消费历史另限 4,096 条。该限制不覆盖未消费表。没有跨进程或重启后的持久幂等保证。交接 POST 必须能到达承载该请求的 D 进程，内部端点应限制在受信网络。

### 3.3　异常和用户流

- P 流缺少有效交接时，代理尝试提交 K=0 的 error 终态。交接 POST 失败、D 缺少结束标记等错误会触发流式错误处理。检查 HTTP 状态后还应检查 SSE 的 `error`、`finish_reason` 和 `[DONE]`。
- 正常用户流只结束一次。合流器遇到首个 `[DONE]` 后结束，在清理阶段取消未完成的后台任务。用户断开后无法保证终帧送达。
- 当前合流使用未设容量上限的 `asyncio.Queue`。POST 的超时不覆盖整条生成流。单独的交接等待超时、慢客户端背压及全局 usage 一致性仍需专项验证。

## 4　KV 的所有权与异常回收

**输出结束和内存可复用是两个事件。** `complete_requests` 负责统一回收。P 已发布 Prompt 块，或 D 已分配接收目标时，仍在传输的块由 `pending_free_blocks` 持有。若调度器已消费对应的最终传输事件，则直接释放，避免再次等待同一个事件。已终止的 D 请求不会把未确认 KV 发布到前缀缓存。

| 情况 | P 与 D 的行为 |
|---|---|
| 真实写成功 | P 的 `finished_sending` 只确认本地操作成功。D 根据接收响应发布 `finished_recving`，独立判断可信 KV |
| P 块不足或层地址表不兼容 | 拒绝对应项，返回 `ADDR_MISMATCH`。同批合法项仍能写。P 块多于 D 所需时按尾部块匹配，允许部分前缀命中 |
| 参数构造异常、同步写抛异常或返回非零 | 受影响项报告 `XFER_FAIL`。P 为已领取的任务在 `finally` 中配对扣减 `sending`。同一记录在途写全部退出后删除映射并报告 `failed_sending` |
| 等待同步写的协程被取消 | P 等待执行器实际返回，期间不因取消或过期抢先释放。写成功与失败按实际结果分开报告 |
| 已发布但未发出的记录过期 | P worker 登记非空待发块表后设置 480 秒过期时间。扫描只在 `sending=0` 时移除过期映射并上报失败。等待 P 就绪时收到的 `TIMEOUT` 则由 D 暂存以便重试 |
| D 提交拉取前已明确失败 | 缺少引擎、缺少 worker 地址、编码失败等路径可以明确上报接收失败 |
| D 收到明确的传输失败 | `ADDR_MISMATCH`、`XFER_FAIL` 进入 `failed_recving`。普通 PD 可按可信前缀重新排队，可信长度为零时可能完整重算。仍需续写的中继直接报错，避免重复正文 |
| 拉取已尝试提交后控制通道中断 | 每次响应中已确认的请求可独立推进。未确认项继续保留目标块，可能长期占用显存。单凭等待超时不能确定设备写已停止 |

**尾块边界**　快照只复制块号，不复制底层 KV。P 不发送快照之后扩展出来的新块。若 N 不能整除 S，P 的后续追加可能涉及同一个物理尾块，当前没有尾块写时复制。D 只把原始 N 个位置当作 Prompt。非整块、缓存复用及长时间并发读写仍需专门验证。

## 5　测试环境与复现

### 5.1　现有环境

MetaX49 容器仓库根目录使用 `run_prefill.sh`、`run_decode.sh`、`run_proxy.sh`。P/D 为物理卡 3/4，模型 Qwen3-8B，TP1，Flash Attention、Paged KV，S=256，每端 900 块。默认 P/D 最大批量 32/128，单批 token 上限 18,432，服务默认输出上限 2,644。脚本开启 Graph 和 `--ignore-eos`。Graph 开关本身不能证明某一批实际回放。

| 入口 | 根目录模板端口 | 双卡回归端口 |
|---|---:|---:|
| P | 9103 | 19103 |
| D | 9104 | 19104 |
| bootstrap | 9600 | 19600 |
| 代理 | 8100 | 18100 |

运行前确认两张卡和端口空闲。回归脚本使用工作树的 `python/`，按轮拉起、检查并停止进程。脚本和数据位于 `metax_metax/pd_relay_fix_20261218/p01/`，该目录被 Git 忽略。仓库根目录启动模板也需单独确认。校验文件 `final.sha256` 保存本次受检源码和测试文件的哈希。

### 5.2　复现当前功能回归

先在容器仓库根目录执行 CPU 测试。预期故障用例会记录异常，需结合断言和退出码判断。

```bash
set -e
cd /workspace_v0.2.9/InfiniLM-v0.2.9
export PATH=/opt/conda/bin:$PATH
python -B -I test/test_pd_opportunistic.py
python -B -I test/test_pd_relay_lifecycle.py
python -B -I test/test_mooncake_transfer_errors.py
```

双卡测试使用同一工作目录。以下命令新建结果目录，不覆盖历史样本。`limits.sh` 会在临时脚本中把 D 默认预算改为 1，`round.sh` 的 EOS 轮会移除 `--ignore-eos`。两者分别控制开关与 H，避免把手工设置误认为脚本最终采用的参数。

```bash
set -e
cd /workspace_v0.2.9/InfiniLM-v0.2.9
export PATH=/opt/conda/bin:$PATH
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
unset INFINILM_MOONCAKE_KV_TRANSFER_BYPASS_DELAY_MS INFINILM_FORWARD_BYPASS_DELAY_MS
export T="$(mktemp -d /tmp/pd_relay.XXXXXXXX)"
case_dir=metax_metax/pd_relay_fix_20261218/p01
for mode in budget_relay_cap budget_relay; do
    bash "$case_dir/limits.sh" "$mode"
done
for mode in eos_off eos_relay slow_relay; do
    bash "$case_dir/round.sh" "$mode"
done
python "$case_dir/analyze.py" eos_off eos_relay slow_relay budget_relay_cap budget_relay
python "$case_dir/verify.py"
```

`analyze.py` 汇总常规样本，`verify.py` 还核对两条预期异常，读取 `timing/<pid>/timing.jsonl` 和服务日志，生成 `$T/verified.csv`。保留 `$T/summary.json`、两端 timing、各轮服务日志、代理日志及客户端原始结果。K 和调度顺序可能随负载变化。

### 5.3　三秒延迟如何解释

| 方法 | 实际发生的操作 | 可验证的内容 |
|---|---|---|
| REAL | 不注入延迟，真实执行 `batch_transfer_sync_write` | 正常服务的正确性和同条件性能 |
| 延迟拉取，已实现 | `slow.py` 先向 P 请求，约 3 秒后再直接向 D 请求，手工交接，执行真实写 | 长时间等候 D 后，K=128 的补算、续写及文本衔接。绕开代理准入，3 秒是人为等待 |
| BYPASS，已有开关 | 隔离环境设置 `INFINILM_MOONCAKE_KV_TRANSFER_BYPASS_DELAY_MS=3000`。P 发送线程针对一次非空写批睡眠并返回成功，未搬运 KV | 控制时序及 P 首段可见时间。不能验收 D 续写质量、实际带宽或真实吞吐 |
| REAL_DELAY，待开发 | 计划在发送执行器中先延迟，再调用真实写入并检查返回码 | 用于完整代理服务下的受控慢传对照。当前没有该开关或现成夹具 |

BYPASS 没有自动阻止 D 使用模拟完成的目标块。只在隔离环境下做时序实验，优先选 P 独立完成的用例。要观察非终态，应先增加阻止 D 使用无效 KV 的测试保护。验收真实传输时检查两端环境和每条 timing 的 `mooncake_kv_transfer_bypassed`，不能单看 success。

### 5.4　当前工作树的证据

| 场景 | 样本与观察 |
|---|---|
| CPU | 机会式调度 5 项、生命周期 11 项、传输异常 9 项，共 25 项通过 |
| 默认预算与显式预算 | H=1、128 各 8 个正常代理请求。D 默认 L=1，合计 6 次省略长度均只输出 1 个 token。另有 2 次零预算被 HTTP 400 拒绝 |
| 普通 PD 与机会式对照 | 各 17 个代理请求。开启组 12 个中继、5 个普通，4 个实际补算。17 组中 15 组正文相同，2 组 K=3 的中英文回答可读但措辞不同，逐 ID 等价仍未证实 |
| KV 先于终态 | 10 个直连请求，在接收确认约 300 ms 后交接，10 次清理均为 `pending=False` |
| 延迟发起 D 请求 | 3 个直连请求，P 均生成 128 个，D 补算 128 个位置并再生成 64 个。数字序列前缀检查通过 |
| 直连故障 | P 有 1 块、D 要 4 块，写前拒绝。另一次 K=1、L=4 却声明提前结束，D 拒绝交接。两次均返回错误终帧 |

以上五轮双卡测试有 63 个正常请求，全部有收发成功记录且字节数逐条一致，无 bypass，未见完整 Prompt 回退。加上 2 个直连故障请求共有 65 个 ID，其中错误终态请求也完成了真实传输，所以总计 64 对成功传输和 1 次接收失败。HTTP 400 的两次请求未进入模型，另计。详细证据见[过程记录](METAX_METAX_PD_RELAY_PROCESS_RECORD.md)。

前次 3,000 ms BYPASS 对照中，普通 PD 与中继首个非空正文时间中位数分别为 3,079.56 和 55.94 ms。两组 D 目标块数为 9/1/1 和 9/9/9，缓存状态未对齐，中继组均为 K=L=64。该结果只描述模拟等待下的首段体验。

## 6　如何验收服务指标

### 6.1　关联请求与计时

| 观察点 | 现有证据 | 解释边界 |
|---|---|---|
| 代理 | `pd admission request=… rank=… mode=…`、SSE 响应 ID、D 的交接登记日志 | 中继响应有 `X-Request-Id`。普通路径不要假定有该头，优先提取 SSE 中的 id，禁止按完成顺序拼接 |
| P | `kv_send`、`kv_cache_send_ready_at_ns`、`batch_transfer_sync_write_started_at_ns`、`batch_transfer_sync_write_completed_at_ns` | 写开始减就绪为写前等待，结束减开始为写调用耗时。共享写批按请求匹配，批总字节数不能重复求和 |
| D | `kv_receive`、`kv_cache_pull_confirmed_at_ns`、`extend ready`、`terminal cleanup` 与 batch 事件 | 补算沿用 `phase=prefill`，需按请求 ID 与实际 K 核对。无对应补算的 D Prefill 需排查完整回退 |
| 客户端 | 首个非空正文、每段到达时间、结束原因、输出长度、错误和 `[DONE]` | SSE 帧数不能代替 token 数。只收到 HTTP 200 不能计为生成成功 |

真实传输逐条核对两端 outcome、bytes、block_count 和 bypass 标记。对于明确要求搬运 KV 的样本，必须有正字节数且双方一致。无待传块的控制项应单列。区分普通请求、中继后由 P 完成、中继后由 D 续写、错误及取消。`extend_k=0` 表示未观察到补算，不能据此认定 P 没有生成 token。

P、D、代理和客户端各自在同一时钟域内作差。P 的本地写完成与 D 的确认是两个事件。请求级冻结时刻、从物理写返回到停止调度的精确间隔、双条件首次同时满足时刻及每个 token 的跨端归属尚缺完整埋点。需要时补采，不能直接相减两台机器的单调时间戳。

### 6.2　性能对照计划

- OFF 为同版关闭。R1、R32、R128 均开启机会式中继，仅分别设置 H=1、32、128。配置值不保证所有请求获准中继，也不保证实际 K 等于 H。主对照为 OFF 与 R128，R1 用于隔离仅由 P 采首 token 的效果。
- 主档为输入 2048、输出 320、并发 1/16/80。每格预热至少并发数，正式 256 条，至少三轮。轮换模式顺序，同一轮使用相同种子、相同输入顺序和到达方式。单独比较唯一前缀与重复前缀，记录两端实际命中、目标块数、批大小和 Graph 回放情况。
- 定长组使用 `--ignore-eos`，自然语言正确性组关闭它。真实组不设置任何 bypass。定速发压需另备驱动，现有 `bench_serving.py` 仅支持闭环 `--request-rate inf`。
- 每轮都报告全量请求和各路由分组的结果。对照首段时间、请求完成率、E2E、TPOT、输出 tok/s、请求/s、最长可见间隔与 P95/P99。单列中继准入率、K 分布、K=1 比例、达到 C、主动让出、自然完成及 D 接管比例。有效吞吐按满足同一组预先约定延迟目标且正确结束的请求数除以正式测量时间计算。

下例只向已启动的根目录模板代理发压。使用回归端口时需改为 18100，自动回归结束后服务已停止。脚本的 request_index 需要通过请求 ID 关联服务日志，缺少该映射时只报告客户端汇总。

```bash
cd /workspace_v0.2.9/InfiniLM-Test
RUN_DIR="$(mktemp -d ./relay-run.XXXXXXXX)"
python bench_serving.py --model /data-aisoft/mechdancer/models/Qwen3-8B \
  --host 127.0.0.1 --port 8100 --endpoint /v1/chat/completions \
  --request-rate inf --max-concurrency 80 --num-prompts 256 --warmup-prompts 80 \
  --random-input-len 2048 --random-output-len 320 --seed 1001237 \
  --output "$RUN_DIR/summary.txt" --request-results "$RUN_DIR/requests.jsonl"
```

### 6.3　如何判断交接停顿

只对真实发生 P→D 续写的请求计算 `gap_K = t(T[K+1]) − t(T[K])`。精确 token 时间要求有同一时钟下逐 ID 事件。客户端另报最后一个可见 P 正文到第一个可见 D 正文的间隔，需要额外记录来源。无法区分来源时只报逐请求最长可见停顿。P 独立完成、停止串截断、失败与取消分列。报告 P50/P95/P99、最大值及超过 100/500/1000 ms 的比例。输出 320 时，交接只占 319 个间隔中的 1 个，合并所有 ITL 的 P99 可能看不到它。

**容量算例**　假设从 T1 到写完成为 3,000 ms，期间无主动让出、无自然停止，且 L>H。若平均每步耗时为 d，达到 H 前约能覆盖 `(H−1)×d`。剩余等待的简化估计为 `max(0,3000−(H−1)×d)`，未计入 D 确认、排队和补算。下表为算例。

| 每步耗时 | 达到 32 个输出需 31 步 | 32 上限剩余等待 | 达到 128 个输出需 127 步 | 128 上限剩余等待 |
|---:|---:|---:|---:|---:|
| 15 ms | 465 ms | 2,535 ms | 1,905 ms | 1,095 ms |
| 20 ms | 620 ms | 2,380 ms | 2,540 ms | 460 ms |
| 30 ms | 930 ms | 2,070 ms | 理论 3,810 ms，写完成可能先触发停止 | 0 ms |

当 d 小于约 23.62 ms 时，H=128 也可能在 3 秒前达到上限。若被新 Prefill 打断，实际覆盖时间可能更短。按实际 K 和停止原因解释长停顿。首段提前、接续流畅、整体吞吐提高是三个独立结论。没有同条件多轮结果前，保留默认关闭。

## 7　代码入口和后续工作

下表路径相对 `python/infinilm/`，按函数名定位，避免旧行号指向其他实现。

| 模块 | 入口与职责 |
|---|---|
| `llm/relay.py` | `get_pd_relay_config`、`PrefillAdmission`、`is_terminal_handoff`、`register_handoff` 和消费历史 |
| `server/mooncake_proxy_server.py` | `wait_for_cluster_ready`、`_effective_limit`、`_handle_completions`、`relay_stream_response` |
| `server/inference_server.py` | 健康响应头、`_build_sampling_params`、内部 SSE 及 `pd_relay_handoff` |
| `llm/model_runner/model_runner.py`、`llm/llm.py`、`llm/request.py` | 跳采样条件、前向返回后的发布、在途结果、文本边界和结束原因 |
| `llm/scheduler.py` | `_yield_relay_to_prefill`、`maybe_publish_relay_prompt_kv`、`_prepare_relay_extend`、`_build_extend_batch`、`complete_requests` |
| `processors/basic_llm_processor.py` | 识别 `is_extend` 并使用交接 ID、已有 KV 长度及 slot |
| `kv_connector/mooncake/mooncake_connector_scheduler.py` | `publish_prompt_blocks`、`request_finished` 及块所有权 |
| `kv_connector/mooncake/mooncake_connector_worker.py` | `send_kv_to_decode`、`receive_kv_from_single_worker`、`get_finished` 与过期回收 |

建议先补齐两组开放文本差异的逐 ID 定位、尾块及故障恢复验证，再测同版本 REAL 性能对照。真实慢写测试需先实现受控延迟并确保最终发生真实写入。跨机、多个代理、多 rank、长期稳定性不在现有同机证据范围内。

## 附录 A　24 组测试矩阵

保留初稿用例编号，按现行策略调整检查项。表内“已有”仅覆盖列出的断言。“部分”表示已有相关证据，仍需补齐指定边界。“待测”与“需夹具”均不计入通过数。矩阵中的延迟单位为 ms，`REAL_DELAY` 均依赖尚未实现的真实写前延迟夹具。未注明时功能用例使用 R128。

### A.1　调度与协议

| 编号 | 现状 | 输入和触发条件 | 验收重点 |
|---|---|---|---|
| U01 | 部分 | OFF、R1、R32、R128，L=1/7/8/320，省略长度，多个 D 默认值 | 检查 C、别名顺序、未知默认值走普通 PD，补齐非法开关和临界配置 |
| U02 | 已有 | 空闲推进 3 步后插入新 Prefill，写完成与压力同到，混合到达 | 只发布一次，分别按 yield_prefill 或 write_done 结束，保留在传块，终帧有序 |
| U03 | 部分 | KV 先到、交接先到、重复、冲突、混批快慢与后续断连 | 未齐不补算，重复幂等，冲突 409，已确认项独立推进。补乱序压力测试 |
| U04 | 部分 | 已有 N=528、放宽 H 后 K=160 的单条补算。补测 N=255/256/257/2047/2048/2049，K=1/31/32/33/127/128 | slot 连续，旧 Prompt 不变，尾块复用与新增位置无串扰 |
| U05 | 已有 | 混合块数、准备异常、写异常、非零返回、取消、过期、接收断连 | 计数平衡，合法项可完成，失败不报成功，未知写状态不提前释放 |
| U06 | 已有 | K=L、K>L、K<L 错误终态、EOS、停止串、UTF-8、不完整流及交接 POST 失败 | 终态复核，文本边界接续，异常流及时结束 |
| U07 | 部分 | 同 rank 突发准入、P 普通与中继混到、D Extend 与 Decode 同时就绪 | 普通也占位、无混采样。补充持续负载下的轮转与容量断言 |

### A.2　时序模拟

| 编号 | 现状 | 输入和触发条件 | 验收重点 |
|---|---|---|---|
| S01 | 部分 | 已有 3000、L=64 的模拟对照。计划 1/50/300/1000/3000/6000，单并发每格 10 条 | 仅观察首段、写等待和 K。非终态先隔离 D 的无效 KV |
| S02 | 需夹具 | BYPASS 300/3000，并发 4/16/32/80，每格至少 max(64,2×并发) 条 | 隔离 D 计算后观察写批排队、主动让出和资源排空 |
| S03 | 需夹具 | BYPASS 3000，并发 80，持续新 Prefill 到达 | 观察普通准入、中继准入、K=1 及最长等待。固定轮转不作为可选生产策略 |

### A.3　真实 KV 正确性和可靠性

| 编号 | 现状 | 输入和触发条件 | 验收重点 |
|---|---|---|---|
| C01 | 部分 | REAL，OFF/R128 中英文、长文、停止串及突发。补 R32、代码和 Emoji，每类至少 5 条 | 自然停止、无内部字段泄漏、内容可读。定位现有两条差异的首个分歧 ID |
| C02 | 部分 | 已有 3 条延迟拉取。REAL_DELAY 50/1000/3000，N=512/1024/2048，L=320，并发 1/4，每格 3 条 | 同前缀对照 D 首个新 ID、补算位置、生成长度和真实字节数 |
| C03 | 需夹具 | REAL_DELAY 3000，N 在 256 和 2048 两侧各 ±1，含整块点。并发 1/4，冷热前缀各两轮 | 检查尾块并发读写、缓存隔离、无错误复用 |
| C04 | 部分 | 已有 D 默认 1、显式 4…8。补 L=1/2/31/32/33/127/128/129，R32/R128，并发 1/4 | 固定长度合计 L，K=L 无新输出，K<L 非自然终止时恰好补算一次 |
| C05 | 部分 | 已有块不足和错误终态。补并发 4/32，在 Prefill 后、写入中、交接中、接管后断流 | 明确失败不回放。未知写状态检查隔离、告警及恢复，不能仅用显存读数判定 |
| C06 | 待测 | REAL，混合文本、跨边界 stop、随机采样、非流式普通 PD，并发 4/16 | 非流式关闭 timing。分别验证路由、参数和停止语义，不假定随机序列相同 |

### A.4　模型校准和调度

| 编号 | 现状 | 输入和触发条件 | 验收重点 |
|---|---|---|---|
| M01 | 部分 | 前缀 512/1024/2048，BS=1/2/3/4，已有 K=16/32/48/64。补 1/96/128 和混合 K | 每格预热 20 次、正式 100 次。分别报告纯前向和含采样的整批 P50/P95/P99 |
| F01 | 待测 | REAL，2048→320，并发 80，每轮 256 条，OFF/R1/R128 | P 让出与准入比例，D 补算和 Decode 批交替情况、队头等待与块预留 |
| F02 | 需夹具 | 定速 5 分钟，输入 512/2048 混合，L=320，并发上限 80 | 使用额外驱动，报告积压、超时、拒绝、普通请求受影响程度及排空时间 |

### A.5　性能对照

以下矩阵均需同一轮输入配对，正式 256 条，每格至少三轮。延迟档按实际观测的 KV 等待再分桶。

| 编号 | 现状 | 输入和触发条件 | 验收重点 |
|---|---|---|---|
| P01 | 待测 | REAL，OFF/R1/R32/R128，2048→320，并发 1/16/80 | 同版本普通 PD 基线，准入成本、首段、交接、E2E 和吞吐 |
| P02 | 需夹具 | REAL_DELAY 300/1000/3000，OFF/R32/R128，2048→320，并发 1/16/80 | 在真实慢写条件下比较整体与有效吞吐，分离首段收益和停顿代价 |
| P03 | 需夹具 | REAL_DELAY 3000，同 P02，补并发 4/32 | 与 P02 组成完整曲线，区分首批突发和后续请求 |
| P04 | 需夹具 | REAL_DELAY 3000，OFF/R128，输入 512/1024/2048，输出 64/512，并发 16/80 | 分列 P 独立完成和 D 续写，分析短输出对 P 容量的影响 |
| P05 | 需夹具 | REAL_DELAY 混合 50/300/1000/3000/6000，OFF/R32/R128，2048→320，并发 80 | 固定写批分组规则，记录实际延迟、缓存冷热及长尾 |

## 附录 B　历史基线及适用范围

### 同机 PD 的写完成时刻

2026-12-16，MetaX49 同机双卡，输入 2048、输出 320、并发 80，排除预热后共 256 条正式请求。P 进程 1608565，D 进程 1608566。P 端历史日志位于 `timing/1608565/timing.jsonl`。下列数据只用于确定调度风险和验证目标。正式测试应重新采集同版本 OFF 基线。

| 历史观察 | 数值 |
|---|---:|
| 发送完成时有其他 Prefill 正在前向 | 233 / 256（91.02%） |
| 剩余前向时间大于 500 ms | 146 / 256（57.03%） |
| 未重叠计零的剩余时间 P50 / P95 | 886.27 / 1,368.27 ms |
| Prompt KV 就绪至 P 同步写完 P50 / P95 | 63.82 / 1,401.79 ms |

按请求匹配同一 P 进程的 kv_send 和 batch 事件。若写完成时刻 t 落在另一个 Prefill 前向区间 [start,end) 中，则剩余时间为 end−t，否则为 0。共享同一写批的请求分别计数。

### 已缓存 2048 个 token 后追加 32 个 token

MetaX C550，Qwen3-8B BF16，TP1，Eager，含贪心采样。数值为整批模型前向的中位数，不含网络、排队、代理与流式输出。

| 批量 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| 追加 32 个 token 的整批 P50（ms） | 21.66 | 22.12 | 23.24 | 25.51 |

模型数据见仓库 `docs/metax_prefix_20261217/README.md`，原单测覆盖 K=16/32/48/64。尚未覆盖的长度和混合 K 见 M01。这些历史数据用于选择验证范围，不能替代现版服务性能对照。
