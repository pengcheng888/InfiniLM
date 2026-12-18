# 普通 PD 与机会式中继的调度、交接和验证

**2026-12-18　MetaX49 / InfiniLM `pd-v0.2.9-v1` 工作树**

本文对应 `wangpengcheng_metax:/workspace_v0.2.9/InfiniLM-v0.2.9` 的动态调度器。基线为 `d2a9518`，包含工作树中的中继实现、清理、终态回收及本轮发送异常和有效预算修复。验证范围为 MetaX49 同机双卡。Moore97 → MetaX49 的数据仅供历史参考，未将这些修订部署到 Moore97。

[设计文档](METAX_METAX_PD_RELAY_DESIGN_AND_TEST.md) · [过程记录](METAX_METAX_PD_RELAY_PROCESS_RECORD.md)

## 1　架构与符号

```text
                         ┌── HTTP/SSE ── P（kv_producer）
用户 ─── HTTP/SSE ─── 代理                  │
                         │            Prompt KV 经 Mooncake
                         └── HTTP/SSE ── D（kv_consumer）
                               └── 中继时另发一次 handoff POST 给 D
```

代理启动时轮询 P 的 `/health`，再从 bootstrap 端口（默认 9600）的 `/query` 获取 rank 到 engine_id 的映射。各 D 的健康检查也通过后开始服务，之前返回 503。启用中继的 D 在 `/health` 的响应头 `X-InfiniLM-Default-Max-Tokens` 中提供正整数默认输出上限。代理按 D 实例保存启动握手时的值，变更后端默认值时需重新握手。P 按 `prefiller_cycle` 轮询实例与 DP rank，D 按实例轮询。代理发送 `X-data-parallel-rank` 头。本轮只验证 TP1、DP1。

两端共用请求标识和 `xfer-{request_id}`。D 发起拉取控制请求，P 的 worker 根据 D 的目标块表写入 KV。HTTP 代理不搬运 KV，也不额外要求 D 向 P 发送中继就绪通知。

| 符号 | 含义 |
|---|---|
| N、S | Prompt token 数、实际 KV 块大小。本次 S=256 |
| L | 该请求在 D 上的有效输出上限。先用显式参数，否则取所选 D 的服务默认值 |
| H、C | H 为 P 的中继硬上限，默认 128。中继时 P 最多输出 C=min(H,L) 个 token |
| K | P 已提交的输出 ID 数，包含 Prefill 采样的 T1。成功交接时通常执行 K−1 次单 token Decode |

## 2　普通 PD

### 2.1　请求时序

```text
代理同时推进两条请求
├─ send_request → P 排队 → Prefill → 跳采样 → 负 ID 哨兵结束 → 登记待发送块
└─ stream_response → D 排队 → 分配目标块 → WAITING_FOR_REMOTE_KVS → 发起拉取
                      P 块就绪且 D 元数据到达 → worker 写入 → D 检查接收结果
                      D 获得 Decode 批位 → 输入 Prompt 末 token → 采样 T1 → 续写
```

代理创建 P 的异步任务并转发 D 的流，无需等 P 完成才向 D 派发。普通 P 收到 `do_remote_decode=True` 和 `max_tokens=1`，跳过采样后以负 ID 哨兵收尾。LENGTH 在这里是内部结束标志，P 不输出真实 token。用户正文来自 D。普通 PD 的首个可见内容需要等待 D 取得可信 KV 及调度机会，P 可在等待期间服务其他请求。

### 2.2　缓存、准入与传输

1. `cache_manager.get_computed_blocks` 查询本地前缀，普通 P 可以仅计算未命中后缀。Mooncake 的 `get_num_new_matched_tokens` 只在需要远端 Prefill 的 D 上申报外部 token 数。
2. `can_accept_request` 的新请求块预算为 `ceil((N−本地命中长度+本端输出预算)/S)`。普通 P 输出预算为 1，中继 P 为 C。另计 running 的剩余需求、`pending_kv_decode_blocks`、已就绪补算请求以及同批已准入请求的预留。
3. D 的逻辑已计算长度普通模式最多为 N−1，中继模式最多为 N。物理传输均按 D 未命中块的后缀进行。D 成功晋升后，普通模式在 Decode 批输入最后一枚 Prompt token，采出 T1。
4. 例如 N=528、S=256 且 D 已命中前 512 个 token，两种模式都申报剩余 16 个 token、请求尾部一个块。逻辑长度分别为 527 和 528。不能据此推断两者的物理传输量相差一个 token。

### 2.3　完成、失败与块回收

- P 登记发送后，通过 `pending_free_blocks` 保留仍归传输使用的块。`finished_sending` 表示 P 本地发送操作结束并成功返回，不能代替 D 的成功确认。绕过模式也会模拟完成，验证真实传输时须检查两端 timing。
- P 对每个已领取的发送任务增加 `sending`，在 `finally` 中配对扣减。P 缺少 D 所需的块、层地址表不兼容时，该项返回 `ADDR_MISMATCH`，同批合法项可继续写入。P 块多于 D 时仍按部分前缀命中取后缀。参数构造异常、同步写函数抛出异常或返回非零时，受影响项返回 `XFER_FAIL`。P 等同一记录的在途写全部退出后移除映射并发布 `failed_sending`，不会按 `write_done` 交接。
- 异步协程收到取消时，已提交的同步写入可能还在执行。P 等执行器返回才扣减计数。过期扫描只回收尚无在途写的过期记录，并向调度器报告失败。等待 P 就绪超时是另一条路径，D 收到 `TIMEOUT` 后保留待重试项。
- D 在拉取提交前已明确失败（如找不到远端引擎、元数据编码失败）时可报告接收失败。D 按每次收到的响应分别发布已确认结果。两种轮询模式都一次取走完成集合和失败子集。`ADDR_MISMATCH` 和 `XFER_FAIL` 进入 `failed_recving`，不会按成功晋升。普通请求从可信前缀重新排队，可信长度为零时可完整重算。尚需续写的中继请求直接报错，避免重放已发正文。
- **故障边界**　拉取已尝试提交后，控制通道断开、对端只返回笼统错误或响应缺失时，D 无法据此断定远端设备写已停止。已确认的结果仍有效，未确认目标块继续保留，可能长期占用显存。安全复用需要额外的写完成或隔离保证。

## 3　机会式中继

### 3.1　准入与并发

代理开启 `INFINILM_PD_RELAY_ENABLE=1` 后，对流式请求按以下优先级确定 L，先取非空项。

1. 顶层 `max_tokens`，其次是 `sampling_params.max_tokens`。
2. 顶层 `max_new_tokens`，其次是 `sampling_params.max_new_tokens`。
3. 启动时获取的所选 D 默认输出上限。

显式上限必须为正整数，非法值返回 HTTP 400。若用户未填且 D 缺少有效响应头，代理在派发前选普通 PD，由 D 应用默认值。中继请求将 L 固定写入 D 的 `max_tokens`，将 C 和 L 分别写入 P 的 `max_tokens` 和 `kv_transfer_params.relay_user_limit`。

代理为每个 P 实例和 rank 保存 `PrefillAdmission`。流式请求的 L 已知且本代理观察到该 rank 的 P 在途集合为空时，允许本次中继。普通请求也占位。选择 rank 到 reserve 之间无 await。P 任务结束时释放占位，无需等待整个 D 输出结束。该计数不包含其他代理、GPU 利用率或仍在排空的 KV 写队列。

```text
代理同时启动 pump_producer 和 pump_decode
├─ P Prefill 采 T1 → 登记 Prompt 块 → SSE 正文 → 有机会时逐步生成 T2…TK
└─ D 接收生成请求 → 分配目标块并拉取 Prompt KV → 等待交接
   P 结束 → 代理 POST 交接 ID 与终态 → D 检查
   ├─ 终态 → 结束用户流，按实际接收状态回收块
   └─ 非终态且 KV 成功 → extend 补算 K 个位置并采 T(K+1) → 正常 Decode
```

生成请求与交接 POST 是两次独立的 HTTP 操作。KV 先到、交接先到都允许。P 在 Prefill 批返回的同一步调用 `maybe_publish_relay_prompt_kv`，先登记待发送块再提交正文。物理写入的实际开始时刻取决于后续连接器调度与 D 的拉取请求。

### 3.2　P 的停止和释放

- 中继 P 恢复采样。调度器避免把需要采样和跳过采样的 P 请求放入同一 Prefill 批。早期发布复制 `block_table[:ceil(N/S)]` 的块 ID，后续追加的新块不属于此次传输。最后一块可能只填充了一部分，当前没有为尾块做写时复制。
- 写完成在步边界生效。如该步已有前向在执行，允许提交这一枚 token 后结束。等待队列出现新请求时，`_yield_relay_to_prefill` 让出 P 计算机会，必要时先经连接器空步提交有序终帧。没有“必须继续 Decode 一步”的规定。
- 写完成和主动让出可以经 `_seal_relay` 收尾。达到预算、EOS、停止串和异常也可在其他路径结束。P 的 `length` 可能仅表示达到 C。当 K=H<L 时仍需 D 接管，K=L 时预算已耗尽，K>L 属于非法交接。
- 封存后，早期已发布的块仍受发送状态约束。收到本地发送成功或确定失败事件后才可回收。

### 3.3　交接、补算与文本拼接

代理从 P 的 SSE 终帧取出 `relay_handoff`，核对版本、请求 ID、K 及已流出正文所对应的 ID 位置。正文帧只在有文本时产生，序号可以不连续。代理剥离内部字段，再把交接单独 POST 到 D 的 `/internal/pd/relay/handoff`，携带 `transfer_id`、`prompt_len`、`token_ids`、`reason`、`terminal` 及文本边界信息。

- D 在注册时校验协议和字段。调度器消费时按实际请求核对传输标识、Prompt 长度、H 和 L。`error`、`timeout`、`canceled` 允许缺省 Prompt 长度。POST 返回 registered 仅表示载荷已入登记表，后续绑定校验仍可能失败。
- D 使用本地有效 L 复核终态。自然结束（`eos_token`、`stop_string`、`stop`）和异常结束必须标为终态。对 `length`、`write_done`、`yield_prefill`，K<L 却标记终态会被拒绝，K=L 即使旧代理标记为非终态也按预算耗尽收尾。未知原因、K>H 或 K>L 均不允许。
- 注册表使用进程内锁，消费后一段时间内保留载荷指纹。相同重试返回 duplicate，内容冲突返回 409。历史记录上限 4096 条，保留窗口 1200 秒，按后续操作清理，不提供持久化的幂等保证。
- 非终态的 D 需同时拿到可信 KV 和有效交接才执行 `_prepare_relay_extend`。把 K 个 ID 记入生成序列和预算，调用 `append_slots(bt, N+1, K)` 分配位置 N 到 N+K−1。处理器以交接 ID 为输入，past_kv=N，复用 Prefill 的 varlen 模型路径。补算一次得到 T(K+1)，再按常规 Decode 续写。D 出现 Prefill 形状的批要结合请求 ID 和 extend 记录判断。
- 补算批最多取 min(4, max_batch_size) 条，通常总 K 不超过 min(128, max_num_batched_tokens)。128 是软限制，第一条可单独超过它，不能突破引擎硬上限。补算与 Decode 都有可运行任务时交替调度，仅有补算时无需等待。
- 终态请求可以在 KV 到达前结束。D 由 `complete_requests` 统一回收。已处理接收结果时立即释放，否则将块留在 `pending_free_blocks`，等待明确的成功或失败事件。控制通道失联时仍适用第 2.3 节的约束。终态路径不把未确认的块发布到前缀缓存。
- `decoded_tokens` 记录 P 已完成增量解码的位置，D 从该位置接续未完成的 UTF-8 序列。`pending_text` 携带尚不能输出的停止串前缀。D 不重复发送已交付的正文。测试停止串时应关闭 `--ignore-eos`，否则引擎也跳过停止串判定。
- 代理并发合流，正常结束输出一次 `[DONE]`。D 缺少终帧、交接 POST 超时或返回错误时，代理发错误帧并结束流，取消其余后台任务。服务端在用户已断开后无法保证客户端收到终帧。

## 4　配置和验证

```bash
# 代理和两端使用同一份代码与相同配置
export INFINILM_PD_RELAY_ENABLE=1
export INFINILM_PD_RELAY_MAX_TOKENS=128
# 真实 KV 测试必须取消模拟延迟
unset INFINILM_MOONCAKE_KV_TRANSFER_BYPASS_DELAY_MS
```

默认关闭中继。清理后 `INFINILM_PD_RELAY_POLICY`、`INFINILM_PD_RELAY_TOKENS` 与 `INFINILM_PD_RELAY_DECODE_STEPS` 不再参与调度。非流式请求走普通路径，开启 `INFINILM_TIMING` 时推理服务还要求流式请求。两端和代理应同步升级，不能只依赖协议版本号判断文本边界字段是否受支持。

### 4.1　MetaX49 同机双卡

**历史模拟等待**　前次测试在相同输入及 3000 ms bypass 下对照普通 PD 与中继。输出上限为 64，每组预热一次后测三次。计时终点为客户端收到首个非空 SSE 正文。普通 PD 耗时 3231.79、3079.56、3072.88 ms，中继耗时 210.26、55.94、54.97 ms，中位数分别为 3079.56 和 55.94 ms。D 目标块数分别为 9、1、1 和 9、9、9，缓存状态未对齐。中继组均为 K=L=64、D 直接收尾。该对照仅反映模拟等待下首段可提前出现，不能用于推算真实 KV 的提速比或验收生成质量。详见[过程记录](METAX_METAX_PD_RELAY_PROCESS_RECORD.md)。

**本轮真实传输**　最终代码的 25 项 CPU 测试通过。MetaX49 五轮双卡验证的 63 个正常请求均有收发成功记录，字节数逐条一致，未启用 bypass，也未发现 D 完整 Prefill 回退。直连推迟 3 秒再发起 D 请求的 3 条样本中，P 均提交 128 个 token，D 补算这 128 个位置后输出 64 个 token，数字序列衔接正确。该场景验证交接逻辑，3 秒为人为延后发起拉取的时长。两条额外直连负例分别验证块数不匹配和 K<L 却提前宣告终态，均收到错误终帧。17 组对照有 2 组中英文开放回答的措辞不同，未验证逐 token 等价。详见[过程记录](METAX_METAX_PD_RELAY_PROCESS_RECORD.md)。

### 4.2　历史跨机数据的适用范围

以下为清理前 Moore97 → MetaX49 的 2048 输入、320 输出、并发 80、每轮 256 请求。数据来自历史目录 `cross_machine/moore_metax_opportunistic_20261218/comparison.csv` 第 23–27 行，该目录在本工作树被 Git 忽略，故在此保留汇总。

| 模式 | 种子 | 输出 tok/s | E2E P99 秒 | P Decode 批数 |
|---|---:|---:|---:|---:|
| 普通 PD | 1001237 | 1437.41 | 30.728 | 0 |
| 历史动态策略 | 1001237 | 1128.63 | 32.797 | 887 |
| 机会式 | 1001237 | 1453.45 | 24.728 | 3 |
| 机会式 | 1001238 | 1395.72 | 33.087 | 91 |
| 机会式 | 1001239 | 1464.50 | 24.856 | 90 |

只有首轮共用种子。首轮机会式较普通 PD 吞吐高 1.12%，较原动态策略高 28.78%。机会式三轮均值为 1437.89 tok/s，普通 PD 只有一轮。不能据此认定吞吐或 P99 稳定优于普通 PD。768 条中 75 条走中继，16 条出现超过一秒的输出停顿，其中 12 条在 K=1 交接。首段提前不代表随后的输出一定连续。
