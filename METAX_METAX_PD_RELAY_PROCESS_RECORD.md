# MetaX49 PD 机会式中继：过程记录

**2026-12-17 ~ 2026-12-18 · 整合自 7 份中间过程文档与两批测试数据**

- 环境：MetaX49 `wangpengcheng_metax:/workspace_v0.2.9/InfiniLM-v0.2.9`，分支 `pd-v0.2.9-v1`，基线 `d2a9518` + 工作树（未提交）。Qwen3-8B，TP1，C550 物理卡 3(P)/4(D)，Mooncake RDMA，lock_snapshot。
- **当前状态**：中继唯一策略为**机会式**；`INFINILM_PD_RELAY_ENABLE=0`（默认）走普通 PD，行为与基线一致。仅两个开关：`ENABLE` 与 `MAX_TOKENS`（H，P 侧输出预算上界，C=min(H,L)）。
- 本记录取代以下中间文档（已删除）：实现报告 / 测试日志 / 代码审查 / 审查答复 / 清理记录 / 修复测试 / P0 P1 回归；并吸收 `metax_metax/pd_relay_fix_20261218/` 与 `cross_machine/moore_metax_opportunistic_20261218/` 两批数据的关键结论。
- 技术细节：[设计文档](METAX_METAX_PD_RELAY_DESIGN_AND_TEST.md) · [技术分析](METAX_METAX_PD_TECH_ANALYSIS_20261218.md)。

## 1. 时间线

| 阶段 | 内容 |
|---|---|
| 12/17 | 设计 → 实现 → 同机双卡验证（含关闭开关零回归） |
| 12/17 夜 | 代码审查（3 个 P0 + 7 个 P1）→ 修复并复测 |
| 12/18 早 | 机会式策略上线，Moore97→MetaX49 跨机实测（80 并发） |
| 12/18 午后 | 修复轮：终态回收 / 发送异常 / 交接校验 / 文本边界 / 聊天模板 + P0 P1 回归 |
| 12/18 晚 | 清理：策略唯一化、死代码删除、分支去重、中文注释、文档整合 |

## 2. 实现要点（落地清单）

| 组件 | 职责 |
|---|---|
| `llm/relay.py` | 配置解析与启动校验；D 侧交接注册表（线程安全、幂等/409 冲突）；机会式准入器 PrefillAdmission |
| `llm/scheduler.py` | prefill 后早期发布 Prompt KV 快照；封存（write_done / yield_prefill 抢占 / 预算到顶）；D 侧双条件晋升（KV∧交接）；K 个 ID 导入 + `append_slots(bt,N+1,K)` + `_token_decode_offset=K`；补算批与 decode 交替（空队列时恒出队防饿死）；准入块预算含补算就绪请求；终态路径（KV 未到也可完结） |
| `llm/llm.py` | 封存终帧走有序 pending 通道；末 token 文本豁免 LENGTH 抑制；EOS 到顶改判 terminal；连接器空步也提交 pending |
| `processors/basic_llm_processor.py` | extend 输入分支（输入=交接 ID、位置 N..N+K-1、past_kv=N，复用 prefill 的 varlen 模型路径） |
| mooncake 连接器 | `publish_prompt_blocks` 早期发布登记；`relay_kv_published` 守卫（不重注册、延迟释放）；worker 发送异常/过期回收与计数闭环 |
| `server/inference_server.py` | D 侧交接端点（校验/幂等/409）；P 侧 SSE 携带 relay_token_id/relay_seq 与终帧 relay_handoff |
| `server/mooncake_proxy_server.py` | 机会式准入判定（派发前原子）；P/D 双请求构造；双泵合流（单 [DONE]、剥离 relay_* 字段）；交接 POST（超时/状态校验/指纹缓存重试）；L 预算解析与 D 默认预算传递 |

## 3. 审查与修复

**12/17 审查**（复现脚本入库 `test/test_pd_relay_review_repro.py`）：3 个 P0 全部修复——静态调度器守卫、补算批饿死（decode 空时恒出队）、准入块预算含补算就绪需求；7 个 P1 中 6 项修复（封存有序通道、代理交接错误处理、L 解析对齐、注册表清理、终态不等 KV、补算批遵守引擎上限）。

**12/18 修复轮**（五项）：

| 范围 | 处理 |
|---|---|
| D 终态回收 | 接收完成后再挂待释放表的缺陷：删除专用提前清理分支，统一由 `complete_requests` 判定（完成即释放、在途才挂起） |
| P 发送结果 | 失败/过期与发送成功分离；过期映射移除防旧等待者读已释放块；在途写保留 |
| 交接校验与重试 | 核对 request/transfer_id/prompt_len/预算/序号/正文 ID；有期限有上限的指纹缓存；POST 超时；流异常返回错误+单终帧 |
| 文本边界 | 传递已解码 ID 位置与停止串前缀；修复长度上限吞末 token；跨交接 UTF-8/停止串正确拼接 |
| 聊天模板 | 异步入口透传 `chat_template_kwargs`（enable_thinking=false 生效） |

**P0 传输异常**：领取发送任务后块不足/写异常导致计数泄漏、过期扫描卡死——修复为每次领取对应扣减，失败项退出在途后上报。**P1 预算**：代理按所选 D 的默认预算传 L，P 提交 ≤min(H,L)，D 调度器按本地预算复核交接；伪造 terminal=true 被拒，块数不匹配在线负例 14 ms 返回错误流。

## 4. 验证与关键数据

### 4.1 CPU 回归（保留于 `test/`，仓库根目录 `python -B -I` 运行）

`test_pd_opportunistic.py`（准入/让出/写完成优先/混批/配置，5 项）· `test_pd_relay_lifecycle.py`（终态×前缀缓存×接收顺序/成败组合，各 20 次断言块回 16，9 项）· `test_mooncake_transfer_errors.py`（发送异常/过期/失败通知）· `test_pd_relay_review_repro.py`（审查 P0 复现 4 项）。

### 4.2 同机真实 KV（MetaX49 双卡，118 请求 + 8 模拟时延）

逐 request_id 对齐双方 kv_send/kv_receive：**全部 success、字节相等、无 bypass、无接收失败重排、无补算外的 D Prefill**。

| 轮次 | 请求 | 走中继 | D 补算 | 终态直结 |
|---|---:|---:|---:|---:|
| real_off / eos_off（普通对照） | 22 / 17 | 0 | 0 | 0 |
| real_relay | 22 | 12 | 6 | 6 |
| eos_relay_cap（H=1） | 27 | 22 | 9 | 13 |
| eos_relay（H=128） | 27 | 22 | 4 | 18 |
| slow_relay（K=128、L=192，D 延 3 s 启动） | 3 | 3 | 3 | 0 |

- 文本：**15/17 组与普通 PD 逐字一致**；2 组在 K=3 交接处措辞差异（内容可读，根因未定位）。自然结束/停止串/中英文长输入/加法突发均通过，无替换字符、无内部字段泄漏、无重复终帧。
- slow_relay 交接边界 46→47、53→54、63→64 **连续无缺号重号**；P 写完 2,988–3,021 ms（含人为等待）。
- 预算回归（D 默认=1）：未指定长度的请求全部不超发（终态）；显式长度按 K=1/2/3 补算；`max_tokens=0` → HTTP 400。
- 故障注入：2 个直连故障请求按预期约 14 ms 返回错误；20 个延迟交接（D 确认早于 POST 约 299 ms）全部立即回收（`pending=False`），同载荷重试 duplicate，改 prompt_len 返回 409。
- 历史口径：早期同机轮（2179/64 贪心）3 组合并文本与普通 PD 逐字一致（306 字符）；P0 P1 回归轮累计 63 正常 + 2 故障请求，真实 KV 4.15 GB。

### 4.3 跨机机会式实测（Moore97 P 卡3 → MetaX49 D 卡5，真实 RDMA，2,048/320，含预热共 3,252 请求）

| 指标（80 并发 ×256） | 普通 PD | 机会式中继 |
|---|---:|---:|
| 吞吐 tok/s（首轮 / 三轮均值） | 1,437.41 | 1,453.45 / **1,437.89** |
| 平均 TTFT / P99 TTFT | 5.22 s / 18.08 s | **4.65 s / 11.78 s** |
| 平均 TPOT | 35.48 ms | 35.78 ms |
| P99 E2E | 30.73 s | **24.73 s** |
| >1 s 停顿请求数 | 0 | 3 / 256 |
| P 侧 decode 批 / 生成 token | 0 / 0 | **3 批 / 22 token** |

- 768 条正式请求中 693 走普通、75 中继（64 条被新 prefill 提前交接）；KV 收发逐 ID 核验 100%。
- 突发验证：长请求在 1.06–1.59 ms 内让位短请求；空闲后请求走 write_done 正常中继。
- 剩余 16 条 >1 s 停顿均为 K=1 提前交接等 KV（最长 10.3 s 写等待）→ 后续方向：准入结合写队列/在途字节做保守判断。

### 4.4 慢传输时序对照（3,000 ms 模拟延迟，各 3 次正式）

首段时间中位数：**普通 PD 3,079.56 ms vs 中继 55.94 ms**（实测基线；中继组 K=L=64 走终态路径隐藏模拟等待）。

## 5. 开发过程中定位并修复的典型缺陷（过程知识）

1. httpx 客户端必须 `trust_env=False`（容器 http_proxy 导致本地请求 502）。
2. MooncakeConnector 为 wrapper→scheduler 两层，新增 scheduler 侧 API 必须 wrapper 委托。
3. 处理器新分支必须自带完整输入后续行（缩进错误曾致空输入运行期崩溃）。
4. LENGTH/EOS 收尾会丢弃末 token 文本——中继 P 侧已豁免，合并流不丢字。
5. 步进线程异常即引擎死亡，调度/处理器改动需防御；连接器空步也必须提交 pending（封存帧曾被丢弃）。
6. 封存终帧必须与正文走同一有序通道，否则越过在途 token。
7. K 不是确定值（由写完成时刻决定），断言用路径与日志而非具体 K。

## 6. 清理与文档整理（12/18）

- 策略唯一化为机会式；删除无效配置（TOKENS/DECODE_STEPS）与死代码（写而不读的属性/函数/变量、死赋值）；协议预留字段（prompt_len/registered_at_monotonic）保留并注明。
- 处理器 extend/prefill 分支去重；`relay.py`、代理、`inference_server._stream_chat`、连接器 scheduler 添加中文注释（AST 校验确认纯注释）。
- 本记录整合 7 份中间文档并删除；两批测试数据目录删除（关键数字见 §4；GPU 复现脚本随目录移除，CPU 回归保留于 `test/`）。

## 7. 遗留事项

1. 尾块无写时复制（正确性靠 D 补算覆写，设计 C03）。
2. 代理准入只观察本进程在途请求，未结合写队列/在途字节（K=1 停顿的根源）。
3. 2/17 文本差异根因未定位；修复后未重跑 80 并发矩阵、长期稳定性与多 rank。
4. Moore97 未同步 12/18 全部修订，跨机数据为历史参考；两端同步后方可再跑跨机。
5. 拉取发出后无法判定写入是否已结束时目标块仍需上层故障恢复（未在实体设备制造底层 RDMA 故障）。
