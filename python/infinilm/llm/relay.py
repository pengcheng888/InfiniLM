"""PD（Prefill-Decode 分离部署）中继：配置解析 + D 侧交接注册表。

本模块实现 METAX_METAX_PD_RELAY_DESIGN_AND_TEST.md（2026-12-17）中
"配置平面"与"交接平面"两部分，是三端（P/D/代理）共享的公共模块：

- 中继配置：每个进程启动时解析一次。非法取值会在启动阶段
  直接抛 RuntimeError 失败，绝不静默降级。
- D 侧交接注册表：接收代理转发的 ``POST /internal/pd/relay/handoff``
  载荷并缓存。调度器只有在 Prompt KV 与交接 ID **两者都到齐**（双条件）
  时才晋升中继请求、发起补算（extend）。
- PrefillAdmission：代理侧的"机会式中继"准入器——每个 P 实例（DP rank）
  同一时刻至多放行一个中继请求，其余走普通 PD。

关联文档：
- 设计方案：METAX_METAX_PD_RELAY_DESIGN_AND_TEST.md
- 机会式实测：cross_machine/moore_metax_opportunistic_20261218/README.md
- 2026-12-18 起 INFINILM_PD_RELAY_POLICY 已删除，启用中继即机会式。
"""

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

# ── 环境变量开关 ──────────────────────────────────────────────────────────
# 中继总开关：0/1。0 时三端全部走原 PD 路径（行为与改动前完全一致）。
PD_RELAY_ENABLE_ENV = "INFINILM_PD_RELAY_ENABLE"
# 硬上限 H：P 侧单请求输出预算上限 C 的上界（C = min(H, 用户 max_tokens)）。
PD_RELAY_MAX_TOKENS_ENV = "INFINILM_PD_RELAY_MAX_TOKENS"
RELAY_DEFAULT_LIMIT_HEADER = "X-InfiniLM-Default-Max-Tokens"

# 交接协议版本号。P/代理/D 三端必须一致，版本不匹配的载荷会被直接拒绝，
# 防止新旧进程混跑时出现语义错乱。
RELAY_PROTOCOL_VERSION = 1

# 一律视为"终态"的交接原因集合：
#   eos_token / stop_string / stop —— 请求自然结束（P 已生成到头）；
#   error / canceled / timeout     —— 异常终止。
# 注意 "length" 不在其中：P 侧的 LENGTH 可能只是它的内部上限 C
# （C = min(H, L)，可能小于用户预算 L），此时请求并未真正结束，
# 需要结合 D 的有效输出预算判定。
RELAY_TERMINAL_REASONS = {
    "eos_token",
    "stop_string",
    "stop",
    "error",
    "canceled",
    "timeout",
}
RELAY_HANDOFF_REASONS = RELAY_TERMINAL_REASONS | {"length", "write_done", "yield_prefill"}


class HandoffConflict(RuntimeError):
    """同一 request_id 已注册了**不同**的交接载荷（幂等冲突）。

    典型场景：代理对同一条 P 流的两次交接 POST 内容不一致——
    说明 P 侧对同一请求冻结了两次不同的结果，属于严重协议错误，
    D 侧应显式报错而不是覆盖旧值。
    """


@dataclass(frozen=True)
class PDRelayConfig:
    """进程级中继配置（不可变，进程启动时解析一次）。

    字段：
        enable     总开关。False = 完全走原 PD 路径。
        max_tokens 硬上限 H，约束 P 侧单请求输出预算 C。
    """

    enable: bool
    max_tokens: int


class PrefillAdmission:
    """机会式中继的准入器：单个代理事件循环内，每个 P 实例（DP rank）一个。

    职责：统计"在途的 P 侧请求"数量，用来判断该 P rank 当前是否空闲。
    三条关键设计：

    1. 计数的是 **P 侧 RPC**（发往 P 的请求），不是未完成的 D 流——
       P 的算力是否空闲只取决于它正在处理多少请求，与 D 无关。
    2. 普通模式的请求**也计入在途集合**（reserve 的 streaming=False 分支
       也会 add）：判断"rank 是否空闲"必须把普通请求算作占用，
       否则中继请求会和普通请求在 P 上抢算力。
    3. 必须在派发任何 RPC **之前**同步完成（无 await 窗口），
       突发并发时才不会出现两个请求同时看到"空闲"而双双中继。
    """

    def __init__(self):
        # 在途 request_id 集合：一个 rank 上所有已派发、尚未完成的 P 请求
        # （含中继与普通两类）。
        self._inflight: set[str] = set()

    def reserve(self, request_id: str, streaming: bool) -> bool:
        """派发前原子预订。返回值 = 该请求是否走中继。

        规则：当且仅当"请求是流式的，且当前 rank 无任何在途请求"
        （即完全空闲）时返回 True（中继）；否则 False（普通 PD）。
        无论返回什么，本请求都会被记入在途集合——普通请求也占 P 的算力。
        """
        use_relay = streaming and not self._inflight
        self._inflight.add(request_id)
        return use_relay

    def release(self, request_id: str) -> None:
        """P 侧任务结束时释放计数。

        释放时机是"P 任务完成"而非"D 流完整结束"——P 一空闲就可以
        接纳下一个中继，D 的收尾（补算+续生成）与此解耦。
        discard 是幂等的：同一请求可能因任务回调 + 断连兜底被释放两次。
        """
        self._inflight.discard(request_id)


def _parse_flag(name: str) -> bool:
    """解析布尔环境变量：只接受 0/1/true/false（大小写不敏感）。

    其它取值一律抛 RuntimeError——宁可启动失败，也不猜测用户意图。
    """
    raw = os.environ.get(name, "0").strip().lower()
    if raw not in ("0", "1", "true", "false"):
        raise RuntimeError(
            f"{name} must be 0/1/true/false, got {raw!r}"
        )
    return raw in ("1", "true")


def _parse_positive_int(name: str, default: int) -> int:
    """解析正整数环境变量：未设置/为空时用默认值，非法值（非整数或 <1）报错。"""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise RuntimeError(
            f"{name} must be a positive integer, got {raw!r}"
        ) from exc
    if value < 1:
        raise RuntimeError(f"{name} must be at least 1, got {raw!r}")
    return value


def get_pd_relay_config() -> PDRelayConfig:
    """解析并校验中继配置（每进程一次，三端各自调用）。

    设计原则（设计文档 §1）：非法取值必须在启动时失败，
    绝不静默降级到某个默认值——否则三端可能带着不一致的参数各自运行。
    """
    enable = _parse_flag(PD_RELAY_ENABLE_ENV)
    maximum = _parse_positive_int(PD_RELAY_MAX_TOKENS_ENV, 128)
    return PDRelayConfig(enable, maximum)


def relay_cap_tokens(user_max_tokens: Optional[int], config: PDRelayConfig) -> int:
    """Return the producer cap. The proxy resolves the D limit before admission."""
    if user_max_tokens is None:
        return config.max_tokens
    if type(user_max_tokens) is not int or user_max_tokens < 1:
        raise ValueError("relay requires a positive effective output limit")
    return min(config.max_tokens, user_max_tokens)


def is_terminal_handoff(
    reason: Optional[str], k: int, user_max_tokens: Optional[int]
) -> bool:
    """判定一次交接是否为"终态"——即 D 侧无需补算、直接完结请求。

    两条判据（满足其一即终态）：
    1. reason 属于 RELAY_TERMINAL_REASONS：请求已在 P 侧自然结束
       （EOS/stop）或异常终止（error/canceled/timeout）。
       注意 "length" 不在此列，因为 P 的 LENGTH 可能只是内部上限 C。
    2. K = L：输出预算用满。K > L 属于无效交接，须在校验时拒绝。
    其余情况（如 reason=length 且 K < L，或 write_done 的提前交接）
    都是非终态：D 需要补算 K 个位置后从 T(K+1) 继续生成。
    """
    if reason is not None and reason in RELAY_TERMINAL_REASONS:
        return True
    if user_max_tokens is not None and k == user_max_tokens:
        return True
    return False


# ── D 侧交接注册表 ────────────────────────────────────────────────────────
# 写入方：inference_server 的 /internal/pd/relay/handoff 端点（HTTP 线程）。
# 读取方：scheduler 的晋升循环（步进线程）——每步检查双条件是否满足。
# 保留有界的已消费指纹，避免 HTTP 重试重新创建一个孤立交接。
_LOCK = threading.Lock()
_HANDOFFS: dict[str, dict[str, Any]] = {}
_CONSUMED: dict[str, tuple[float, bytes]] = {}
_HISTORY_LIMIT = 4096
_HISTORY_SECONDS = 1200.0


def _fingerprint(payload: dict) -> bytes:
    fields = {k: v for k, v in payload.items() if k != "registered_at_monotonic"}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).digest()


def _prune(now: float) -> None:
    # Both dictionaries are ordered by insertion under _LOCK.
    cutoff = now - _HISTORY_SECONDS
    while _CONSUMED:
        key = next(iter(_CONSUMED))
        if len(_CONSUMED) <= _HISTORY_LIMIT and _CONSUMED[key][0] >= cutoff:
            break
        del _CONSUMED[key]
    while _HANDOFFS:
        key = next(iter(_HANDOFFS))
        if _HANDOFFS[key]["registered_at_monotonic"] >= cutoff:
            break
        del _HANDOFFS[key]


def _validate_payload(data: dict) -> dict:
    """校验并规范化交接载荷。非法输入抛 ValueError（端点转 4xx 返回）。

    逐项检查：
    - version   协议版本必须匹配（新旧代码混跑防护）；
    - request_id 非空字符串（注册表主键）；
    - token_ids 非负整数列表（这些是 P 冻结的输出 ID，将被 D 导入）；
    - k         必须等于 len(token_ids)（未填则取列表长度）；
    - reason    必须是协议定义的停止原因；
    - terminal  必须是布尔，D 调度器按有效预算复核。
    额外校验传输标识、文本交接位置与 Prompt 长度。
    """
    if not isinstance(data, dict):
        raise ValueError("handoff payload must be a JSON object")

    version = data.get("version")
    if type(version) is not int or version != RELAY_PROTOCOL_VERSION:
        raise ValueError(f"unsupported handoff protocol version: {version!r}")

    request_id = data.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("handoff payload requires a non-empty request_id")

    token_ids = data.get("token_ids")
    if not isinstance(token_ids, list) or not all(
        type(token_id) is int and token_id >= 0 for token_id in token_ids
    ):
        raise ValueError("handoff token_ids must be a list of non-negative ints")

    k = data.get("k")
    if k is None:
        k = len(token_ids)
    if type(k) is not int or k != len(token_ids):
        raise ValueError("handoff k must equal len(token_ids)")

    reason = data.get("reason")
    if not isinstance(reason, str) or reason not in RELAY_HANDOFF_REASONS:
        raise ValueError("unsupported relay handoff reason")

    terminal = data.get("terminal")
    if not isinstance(terminal, bool):
        raise ValueError("handoff terminal must be a boolean")
    transfer_id = data.get("transfer_id")
    if not isinstance(transfer_id, str) or not transfer_id:
        raise ValueError("missing transfer_id")
    prompt_len = data.get("prompt_len")
    if reason not in {"error", "canceled", "timeout"} and (
        type(prompt_len) is not int or prompt_len < 1 or not k
    ):
        raise ValueError("handoff requires a positive prompt_len and k")
    decoded = data.get("decoded_tokens", k)
    pending = data.get("pending_text", "")
    if type(decoded) is not int or not 0 <= decoded <= k or not isinstance(pending, str):
        raise ValueError("invalid handoff text boundary")
    if reason in RELAY_TERMINAL_REASONS and not terminal:
        raise ValueError("terminal reason requires terminal=true")

    return {
        "request_id": request_id,
        "transfer_id": transfer_id,
        "prompt_len": prompt_len,
        "decoded_tokens": decoded,
        "pending_text": pending,
        "k": k,
        "token_ids": list(token_ids),
        "reason": reason,
        "terminal": terminal,
        "registered_at_monotonic": time.monotonic(),
    }


def register_handoff(data: dict) -> str:
    """Deduplicate complete payloads before and shortly after consumption."""
    payload = _validate_payload(data)
    request_id = payload["request_id"]
    digest = _fingerprint(payload)
    with _LOCK:
        now = time.monotonic()
        _prune(now)
        existing = _HANDOFFS.get(request_id)
        if existing is not None or request_id in _CONSUMED:
            expected = (_fingerprint(existing) if existing is not None
                        else _CONSUMED[request_id][1])
            if expected == digest:
                return "duplicate"
            raise HandoffConflict(f"conflicting handoff for {request_id}")
        payload["registered_at_monotonic"] = now
        _HANDOFFS[request_id] = payload
        return "registered"


def get_handoff(request_id: str) -> Optional[dict]:
    """窥视已注册的交接（不消费）。调度器晋升循环用它实现双条件等待：
    KV 先到、交接未到时返回 None，请求继续等待而不是误晋升。"""
    with _LOCK:
        payload = _HANDOFFS.get(request_id)
        return dict(payload) if payload is not None else None


def pop_handoff(request_id: str) -> Optional[dict]:
    """消费（取出并删除）已注册的交接。调度器在处理完（晋升/终态/失败）
    后调用；complete_requests 也会对收尾请求调用以清理残留。"""
    with _LOCK:
        payload = _HANDOFFS.pop(request_id, None)
        if payload is not None:
            now = time.monotonic()
            _CONSUMED[request_id] = (now, _fingerprint(payload))
            _prune(now)
        return payload
