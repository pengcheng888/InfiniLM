"""Mooncake PD 代理服务（用户入口）。

整体角色：用户 → 代理 → { P（prefill 实例）, D（decode 实例）}。
代理是 PD 分离部署的唯一对外入口，负责：

1. 集群握手：启动时通过各 P 的 bootstrap 端口 /query 拿到
   dp_rank → engine_id 映射（D 拉 KV 时要按 engine_id 定位 P）。
2. 请求分发：把每个用户请求拆成"P 侧请求 + D 侧请求"两条转发。
3. 模式选择（机会式中继，2026-12-18 起唯一策略）：
   - 每个 P rank 空闲时，第一个流式请求走【中继】（relay_stream_response）：
     P 一边写 Prompt KV 一边流式产出前 K 个 token 给用户，写完即停；
     交接 ID 经 /internal/pd/relay/handoff 告知 D；D 等 KV+交接双条件
     到齐后一次补算（extend）K 个位置，再从 T(K+1) 续生成。
   - 其余请求走【普通 PD】（send_request + stream_response）：
     P 只做 prefill（max_tokens=1、跳过采样），D 拉取全部 Prompt KV 后
     从头生成——即改动前的原有路径。
4. SSE 合流：中继模式下把 P 流（前段）与 D 流（后段）合并成一条
   用户流，保证恰好一个 [DONE]。

关键文档：METAX_METAX_PD_RELAY_DESIGN_AND_TEST.md（设计）、
cross_machine/moore_metax_opportunistic_20261218/README.md（实测）。
"""

import argparse
import asyncio
import httpx
import ipaddress
import itertools
import json
import os
import urllib
import uuid
import uvicorn
import logging

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

# 中继公共模块（三端共享，见 python/infinilm/llm/relay.py 的详细注释）
from infinilm.llm.relay import (
    RELAY_DEFAULT_LIMIT_HEADER,
    RELAY_HANDOFF_REASONS,
    PrefillAdmission,          # 机会式准入器（每 P rank 一个）
    RELAY_PROTOCOL_VERSION,    # 交接协议版本
    get_pd_relay_config,       # 启动时解析中继环境变量
    is_terminal_handoff,       # 判定交接是否终态
    relay_cap_tokens,          # C = min(H, L)：P 侧输出预算
)

logger = logging.getLogger(__name__)


def maybe_wrap_ipv6_address(hostname):
    """IPv6 地址要包上方括号才能拼进 http://URL（如 http://[::1]:9000）。"""
    try:
        ipaddress.IPv6Address(hostname)
        return f"[{hostname}]"
    except ValueError:
        return hostname


def make_http_address(hostname, port):
    """拼接 http://host:port 形式的地址。"""
    return f"http://{hostname}:{port}"


async def wait_for_cluster_ready(prefill_clients, decode_clients, ready_event):
    """启动握手：确认所有 P/D 健康，并收集 P 的 dp_rank→engine_id 映射。

    - 对每个 P：先轮询 /health 直到进程就绪，再请求
      {bootstrap_addr}/query（bootstrap 是 Mooncake 传输的元数据端口，
      默认 9600）拿 DP 布局。engine_id 是 D 侧 worker 发起 KV 拉取时
      定位目标 P 引擎的标识。
    - 对每个 D 轮询 /health，并保存该实例的默认输出上限。
    - 全部就绪后 set ready_event，此后 /v1/* 请求才放行（否则 503）。
    """
    for prefill_client in prefill_clients:
        while True:
            try:
                response = await prefill_client["client"].get("/health")
                response.raise_for_status()
            except Exception as e:
                await asyncio.sleep(1)  # Wait before retry
                logger.warning(
                    "waiting for handshake with prefill server: %s",
                    prefill_client,
                )
                continue

            response = await prefill_client["client"].get(
                prefill_client["bootstrap_addr"] + "/query"
            )
            response.raise_for_status()
            data = response.json()
            break

        logger.warning("successfully handshake with prefill server!")

        # data 形如 {"0": {"engine_id": "..."}, "1": {...}}：记录每个
        # DP rank 的 engine_id 与 DP 总数，供请求路由使用。
        for dp_rank, engine_info in data.items():
            prefill_client["dp_engine_id"][int(dp_rank)] = engine_info["engine_id"]
        prefill_client["dp_size"] = len(data)

    for decode_client in decode_clients:
        while True:
            try:
                response = await decode_client["client"].get("/health")
                response.raise_for_status()
                raw_limit = response.headers.get(RELAY_DEFAULT_LIMIT_HEADER)
                try:
                    limit = int(raw_limit) if raw_limit else 0
                except ValueError:
                    limit = 0
                decode_client["default_max_tokens"] = limit if limit > 0 else None
                logger.warning("successfully handshake with decode server!")
                break
            except Exception as e:
                await asyncio.sleep(1)
                logger.warning(
                    "waiting for handshake with decode server: %s",
                    decode_client,
                )

    ready_event.set()  # Signal that all prefiller and decoder info has been collected


def prefiller_cycle(prefill_clients):
    """P 实例轮询生成器：按 (实例, dp_rank) 逐个循环。

    多 P 实例时先轮完第一个实例的所有 DP rank，再到下一个实例——
    保证同一实例的各 rank 均匀收到请求。每个 yield 返回
    (client_info, dp_rank)，两者共同决定请求路由到哪个 P 引擎。
    """
    while True:
        for prefill_client in prefill_clients:
            dp_size = prefill_client["dp_size"]
            for dp_rank in range(dp_size):
                yield prefill_client, dp_rank


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI 生命周期：启动时建连接池/解析配置，退出时关闭连接。"""
    # Startup: Initialize client pools for prefiller and decoder services
    app.state.prefill_clients = []
    app.state.decode_clients = []
    app.state.ready = asyncio.Event()

    # PD dynamic relay configuration; invalid combinations fail startup.
    # 解析中继环境变量（enable/H）。非法值在此处直接抛错、进程起不来，
    # 避免三端带着不一致配置运行。
    app.state.pd_relay = get_pd_relay_config()
    logger.info(
        "pd_relay config: enable=%s H=%d",
        app.state.pd_relay.enable,
        app.state.pd_relay.max_tokens,
    )

    # Create prefill clients
    # 为每个 P 建 httpx 异步客户端。timeout=None：SSE 流可能很长，
    # 连接级超时交给操作系统；连接数不限（PD 高并发时每请求一条流）。
    for prefill_url, bootstrap_port in global_args.prefill:
        parsed_url = urllib.parse.urlparse(prefill_url)
        hostname = maybe_wrap_ipv6_address(parsed_url.hostname)
        app.state.prefill_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=prefill_url,
                    limits=httpx.Limits(
                        max_connections=None, max_keepalive_connections=None
                    ),
                ),
                "url": prefill_url,
                # bootstrap 端口：Mooncake 元数据服务（默认 9600），
                # 用于握手时查询 engine_id。
                "bootstrap_addr": make_http_address(hostname, bootstrap_port or 9600),
                "dp_engine_id": {},
            }
        )

    logger.info("global_args: %s", global_args)

    # Create decode clients
    for decode_url in global_args.decode:
        parsed_url = urllib.parse.urlparse(decode_url)
        hostname = maybe_wrap_ipv6_address(parsed_url.hostname)
        app.state.decode_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=decode_url,
                    limits=httpx.Limits(
                        max_connections=None, max_keepalive_connections=None
                    ),
                ),
            }
        )

    # 后台任务：等所有 P/D 就绪并收集 DP 映射，完成后 set ready。
    asyncio.create_task(
        wait_for_cluster_ready(
            app.state.prefill_clients, app.state.decode_clients, app.state.ready
        )
    )
    # 两个轮询器：P 按 (实例, rank) 循环，D 按实例下标循环。
    app.state.prefill_iterator = prefiller_cycle(app.state.prefill_clients)
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))

    yield

    # Shutdown: close all client pools
    for client_info in app.state.prefill_clients:
        await client_info["client"].aclose()

    for client_info in app.state.decode_clients:
        await client_info["client"].aclose()


app = FastAPI(lifespan=lifespan)


def parse_args():
    """命令行参数：本机监听地址 + P/D 服务列表。"""
    parser = argparse.ArgumentParser(description="Mooncake Proxy Server")

    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)

    # Prefill services
    # --prefill URL [BootstrapPort]，可多次出现（多个 P 实例）。
    parser.add_argument(
        "--prefill",
        nargs="+",
        action="append",
        dest="prefill_url_list",
        metavar=("URL", "Bootstrap"),
        help=(
            "Prefill service URL and optional bootstrap file"
            "Can be specified multiple times for multiple services "
            "(e.g., --prefill http://localhost:9000/ prefill_bootstrap.json)"
        ),
    )

    # Decoder services
    # --decode URL，可多次出现（多个 D 实例）。
    parser.add_argument(
        "--decode",
        nargs=1,
        action="append",
        dest="decode_url_list",
        metavar="URL",
        help=(
            "Decoder service URL. Can be specified multiple times for multiple services "
            "(e.g., --decode http://localhost:9001/)"
        ),
    )

    args = parser.parse_args()
    args.prefill = _parse_prefill_urls(args.prefill_url_list)
    args.decode = _parse_decode_urls(args.decode_url_list)

    return args


def _parse_prefill_urls(prefill_url_list):
    """整理 --prefill 参数为 (url, bootstrap_port|None) 元组列表。

    第二个参数缺省或为 'none' → None（该 P 不启用 Mooncake 引导）；
    其余非整数值直接报错。
    """
    if not prefill_url_list:
        return []

    prefill_urls = []

    for url in prefill_url_list:
        prefill_url = url[0]

        if len(url) > 1:
            bootstrap_port_str = url[1]
            if bootstrap_port_str.lower() == "none":
                bootstrap_port = None
            else:
                try:
                    bootstrap_port = int(bootstrap_port_str)
                except ValueError as e:
                    raise ValueError(
                        f"Invalid bootstrap port value: {bootstrap_port_str}. Must be an integer or 'none'."
                    ) from e
        else:
            bootstrap_port = None

        prefill_urls.append((prefill_url, bootstrap_port))

    return prefill_urls


def _parse_decode_urls(decode_url_list):
    """整理 --decode 参数为 URL 列表。"""
    if not decode_url_list:
        return []

    return [url[0] for url in decode_url_list]


def get_next_client(app: FastAPI, service_type: str):
    """从轮询器取下一个后端。P 返回 (client_info, dp_rank)；D 返回 client_info。"""
    if service_type == "prefill":
        return next(app.state.prefill_iterator)
    elif service_type == "decode":
        client_idx = next(app.state.decode_iterator)
        return app.state.decode_clients[client_idx]
    else:
        raise ValueError(f"Unknown service type: {service_type}")


async def forward_request(client_info: dict, api: str, req_data: dict, headers: dict):
    """通用转发：把请求 POST 到后端并以字节流形式 yield 响应体。

    所有后端错误在这里统一映射为 HTTPException（FastAPI 会转成错误响应）：
    - 2xx/4xx：正常转发字节流（4xx 的错误体对用户也有意义，如参数错误）；
    - 5xx：读出错误体、记日志、抛 HTTPException；
    - 连接类错误（ConnectError/RemoteProtocolError/ReadError）→ 502；
    - 其它未预期异常 → 500。
    """
    try:
        async with client_info["client"].stream(
            "POST", api, json=req_data, headers=headers
        ) as response:
            if 200 <= response.status_code < 300 or 400 <= response.status_code < 500:
                async for chunk in response.aiter_bytes():
                    yield chunk
            else:
                error_bytes = await response.aread()
                try:
                    error_body = json.loads(error_bytes)
                except Exception:
                    error_body = error_bytes.decode(errors="replace")
                logger.error(
                    "Backend %s%s returned status %d: %s",
                    client_info.get("url", ""),
                    api,
                    response.status_code,
                    error_body,
                )
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"Backend error {response.status_code}: {error_body}",
                )
    except HTTPException:
        raise
    except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError) as e:
        logger.error(
            "Connection error to %s%s: %s",
            client_info.get("url", ""),
            api,
            e,
        )
        raise HTTPException(
            status_code=502, detail=f"Backend connection error: {e}"
        ) from e
    except httpx.HTTPStatusError as e:
        logger.error(
            "HTTP error from %s%s: %s",
            client_info.get("url", ""),
            api,
            e,
        )
        raise HTTPException(status_code=e.response.status_code, detail=str(e)) from e
    except Exception as e:
        logger.error(
            "Unexpected error forwarding to %s%s: %s",
            client_info.get("url", ""),
            api,
            e,
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=str(e)) from e


async def send_request(
    client_info: dict, dp_rank: int, api: str, req_data: dict, request_id: str
):
    """【普通 PD 路径】向 P 发送 prefill 请求。

    要点：
    - do_remote_decode=True：告诉 P "你只做 prefill，输出交给远端 D"；
    - max_tokens=1：P 只需产出 1 个（哨兵）token——普通 PD 的 P 侧
      跳过采样（负 ID 哨兵语义），这里只是满足请求校验的最小值；
    - stream=True：计时后端只接受流式请求；
    - 响应体本身无价值（forward_request 消费仅为统一错误处理），
      真正的用户输出来自 D。
    - transfer_id = "xfer-{request_id}"：D 侧拉 KV 时按它对账，
      P/D 两侧与中继路径共用同一命名规则。
    """
    req_data = req_data.copy()
    req_data["kv_transfer_params"] = {
        "do_remote_prefill": False,
        "do_remote_decode": True,
        "transfer_id": f"xfer-{request_id}",
    }
    # The timing-enabled backend only accepts streaming requests.
    req_data["stream"] = True
    req_data["max_tokens"] = 1

    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]

    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        # X-data-parallel-rank：多 DP 的 P 靠它把请求路由到正确 rank。
        "X-data-parallel-rank": str(dp_rank),
        # Uncomment in high-concurrency or long-context scenarios (minor performance overhead):
        "Connection": "close",
    }
    # Consume prefill response via forward_request for unified error handling
    async for _ in forward_request(client_info, api, req_data, headers):
        pass


async def stream_response(
    prefill_client_info: dict,
    prefill_dp_rank: int,
    decode_client_info: dict,
    api: str,
    req_data: dict,
    request_id: str,
):
    """【普通 PD 路径】向 D 发送生成请求并把 SSE 字节流透传给用户。

    kv_transfer_params 关键字段：
    - do_remote_prefill=True：D 侧只做 decode，Prompt KV 从远端 P 拉取；
    - remote_bootstrap_addr / remote_engine_id：D 的 worker 靠这两个值
      连上 P 的 Mooncake 传输、定位目标引擎（握手阶段收集的映射）；
    - transfer_id：与 P 侧请求一致，KV 收发按它对账。
    D 侧收到请求后会阻塞等待 KV 拉取完成，然后从最后一个 Prompt token
    开始逐步生成——这就是没有中继时的"等 KV 再出首字"路径。
    """
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        # Uncomment in high-concurrency or long-context scenarios (minor performance overhead):
        "Connection": "close",
    }

    req_data["kv_transfer_params"] = {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_bootstrap_addr": prefill_client_info["bootstrap_addr"],
        "remote_engine_id": prefill_client_info["dp_engine_id"][prefill_dp_rank],
        "transfer_id": f"xfer-{request_id}",
    }

    # Delegate to forward_request for unified error handling
    async for chunk in forward_request(decode_client_info, api, req_data, headers):
        yield chunk


def _effective_limit(req_data: dict, decode: dict) -> int | None:
    """Match inference_server._build_sampling_params on the selected D."""
    nested = req_data.get("sampling_params")
    if not isinstance(nested, dict):
        nested = {}
    for name in ("max_tokens", "max_new_tokens"):
        for source in (req_data, nested):
            value = source.get(name)
            if value is None:
                continue
            if type(value) is not int or value < 1:
                raise HTTPException(
                    status_code=400, detail=f"{name} must be a positive integer"
                )
            return value
    return decode.get("default_max_tokens")


def _relay_stream_error(message: str, code: int = 500) -> str:
    """构造 OpenAI 风格的错误 JSON 片段（SSE data 行的载荷）。"""
    return json.dumps({"error": {"message": message, "code": code}})


async def relay_stream_response(
    prefill_client_info: dict,
    prefill_dp_rank: int,
    decode_client_info: dict,
    api: str,
    req_data: dict,
    request_id: str,
    admission: PrefillAdmission | None = None,
):
    """【中继路径】合并 P 流与 D 流为一条用户 SSE 流。

    数据流（设计文档 §3-4）：

      用户 ◄───── user_q ◄──┬── pump_producer（P 流：前 K 段正文 + 交接事件）
                           └── pump_decode  （D 流：T(K+1) 之后的正文 + [DONE]）

    - P 一边把 Prompt KV 写给 D（RDMA 在途），一边流式产出 T1..TK；
      写完成事件冻结 K 个输出 ID（终块携带 relay_handoff 元数据）。
    - P 流结束后：判定交接（终态与否），POST 给 D 的交接端点。
    - D 等 KV 与交接双条件到齐，一次补算（extend）K 个位置，
      然后从 T(K+1) 续生成直至自然结束（[DONE]）。
    - 两条泵并发运行、共用 user_q；merged() 保证用户只看到一条连续流
      和恰好一个 [DONE]。
    admission 非 None 时，P 泵结束后释放该 rank 的准入计数。
    """
    relay_cfg = prefill_client_info.get("_pd_relay_config")
    user_max_tokens = _effective_limit(req_data, decode_client_info)
    cap_tokens = relay_cap_tokens(user_max_tokens, relay_cfg)  # C = min(H, L)
    transfer_id = f"xfer-{request_id}"

    # ── P 侧请求体 ─────────────────────────────────────────────
    # pd_relay=True 是中继请求的标志：P 会(a)恢复 prefill 采样（要产出 T1），
    # (b)prefill 后立即发布 Prompt KV（提前发布），(c)写完成即冻结输出。
    # max_tokens=C：P 的输出预算（写完成事件先到就先停，见 write_done）。
    p_data = req_data.copy()
    p_data["kv_transfer_params"] = {
        "do_remote_prefill": False,
        "do_remote_decode": True,
        "transfer_id": transfer_id,
        "pd_relay": True,
        "relay_user_limit": user_max_tokens,
    }
    # The timing-enabled backend only accepts streaming requests.
    p_data["stream"] = True
    p_data["max_tokens"] = cap_tokens
    if "max_completion_tokens" in p_data:
        p_data["max_completion_tokens"] = cap_tokens
    if "stream_options" in p_data:
        del p_data["stream_options"]

    # ── D 侧请求体 ─────────────────────────────────────────────
    # pd_relay=True 让 D 走双条件晋升（KV + 交接 ID 都到齐才补算），
    # 而不是普通 PD 的"拉完 KV 即开始生成"。
    d_data = req_data.copy()
    # Pin the limit used for admission and terminal classification on D.
    d_data["max_tokens"] = user_max_tokens
    d_data["kv_transfer_params"] = {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_bootstrap_addr": prefill_client_info["bootstrap_addr"],
        "remote_engine_id": prefill_client_info["dp_engine_id"][prefill_dp_rank],
        "transfer_id": transfer_id,
        "pd_relay": True,
    }

    p_headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        "X-data-parallel-rank": str(prefill_dp_rank),
        "Connection": "close",
    }
    d_headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        "Connection": "close",
    }

    # 两条泵 → 一条合并流的汇集队列；started 记录整体开始时间。
    user_q: asyncio.Queue = asyncio.Queue()
    started = asyncio.get_running_loop().time()

    async def pump_producer():
        """P 流泵：转发正文、采集 token ID、捕获交接、最后 POST 交接。"""
        handoff = None            # P 终块的 relay_handoff 元数据
        streamed_ids = []         # [(relay_seq, relay_token_id)]，校验用
        try:
            async with prefill_client_info["client"].stream(
                "POST", api, json=p_data, headers=p_headers
            ) as response:
                if not (200 <= response.status_code < 300):
                    raise HTTPException(
                        status_code=response.status_code,
                        detail=f"Prefill backend error {response.status_code}",
                    )
                # 逐行解析 SSE：只关心 "data: {...}" 行。
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[len("data: ") :].strip()
                    if not payload or payload == "[DONE]":
                        continue
                    obj = json.loads(payload)
                    if "error" in obj:
                        raise ValueError("producer reported an error")
                    # ① 终块携带交接元数据（k/token_ids/reason/prompt_len）：
                    #    只记录不转发——这是内部协议，用户不可见。
                    relay_meta = obj.get("relay_handoff")
                    if relay_meta is not None:
                        if handoff is not None:
                            raise ValueError("multiple producer handoffs")
                        handoff = relay_meta
                        continue  # internal event, never forwarded to the user
                    # ② 记录 P 已产出的 token（序号+ID），
                    #    供交接后与 handoff 列表做一致性校验。
                    token_id = obj.get("relay_token_id")
                    if token_id is not None:
                        seq = obj.get("relay_seq")
                        if (type(seq) is not int or seq < 0 or type(token_id) is not int
                                or (streamed_ids and seq <= streamed_ids[-1][0])):
                            raise ValueError("invalid producer token sequence")
                        streamed_ids.append((seq, token_id))
                    # ③ 正文帧：转发给用户，但剥离 relay_* 内部字段
                    #    （审查 P1-3：中继内部数据不得泄漏给客户端）。
                    choices = obj.get("choices") or [{}]
                    content = (choices[0].get("delta") or {}).get("content")
                    if content:
                        forward_obj = {
                            key: value
                            for key, value in obj.items()
                            if not key.startswith("relay_")
                        }
                        await user_q.put(
                            json.dumps(forward_obj, ensure_ascii=False)
                        )
                if handoff is None:
                    raise ValueError("missing producer handoff")
                ids = handoff.get("token_ids")
                if (
                    handoff.get("request_id") != request_id
                    or handoff.get("version") != RELAY_PROTOCOL_VERSION
                    or not isinstance(ids, list)
                    or len(ids) != handoff.get("k")
                    or len(ids) > cap_tokens
                    or handoff.get("reason") not in RELAY_HANDOFF_REASONS
                    or any(seq >= len(ids) or ids[seq] != tid for seq, tid in streamed_ids)
                ):
                    raise ValueError("producer stream/handoff mismatch")
        except Exception as e:
            # P 流任何异常：置空 handoff，走 finally 的 error 兜底交接。
            logger.error(
                "relay producer stream error for %s: %s",
                request_id,
                e,
                exc_info=True,
            )
            handoff = None
        finally:
            # P 流结束（正常或异常）都要保证 D 收到一次交接。
            # 异常路径构造 error 交接（K=0）：D 会按终态失败处理，
            # 绝不会让用户流悬挂。
            if handoff is None:
                handoff = {
                    "version": RELAY_PROTOCOL_VERSION,
                    "request_id": request_id,
                    "prompt_len": None,
                    "k": 0,
                    "token_ids": [],
                    "reason": "error",
                }
            # 终态由自然结束或用满 D 的有效输出预算决定。
            terminal = is_terminal_handoff(
                handoff.get("reason"), handoff.get("k", 0), user_max_tokens
            )
            handoff_payload = {
                "version": RELAY_PROTOCOL_VERSION,
                "request_id": request_id,
                "transfer_id": transfer_id,
                "prompt_len": handoff.get("prompt_len"),
                "k": handoff.get("k", 0),
                "token_ids": handoff.get("token_ids", []),
                "decoded_tokens": handoff.get("decoded_tokens", handoff.get("k", 0)),
                "pending_text": handoff.get("pending_text", ""),
                "reason": handoff.get("reason", "unknown"),
                "terminal": terminal,
            }
            # POST 交接给 D 的 /internal/pd/relay/handoff 端点。
            # 非 200（含 409 冲突）视为失败：给用户流推错误帧
            # （审查 P1-3：不能静默忽略交接失败）。
            try:
                handoff_response = await decode_client_info["client"].post(
                    "/internal/pd/relay/handoff", json=handoff_payload, timeout=10.0
                )
                if handoff_response.status_code != 200:
                    raise RuntimeError(
                        "handoff endpoint returned %d: %s"
                        % (
                            handoff_response.status_code,
                            handoff_response.text[:200],
                        )
                    )
            except Exception as e:
                logger.error(
                    "relay handoff POST failed for %s: %s", request_id, e
                )
                await user_q.put(_relay_stream_error(f"relay handoff failed: {e}"))
                await user_q.put("[DONE]")
            else:
                if handoff_payload["reason"] in {"error", "timeout", "canceled"}:
                    await user_q.put(_relay_stream_error("relay producer failed"))
                    await user_q.put("[DONE]")
            logger.info(
                "relay %s: producer done in %.1f ms, K=%d reason=%s terminal=%s",
                request_id,
                (asyncio.get_running_loop().time() - started) * 1000.0,
                handoff_payload["k"],
                handoff_payload["reason"],
                terminal,
            )
            # None 是"本泵结束"哨兵：merged() 收到两条后停止。
            await user_q.put(None)

    async def pump_decode():
        """D 流泵：透明转发 D 的 SSE（T(K+1) 起的正文与 [DONE]）。"""
        try:
            async with decode_client_info["client"].stream(
                "POST", api, json=d_data, headers=d_headers
            ) as response:
                if not (200 <= response.status_code < 300):
                    raise HTTPException(
                        status_code=response.status_code,
                        detail=f"Decode backend error {response.status_code}",
                    )
                # D 帧（正文/[DONE]/错误）原样入队——D 侧不携带 relay_*
                # 内部字段，无需清洗。读到 [DONE] 即可停止消费。
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[len("data: ") :].strip()
                    if not payload:
                        continue
                    await user_q.put(payload)
                    if payload == "[DONE]":
                        return
                raise RuntimeError("decode stream closed without [DONE]")
        except Exception as e:
            # D 流异常：推错误帧 + [DONE]，保证用户流仍然终结。
            logger.error(
                "relay decode stream error for %s: %s", request_id, e, exc_info=True
            )
            await user_q.put(_relay_stream_error(f"decode stream error: {e}"))
            await user_q.put("[DONE]")
        finally:
            await user_q.put(None)

    async def merged():
        """合并生成器：并发两条泵，把 user_q 里的内容按序 yield 给用户。"""
        producer_task = asyncio.create_task(pump_producer())
        # P 泵结束即释放该 rank 的准入计数——P 空闲了就可以接纳下一个
        # 中继请求，不必等 D 的补算与续生成完成。
        if admission is not None:
            producer_task.add_done_callback(lambda _: admission.release(request_id))
        decode_task = asyncio.create_task(pump_decode())
        finished = 0   # 已结束的泵数量（收到 2 个 None 哨兵后退出）
        try:
            while finished < 2:
                item = await user_q.get()
                if item is None:
                    finished += 1
                    continue
                if item == "[DONE]":
                    # DONE terminates both pumps, including a blocked D stream
                    # when posting the handoff has failed.
                    yield "data: [DONE]\n\n"
                    return
                else:
                    yield f"data: {item}\n\n"
        finally:
            # 用户提前断开（generator 被 aclose）时取消未完成的泵。
            for task in (producer_task, decode_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(producer_task, decode_task, return_exceptions=True)

    return merged()


async def _handle_completions(api: str, request: Request):
    """所有 /v1/* 生成接口的统一入口：模式判定 + 分发。

    机会式判定（与 P/D 侧严格一致，见 scheduler._yield_relay_to_prefill）：
      1. 中继总开关开启且请求是流式 → 候选中继；
      2. 准入器：该 P rank 当前无任何在途请求（完全空闲）→ 中继，
         否则普通 PD。普通请求也计入在途集合（占 P 算力）。
    """
    if not request.app.state.ready.is_set():
        raise HTTPException(status_code=503, detail="Service Unavailable")

    try:
        req_data = await request.json()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")

    request_id = f"cmpl-{uuid.uuid4().hex}"

    # 轮询选定目标 P（实例+rank）与 D。
    prefill_client_info, prefill_dp_rank = get_next_client(request.app, "prefill")
    decode_client_info = get_next_client(request.app, "decode")

    # ── 机会式准入 ────────────────────────────────────────────
    cfg = request.app.state.pd_relay
    relay_enabled = bool(cfg.enable and req_data.get("stream", False))
    if relay_enabled:
        # With a legacy D and no explicit budget, ordinary PD lets D apply
        # its own default without P streaming more than the user requested.
        relay_enabled = _effective_limit(req_data, decode_client_info) is not None
    admission = None
    if cfg.enable:
        # The dispatch decision must be identical on P and D. No await
        # between the rank lookup and reservation, even during a burst.
        # （查找 rank 与 reserve 之间不能有 await，否则突发时两个请求
        #   可能同时观察到"空闲"而双双中继。）
        # 每个 (client_info, rank) 一个准入器，懒初始化。
        ranks = prefill_client_info.setdefault("_prefill_admissions", {})
        if prefill_dp_rank not in ranks:
            ranks[prefill_dp_rank] = PrefillAdmission()
        admission = ranks[prefill_dp_rank]
        # reserve 原子判定并计入在途集合（普通请求也占位）。
        relay_enabled = admission.reserve(request_id, relay_enabled)
        logging.getLogger("uvicorn.error").info(
            "pd admission request=%s rank=%s mode=%s",
            request_id, prefill_dp_rank, "relay" if relay_enabled else "plain",
        )
        if relay_enabled:
            # Also cover disconnect before the response generator starts.
            # （客户端在响应生成器启动前就断开的兜底释放路径。）
            owner = asyncio.current_task()
            if owner is not None:
                owner.add_done_callback(lambda _: admission.release(request_id))
    if relay_enabled:
        # Carry the config alongside the client info for the relay flow.
        # 把中继配置挂到 client_info 上传给 relay_stream_response。
        prefill_client_info["_pd_relay_config"] = request.app.state.pd_relay

        # 中继路径的响应生成器：合并流 + 异常转错误帧。
        async def relay_generate_stream():
            try:
                merged = await relay_stream_response(
                    prefill_client_info,
                    prefill_dp_rank,
                    decode_client_info,
                    api,
                    req_data,
                    request_id=request_id,
                    admission=admission,
                )
                async for chunk in merged:
                    yield chunk
            except HTTPException as e:
                logger.error(
                    "Relay error for %s: HTTP %d - %s",
                    request_id,
                    e.status_code,
                    e.detail,
                )
                yield (
                    "data: " + _relay_stream_error(e.detail, e.status_code) + "\n\n"
                ).encode()
                yield b"data: [DONE]\n\n"
            except Exception as e:
                logger.error("Relay error for %s: %s", request_id, e, exc_info=True)
                yield ("data: " + _relay_stream_error(str(e)) + "\n\n").encode()
                yield b"data: [DONE]\n\n"

        return StreamingResponse(
            relay_generate_stream(),
            media_type="text/event-stream",
            headers={"X-Request-Id": request_id},
        )

    # ── 普通 PD 路径 ──────────────────────────────────────────
    # P 侧 fire-and-forget（异步任务 + 统一错误处理），
    # P 完成后释放准入计数（该请求虽不中继，但占用了 rank 空闲窗口）。
    prefill_task = asyncio.create_task(
        send_request(prefill_client_info, prefill_dp_rank, api, req_data, request_id)
    )
    if admission is not None:
        prefill_task.add_done_callback(lambda _: admission.release(request_id))

    # D 侧流式响应：生成内容全部来自 D，透传给用户。
    async def generate_stream():
        try:
            async for chunk in stream_response(
                prefill_client_info,
                prefill_dp_rank,
                decode_client_info,
                api,
                req_data,
                request_id=request_id,
            ):
                yield chunk
        except HTTPException as e:
            logger.error(
                "Decode error for %s: HTTP %d - %s", request_id, e.status_code, e.detail
            )
            yield json.dumps(
                {"error": {"message": e.detail, "code": e.status_code}}
            ).encode()
        except Exception as e:
            logger.error("Stream error for %s: %s", request_id, e, exc_info=True)
            yield json.dumps({"error": {"message": str(e), "code": 500}}).encode()

    return StreamingResponse(generate_stream(), media_type="application/json")


# ── 路由注册：三种 OpenAI 兼容入口都走同一处理逻辑 ─────────────────────────
@app.post("/v1/completions")
async def handle_v1_completions(request: Request):
    return await _handle_completions("/v1/completions", request)


@app.post("/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/chat/completions", request)


@app.post("/v1/chat/completions")
async def handle_v1_chat_completions(request: Request):
    return await _handle_completions("/v1/chat/completions", request)


if __name__ == "__main__":
    # 命令行入口：解析参数后交给 uvicorn 提供服务。
    global global_args
    global_args = parse_args()

    uvicorn.run(app, host=global_args.host, port=global_args.port)
