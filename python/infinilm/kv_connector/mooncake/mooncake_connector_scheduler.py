import logging
from typing import Any, Optional

from infinilm.config.kv_transfer import KVTransferConfig
from infinilm.kv_connector import (
    KVConnectorMetadata,
)
from infinilm.llm import InferenceRequest, RequestStatus

logger = logging.getLogger(__name__)

ReqId = str
TransferId = str


class MooncakeConnectorScheduler:
    def __init__(self, kv_transfer_config: KVTransferConfig, engine_id: str):
        assert kv_transfer_config is not None
        assert engine_id is not None

        self.kv_transfer_config = kv_transfer_config
        self.engine_id = engine_id

        self.is_kv_producer = kv_transfer_config.kv_role == "kv_producer"
        self.is_kv_consumer = kv_transfer_config.kv_role == "kv_consumer"

        logger.info("Initializing MooncakeConnector Scheduler %s", engine_id)

        # Requests that need to start recv/send.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        self._reqs_need_recv: dict[ReqId, tuple[InferenceRequest, list[int]]] = {}
        self._reqs_need_send: dict[ReqId, tuple[InferenceRequest, list[int]]] = {}
        # Reqs to remove from processed set because they're not to send after
        # remote prefill or aborted.
        self._reqs_not_processed: set[TransferId] = set()

    def get_num_new_matched_tokens(
        self, request: InferenceRequest, num_computed_tokens: int
    ) -> tuple[int, bool]:
        """
        Args:
            request(InferenceRequest): the request object.
            num_computed_tokens(int): the number of locally computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the external KV cache beyond what is already computed.
            * true if the external KV cache tokens will be loaded asynchronously (between scheduler steps).
        """
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector get_num_new_matched_tokens: "
            "num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if not params:
            return 0, False

        if params.get("do_remote_prefill"):
            assert not self.is_kv_producer
            token_ids = request.prompt_token_ids or []
            count = len(token_ids) - num_computed_tokens
            if count > 0:
                return count, True

        return 0, False

    def publish_prompt_blocks(
        self,
        request: InferenceRequest,
        block_ids: list[int],
    ) -> None:
        """中继：prefill 刚完成时提前发布 Prompt KV 快照。

        把请求登记进 Mooncake 异步发送待办表（_reqs_need_send），块列表
        是调度器在 prefill 完成时刻取的快照。后续流转：build_connector_meta
        把待办编码进连接器元数据 → worker 侧 sender 向 Mooncake 注册
        SendBlockMeta 并发起异步写 → D 侧拉取完成后回传两个事件：
        finished_sending（P 侧，"写完成即停"封存的触发信号）与
        finished_recving（D 侧，补算双条件之一）。

        与普通 PD 的关键区别：普通 PD 在 request_finished（请求结束时）
        才登记发送，KV 传输与解码是串行的；中继靠这里"提前发布"让
        传输与 P 的中继解码并行——这是"慢传输下首 token 提前"收益
        （S01 实测 TTFT ~3.1s → ~116ms）的实现基础。

        调用方（Scheduler.maybe_publish_relay_prompt_kv）保证：
        - 只传 Prompt 前缀块（ceil(N/256) 个，含尾部不完整块）；
        - 列表是拷贝（快照），之后 decode 追加的块不影响本次传输；
        - 幂等：relay_kv_published 标志防止二次调用。
        """
        params = request.kv_transfer_params
        # 只对"生产者"请求生效（do_remote_decode=True 即 P 侧中继请求）。
        if not params or not params.get("do_remote_decode"):
            return
        # transfer_id 是 P/D 两侧传输对账的键（D 的 pull 按它匹配），
        # 缺失则无法登记，告警后放弃早期发布（回退到结束才发送）。
        if not params.get("transfer_id"):
            logger.warning(
                "relay publish_prompt_blocks: missing transfer_id for %s",
                request.request_id,
            )
            return
        # 登记发送待办：list(block_ids) 是块 ID 列表的拷贝（快照语义）。
        # 之后 P 的 decode 调 append_slot 追加/扩展 block_table 都不会
        # 改变这次已登记的传输内容；worker 侧 sender 消费此表执行
        # 实际的 Mooncake RDMA 异步写。
        self._reqs_need_send[request.request_id] = (request, list(block_ids))

    def update_state_after_alloc(
        self,
        request: InferenceRequest,
        block_ids: list[int],
        num_external_tokens: int,
        block_size: Optional[int] = None,
    ) -> None:
        """
        Args:
            request: the request object.
            block_ids: the list of block IDs allocated for the request,
                specifically for the tokens that will be loaded from the external KV cache.
            num_external_tokens: the number of tokens that will be loaded
                from the external KV cache.
        """
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector update_state_after_alloc: "
            "req_id=%s num_external_tokens=%s, kv_transfer_params=%s",
            request.request_id,
            num_external_tokens,
            params,
        )

        if not params:
            return

        if params.get("do_remote_prefill"):
            assert not self.is_kv_producer
            if all(
                p in params
                for p in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
            ):
                # If remote_blocks and num_external_tokens = 0, we have
                # a full prefix cache hit on the D worker. We need to call
                # send_notif in _read_blocks to free the memory on the P.
                # remote_block_ids = block_ids if num_external_tokens > 0 else []
                if num_external_tokens > 0:
                    assert block_size is not None, (
                        "block_size must be provided when num_external_tokens > 0"
                    )
                    prompt_len = request.get_prompt_length()
                    local_computed_tokens = prompt_len - num_external_tokens
                    assert local_computed_tokens % block_size == 0, (
                        "local_computed_tokens must be divisible by block_size"
                    )
                    start_idx = local_computed_tokens // block_size
                    remote_block_ids = block_ids[start_idx:]
                else:
                    remote_block_ids = []
                self._reqs_need_recv[request.request_id] = (request, remote_block_ids)
            else:
                logger.warning(
                    "Got invalid KVTransferParams: %s. This "
                    "request will not utilize KVTransfer",
                    params,
                )
            # Only trigger 1 KV transfer per request.
            params["do_remote_prefill"] = False

        elif params.get("do_remote_decode"):
            assert not self.is_kv_consumer
            if not params.get("transfer_id"):
                logger.warning("Missing transfer_id in kv_transfer_params from router!")
            else:
                self._reqs_need_send[request.request_id] = (request, [])

    def build_connector_meta(
        self,
    ) -> KVConnectorMetadata | None:
        from .mooncake_connector import MooncakeConnectorMetadata

        meta = MooncakeConnectorMetadata()

        if not self.is_kv_producer:
            for req_id, (req, block_ids) in self._reqs_need_recv.items():
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                )
            self._reqs_need_recv.clear()

        if not self.is_kv_consumer:
            for req_id, (req, block_ids) in self._reqs_need_send.items():
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    load_remote_cache=False,
                )
            self._reqs_need_send.clear()
        meta.reqs_not_processed = self._reqs_not_processed
        self._reqs_not_processed = set()

        return meta

    def request_finished(
        self,
        request: InferenceRequest,
        block_ids: list[int],
        block_size: Optional[int] = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.

        Returns:
            A tuple of (delay_free_blocks, extra_info)
            - delay_free_blocks: whether to delay freeing blocks until async transfer is done.
            - extra_info: additional info for the caller, currently unused.
        """
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector request_finished: req_id=%s, request_status=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            request.status,
            params,
        )

        if not params or not params.get("transfer_id"):
            return False, None

        # Consumer-side error handling.
        if params.get("do_remote_prefill"):
            # If do_remote_prefill is still True when the request is finished,
            # update_state_after_alloc must not have been called (the request
            # must have been aborted before it was scheduled).
            # To avoid stranding the prefill blocks in the prefill instance,
            # we must add empty block_ids to _reqs_need_recv so that our
            # worker side will notify and free blocks in the prefill instance.
            assert not self.is_kv_producer
            self._reqs_need_recv[request.request_id] = (request, [])
            params["do_remote_prefill"] = False
            return False, None

        if not params.get("do_remote_decode"):
            return False, None

        if params.get("relay_kv_published"):
            # 中继：Prompt 块已在 prefill 后提前发布（publish_prompt_blocks
            # 已登记 _reqs_need_send）。请求走到 request_finished 时传输
            # 大概率仍在途——块的所有权归传输，必须返回 delay_free=True
            # 走延迟释放路径（进 pending_free_blocks，等 finished_sending
            # 事件到来由 update_from_output 释放；写完成即封存的请求因
            # finished_sending 已消费，由调度器的 complete_requests 立即
            # 释放）。同时绝不重新登记：快照之后 P 解码追加/扩展的块
            # 不属于 Prompt 传输范围，不应发给 D。
            # Relay: prompt blocks were published right after prefill; the
            # in-flight transfer owns them until finished_sending. Free via
            # the delayed path and never re-register: decode blocks appended
            # after the snapshot are not part of the prompt transfer.
            return len(block_ids) > 0, None

        # Producer-side error and normal handling.
        assert not self.is_kv_consumer
        if request.status != RequestStatus.FINISHED:
            self._reqs_not_processed.add(params["transfer_id"])
            return False, None

        delay_free_blocks = len(block_ids) > 0
        if delay_free_blocks:
            assert block_size is not None, (
                "block_size must be provided when delay_free_blocks is True"
            )
            self._reqs_need_send[request.request_id] = (
                request,
                block_ids,
            )
        return delay_free_blocks, None
