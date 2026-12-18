"""
Scheduler - Request scheduling and batch management with Paged Attention KV Cache.
"""

import logging
import queue
import time
from typing import List, Optional

import janus

from infinilm.llm.cache_manager import BlockManager, MambaCacheManager
from infinilm.llm.request import (
    FinishReason,
    InferenceRequest,
    RequestStatus,
    TokenOutput,
)
from infinilm.llm.relay import (
    get_handoff,
    get_pd_relay_config,
    is_terminal_handoff,
    pop_handoff,
)

logger = logging.getLogger(__name__)


class SpeculativeCacheOps:
    """Limited cache operations needed by speculative verification."""

    def __init__(self, cache_manager: BlockManager):
        self._cache_manager = cache_manager

    def append_verify_slots(
        self,
        block_table: List[int],
        start_length: int,
        num_slots: int,
    ):
        return self._cache_manager.append_slots(
            block_table,
            start_length,
            num_slots,
        )

    def rollback_to_length(self, block_table: List[int], keep_tokens: int):
        return self._cache_manager.truncate_blocks(block_table, keep_tokens)


class SchedulerOutput:
    """Scheduler output containing scheduled requests and execution phase info."""

    def __init__(
        self,
        scheduled_requests: List[InferenceRequest],
        is_prefill: bool = False,
        speculative_cache_ops: Optional[SpeculativeCacheOps] = None,
        is_extend: bool = False,
    ):
        self.scheduled_requests = scheduled_requests
        self.num_requests = len(scheduled_requests)
        self.is_prefill = is_prefill
        # Relay extend batch: prefill-shaped forward whose inputs are the
        # handoff token IDs at positions N..N+K-1.
        self.is_extend = is_extend
        self.speculative_cache_ops = speculative_cache_ops
        self.kv_connector_metadata = None

    @property
    def prefill_no_prefix(self) -> bool:
        """True when a prefill step has no cached prefix for any request.

        Computed from the same num_local_cached_tokens values the processor
        writes into past_kv_lengths, so the flag always stays consistent
        with the actual model input.
        """
        return self.is_prefill and all(
            req.num_local_cached_tokens == 0 for req in self.scheduled_requests
        )


class Scheduler:
    """Request scheduler with integrated BlockManager for KV cache management.

    Scheduling logic:
    1. Running queue: Check for new blocks needed, update slot_mapping
    2. Waiting queue: Try block reuse (prefix caching), allocate new blocks
    3. Reference counting: Free blocks when requests complete
    """

    def __init__(
        self,
        max_batch_size: int = 16,
        num_blocks: int = 512,
        block_size: int = 256,
        max_num_batched_tokens: int = 1024,
        connector=None,
        has_mamba_cache: bool = False,
        num_mamba_cache_blocks: int | None = None,
        enable_prefix_caching: bool = True,
    ):
        self.waiting_queue = janus.Queue()
        self.running_queue = janus.Queue()
        self.max_batch_size = min(max_batch_size, max_num_batched_tokens)

        self.finished_receiving_kv_req_ids: set[str] = set()
        self.failed_receiving_kv_req_ids: set[str] = set()
        self.pending_free_blocks: dict[str, list[int]] = {}
        self.pending_kv_decode_blocks: int = 0
        self.remote_kv_requests: dict[str, InferenceRequest] = {}
        # Opportunistic relay state.
        self.relay_config = get_pd_relay_config()
        self.relay_active_requests: dict[str, InferenceRequest] = {}
        self.extend_ready: dict[str, InferenceRequest] = {}
        self._last_was_extend = False
        # Relay finish frames produced by the scheduler thread; drained into
        # the engine's ordered pending channel after each step (review P1-2).
        self.relay_seal_pending: list = []
        self._pending_timing_events: list[dict] = []

        self.cache_manager = BlockManager(num_blocks=num_blocks, block_size=block_size)
        self.has_mamba_cache = has_mamba_cache
        self.mamba_cache_manager = (
            MambaCacheManager(num_mamba_cache_blocks or max(2, num_blocks // 4))
            if has_mamba_cache
            else None
        )
        self.speculative_cache_ops = SpeculativeCacheOps(self.cache_manager)
        self.block_size = block_size
        self.max_num_batched_tokens = max_num_batched_tokens
        self.connector = connector
        self.enable_prefix_caching = enable_prefix_caching

    def add_request(self, request: InferenceRequest):
        if request is not None:
            prompt_length = request.get_prompt_length()
            if prompt_length > self.max_num_batched_tokens:
                raise ValueError(
                    f"Request prompt contains {prompt_length} tokens, exceeding "
                    f"max_num_batched_tokens={self.max_num_batched_tokens}"
                )
            # TODO: Remove the multimodal exclusion once media-aware prefix
            # hashing and model-side cache-boundary handling are supported.
            request.initialize_block_hashes(
                self.block_size,
                self.enable_prefix_caching
                and not self.has_mamba_cache
                and not request.has_multimodal_inputs,
            )
            request.status = RequestStatus.WAITING
            if request.timing is not None:
                request.timing.scheduler_enqueue_before_at_ns = time.monotonic_ns()
            self.waiting_queue.sync_q.put(request)

    def _exceeds_token_budget(
        self,
        current_num_batched_tokens: int,
        num_tokens_this_step: int,
        num_scheduled_requests: int,
    ) -> bool:
        """Return True when adding this request should be deferred for token budget.

        A single request is always allowed to make progress, even if it is larger
        than max_num_batched_tokens.
        """
        if num_scheduled_requests == 0:
            return False
        return (
            current_num_batched_tokens + num_tokens_this_step
            > self.max_num_batched_tokens
        )

    def _seal_relay(self, req: InferenceRequest, reason: str) -> None:
        """Commit the current prefix once. Keep any in-flight KV blocks pinned."""
        req.finish_reason = FinishReason.LENGTH
        req.relay_stop_reason = reason
        if req._output_queue is not None:
            final = TokenOutput(
                request_id=req.request_id,
                token_id=-1,
                # A possible stop-string prefix belongs to D until resolved.
                token_text="",
                finished=True,
                finish_reason=req.finish_reason,
                generated_text=req.generated_text,
            )
            self.relay_seal_pending.append(
                (req.output_queue.async_q, final)
            )
        req.mark_finished(req.finish_reason)
        self.complete_requests([req])

    def _yield_relay_to_prefill(self) -> bool:
        """Called between forwards, before admitting another P prefill.

        Drain only existing producer requests. A connector-only step sends
        their ordered final frames before a potentially long prefill starts.
        """
        if not (
            self.relay_config.enable
            and self.relay_active_requests
            and not self.waiting_queue.sync_q.empty()
        ):
            return False
        running = self.running_queue.sync_q
        sealed = False
        for _ in range(running.qsize()):
            req = running.get_nowait()
            if req.request_id not in self.relay_active_requests:
                running.put(req)
                continue
            if req.is_finished() or req.is_aborted():
                if not req.is_finished():
                    req.mark_canceled()
                self.complete_requests([req])
                continue
            if req.relay_write_failed:
                self._fail_relay_request(req, FinishReason.ERROR)
                sealed = True
                continue
            reason = "write_done" if req.relay_write_done else "yield_prefill"
            self._seal_relay(req, reason)
            sealed = True
        return sealed

    def _connector_step(self) -> SchedulerOutput:
        out = SchedulerOutput(
            scheduled_requests=[], speculative_cache_ops=self.speculative_cache_ops
        )
        if self.connector is not None:
            out.kv_connector_metadata = self.connector.build_connector_meta()
        return out

    def schedule(self) -> Optional[SchedulerOutput]:
        """Schedule and return batch of requests to execute."""
        deferred_requests = []
        scheduled_requests = []
        is_prefill = False
        current_num_batched_tokens = 0
        current_prefill_extra_blocks = 0

        if self._yield_relay_to_prefill():
            return self._connector_step()

        # Process Waiting queue (prefill phase)
        while (
            len(scheduled_requests) < self.max_batch_size
            and current_num_batched_tokens < self.max_num_batched_tokens
        ):
            try:
                req = self.waiting_queue.sync_q.get_nowait()
            except queue.Empty:
                break
            # Skip requests that were already finished (e.g., timed out/canceled while waiting)
            if req.is_finished():
                self.complete_requests([req])
                continue

            # Skip-sampling is a batch-wide decision on P. Never mix a
            # producer that must sample T1 with producers that must not.
            if self.relay_config.enable and scheduled_requests:
                first = scheduled_requests[0].kv_transfer_params or {}
                current = req.kv_transfer_params or {}
                if (first.get("do_remote_decode") or current.get("do_remote_decode")) and (
                    bool(first.get("pd_relay")) != bool(current.get("pd_relay"))
                ):
                    deferred_requests.append(req)
                    break

            if req.num_computed_tokens == 0:
                if self.has_mamba_cache:
                    cached_block_table = []
                    num_local_computed_tokens = 0
                    load_kv_async = False
                    num_external_computed_tokens = 0
                else:
                    if self.enable_prefix_caching:
                        (
                            cached_block_table,
                            num_local_computed_tokens,
                        ) = self.cache_manager.get_computed_blocks(
                            req.block_hashes, req.get_prompt_length() - 1
                        )
                    else:
                        cached_block_table = []
                        num_local_computed_tokens = 0
                    if self.connector is not None:
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                req, num_local_computed_tokens
                            )
                        )
                        num_external_computed_tokens = ext_tokens
                    else:
                        load_kv_async = False
                        num_external_computed_tokens = 0

                available_cached_tokens = (
                    num_local_computed_tokens + num_external_computed_tokens
                )
                _kv_params = req.kv_transfer_params or {}
                _relay_recv = (
                    self.relay_config.enable
                    and _kv_params.get("pd_relay")
                    and _kv_params.get("do_remote_prefill")
                )
                num_computed_tokens = min(
                    available_cached_tokens,
                    max(req.get_prompt_length() - (0 if _relay_recv else 1), 0),
                )
                num_new_tokens = req.get_prompt_length() - num_computed_tokens

                # Early token budget check: skip can_accept_request and allocate_slots
                # for requests that would exceed the per-schedule token budget.
                if not load_kv_async:
                    num_tokens_this_step = req.get_prompt_length() - num_computed_tokens
                    if self._exceeds_token_budget(
                        current_num_batched_tokens,
                        num_tokens_this_step,
                        len(scheduled_requests),
                    ):
                        if num_local_computed_tokens > 0:
                            self.cache_manager.free_blocks(cached_block_table)
                        deferred_requests.append(req)
                        break

                if not self.can_accept_request(
                    req,
                    num_local_computed_tokens,
                    current_prefill_extra_blocks,
                ):
                    logger.warning(
                        "Insufficient KV cache blocks for request %s, deferring.",
                        req.request_id,
                    )

                    if num_local_computed_tokens > 0:
                        self.cache_manager.free_blocks(cached_block_table)
                    deferred_requests.append(req)
                    break

                allocation = self.cache_manager.allocate_slots(
                    num_new_tokens,
                    num_computed_tokens=num_computed_tokens,
                    cached_block_table=cached_block_table,
                )

                if allocation is None:
                    logger.warning(
                        "Failed to allocate KV cache blocks for request: %s",
                        req.request_id,
                    )
                    if num_local_computed_tokens > 0:
                        self.cache_manager.free_blocks(cached_block_table)
                    deferred_requests.append(req)
                    break
                req_blocks, slot_mapping = allocation

                if self.has_mamba_cache and req.mamba_cache_index is None:
                    req.mamba_cache_index = self.mamba_cache_manager.allocate()
                    if req.mamba_cache_index is None:
                        self.cache_manager.free_blocks(req_blocks)
                        logger.warning(
                            "Insufficient mamba cache rows for request %s, deferring.",
                            req.request_id,
                        )
                        deferred_requests.append(req)
                        break

                req.block_table = req_blocks
                req.slot_mapping = slot_mapping
                req.num_blocks = len(req_blocks)
                req.num_local_cached_tokens = (
                    num_local_computed_tokens if load_kv_async else num_computed_tokens
                )
                req.num_cache_indexed_blocks = len(cached_block_table)
                req.num_computed_tokens = num_computed_tokens

                if self.connector is not None:
                    self.connector.update_state_after_alloc(
                        req,
                        req.block_table,
                        num_external_computed_tokens,
                        self.block_size,
                    )
            else:
                load_kv_async = False
                num_tokens_this_step = (
                    req.get_prompt_length() - req.num_local_cached_tokens
                )
                if self._exceeds_token_budget(
                    current_num_batched_tokens,
                    num_tokens_this_step,
                    len(scheduled_requests),
                ):
                    deferred_requests.append(req)
                    break
                self.commit_computed_tokens(req, req.num_computed_tokens)

            if load_kv_async:
                req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                self.remote_kv_requests[req.request_id] = req
                self.pending_kv_decode_blocks += (
                    req.sampling_params.max_tokens + self.block_size - 1
                ) // self.block_size
                continue

            current_prefill_extra_blocks += self._get_prefill_extra_blocks(req)
            scheduled_requests.append(req)

            num_tokens_this_step = req.get_prompt_length() - req.num_local_cached_tokens
            current_num_batched_tokens += num_tokens_this_step

            req.status = RequestStatus.RUNNING
            if (
                self.relay_config.enable
                and (req.kv_transfer_params or {}).get("pd_relay")
                and (req.kv_transfer_params or {}).get("do_remote_decode")
            ):
                self.relay_active_requests[req.request_id] = req

        if deferred_requests:
            for req in deferred_requests:
                self.waiting_queue.sync_q.put(req)

        # Return prefill batch if any waiting requests were scheduled
        if scheduled_requests:
            is_prefill = True
            scheduler_output = SchedulerOutput(
                scheduled_requests=scheduled_requests,
                is_prefill=is_prefill,
                speculative_cache_ops=self.speculative_cache_ops,
            )
            if self.connector is not None:
                meta = self.connector.build_connector_meta()
                scheduler_output.kv_connector_metadata = meta
            return scheduler_output

        # Relay extend phase. Alternation applies only when both extend and
        # decode have runnable work; when the decode queue is empty, extend
        # runs every step so promotion can never starve (review P0-2).
        if self.extend_ready:
            for stale in list(self.extend_ready.values()):
                if stale.is_finished():
                    self.extend_ready.pop(stale.request_id, None)
                    self.complete_requests([stale])
            if self.extend_ready:
                has_decode_work = not self.running_queue.sync_q.empty()
                if self.extend_ready and (
                    not has_decode_work or not self._last_was_extend
                ):
                    extend_output = self._build_extend_batch()
                    if extend_output is not None:
                        self._last_was_extend = True
                        if self.connector is not None:
                            extend_output.kv_connector_metadata = (
                                self.connector.build_connector_meta()
                            )
                        return extend_output

        # Process Running queue (decode phase)
        while len(scheduled_requests) < self.max_batch_size:
            try:
                req = self.running_queue.sync_q.get_nowait()
            except queue.Empty:
                break
            # Skip requests that were already finished (e.g., timed out/canceled while running)
            if req.is_finished():
                self.complete_requests([req])
                continue
            if req.relay_write_failed:
                self._fail_relay_request(req, FinishReason.ERROR)
                continue
            if req.relay_write_done:
                self._seal_relay(req, "write_done")
                continue

            # Decode phase: allocate slot for newly generated token
            req.block_table, new_slot = self.cache_manager.append_slot(
                req.block_table, req.get_total_length()
            )
            req.slot_mapping = [new_slot]
            req.num_blocks = len(req.block_table)
            req.num_local_cached_tokens = req.get_total_length() - 1
            scheduled_requests.append(req)

        # Promote completed remote KV transfers (lower priority than running queue).
        # Cleanup (is_finished, failed re-queue) runs unconditionally; batch append only if slots remain.
        if self.connector is not None and self.remote_kv_requests:
            for req_id in list(self.remote_kv_requests.keys()):
                req = self.remote_kv_requests[req_id]
                if req.is_finished():
                    self.complete_requests([req])
                    continue
                if (
                    self.relay_config.enable
                    and (req.kv_transfer_params or {}).get("pd_relay")
                ):
                    handoff = get_handoff(req_id)
                    if handoff is not None:
                        params = req.kv_transfer_params
                        limit = req.sampling_params.max_tokens
                        # The local sampling budget is authoritative, even if
                        # an older proxy did not know the backend default.
                        terminal = is_terminal_handoff(
                            handoff["reason"], handoff["k"], limit
                        )
                        if (
                            handoff["transfer_id"] != params.get("transfer_id")
                            or (
                                handoff["prompt_len"] != req.get_prompt_length()
                                and handoff["reason"] not in ("error", "timeout", "canceled")
                            )
                            or handoff["k"] > self.relay_config.max_tokens
                            or (limit is not None and handoff["k"] > limit)
                            or (handoff["terminal"] and not terminal)
                        ):
                            logger.error("relay: invalid handoff binding for %s", req_id)
                            self._fail_relay_request(req, FinishReason.ERROR)
                            continue
                        if terminal:
                            # complete_requests owns remote receive accounting.
                            # It can see a completion already consumed by this
                            # scheduler, or pin the blocks until it arrives.
                            self._finish_relay_terminal(req, handoff)
                            continue
                if req_id in self.failed_receiving_kv_req_ids:
                    if (
                        self.relay_config.enable
                        and (req.kv_transfer_params or {}).get("pd_relay")
                    ):
                        # Relay requests must not silently restart generation:
                        # the user already saw the producer's partial output.
                        pop_handoff(req_id)
                        self.update_waiting_for_remote_kv(req)
                        self._fail_relay_request(req, FinishReason.ERROR)
                        continue
                    logger.warning(
                        f"Request {req_id[:8]}... failed receiving KV, re-queuing for prefill."
                    )
                    self.update_waiting_for_remote_kv(req)
                    req.status = RequestStatus.WAITING
                    self.waiting_queue.sync_q.put(req)
                elif req_id in self.finished_receiving_kv_req_ids:
                    _kv_params = req.kv_transfer_params or {}
                    if self.relay_config.enable and _kv_params.get("pd_relay"):
                        # The snapshot above was validated against this request.
                        if handoff is None:
                            # Dual condition: KV ready, handoff IDs not yet
                            # arrived. Keep waiting; recheck next schedule().
                            continue
                        pop_handoff(req_id)
                        self.update_waiting_for_remote_kv(req)
                        self._prepare_relay_extend(req, handoff)
                        continue
                    if len(scheduled_requests) < self.max_batch_size:
                        logger.info(
                            f"Request {req_id[:8]}... finished receiving KV, scheduling for decode."
                        )
                        self.update_waiting_for_remote_kv(req)
                        req.status = RequestStatus.RUNNING
                        scheduled_requests.append(req)
                    else:
                        break  # Defer promotion to next schedule() if batch is full

        # Return decode batch if any running requests were scheduled
        if scheduled_requests:
            self._last_was_extend = False
            is_prefill = False
            scheduler_output = SchedulerOutput(
                scheduled_requests=scheduled_requests,
                is_prefill=is_prefill,
                speculative_cache_ops=self.speculative_cache_ops,
            )

            if self.connector is not None:
                meta = self.connector.build_connector_meta()
                scheduler_output.kv_connector_metadata = meta
            return scheduler_output

        if self.connector is not None:
            return self._connector_step()

        return None

    def update_waiting_for_remote_kv(self, request: InferenceRequest):
        self.remote_kv_requests.pop(request.request_id, None)
        self.pending_kv_decode_blocks -= (
            request.sampling_params.max_tokens + self.block_size - 1
        ) // self.block_size
        if request.request_id in self.failed_receiving_kv_req_ids:
            if request.num_computed_tokens:
                self.commit_computed_tokens(request, request.num_computed_tokens)
                request.slot_mapping = self.cache_manager.update_blocks_slot(
                    request.block_table,
                    request.num_computed_tokens,
                    request.get_prompt_length(),
                )
                request.num_local_cached_tokens = request.num_computed_tokens
            else:
                self.cache_manager.free_blocks(request.block_table)
                request.block_table = []
                request.slot_mapping = []
                request.num_local_cached_tokens = 0
            self.failed_receiving_kv_req_ids.discard(request.request_id)
        else:
            self.commit_computed_tokens(request, request.num_computed_tokens)
            request.num_local_cached_tokens = request.num_computed_tokens
        self.finished_receiving_kv_req_ids.discard(request.request_id)

    def maybe_publish_relay_prompt_kv(self, request: InferenceRequest) -> None:
        """Relay: publish the read-only prompt KV snapshot right after prefill.

        Called from LLMEngine.step() once a prefill batch has completed so the
        async Mooncake write overlaps with the producer's relay decode steps.
        Snapshot the block IDs covering the prompt, including a partial
        final block. This does not copy the underlying KV storage.
        """
        if not self.relay_config.enable or self.connector is None:
            return
        params = request.kv_transfer_params or {}
        if not (params.get("pd_relay") and params.get("do_remote_decode")):
            return
        if params.get("relay_kv_published"):
            return
        if request.is_finished():
            return
        prompt_len = request.get_prompt_length()
        num_prompt_blocks = (prompt_len + self.block_size - 1) // self.block_size
        block_ids = list(request.block_table[:num_prompt_blocks])
        if len(block_ids) < num_prompt_blocks:
            logger.warning(
                "relay: incomplete prompt blocks for %s, skipping early publication",
                request.request_id,
            )
            return
        params["relay_kv_published"] = True
        self.connector.publish_prompt_blocks(request, block_ids)
        logger.info(
            "relay: published %d prompt KV blocks for %s (N=%d)",
            num_prompt_blocks,
            request.request_id,
            prompt_len,
        )

    def _prepare_relay_extend(self, request: InferenceRequest, handoff: dict) -> None:
        """Import handoff IDs and prepare the request for an extend batch."""
        ids = list(handoff.get("token_ids") or [])
        k = len(ids)
        if k < 1:
            logger.error(
                "relay: empty handoff for %s, failing request", request.request_id
            )
            self._fail_relay_request(request, FinishReason.ERROR)
            return
        for token_id in ids:
            request.append_generated_token_id(token_id)
        # Carry an incomplete UTF-8 sequence and a possible stop-string
        # prefix across the boundary. Do not replay text already emitted by P.
        request._token_decode_offset = handoff["decoded_tokens"]
        request.generated_text = handoff["pending_text"]
        request._text_output_offset = 0
        request.relay_extend_ids = ids
        n = request.get_prompt_length()
        try:
            request.block_table, slots = self.cache_manager.append_slots(
                request.block_table, n + 1, k
            )
        except (ValueError, RuntimeError) as exc:
            logger.error(
                "relay: extend slot allocation failed for %s: %s",
                request.request_id,
                exc,
            )
            self._fail_relay_request(request, FinishReason.ERROR)
            return
        request.slot_mapping = slots
        request.num_blocks = len(request.block_table)
        request.num_local_cached_tokens = n
        self.extend_ready[request.request_id] = request
        logger.info(
            "relay: extend ready %s K=%d N=%d",
            request.request_id,
            k,
            n,
        )

    def _finish_relay_terminal(self, request: InferenceRequest, handoff: dict) -> None:
        """Terminal handoff: the producer ended the request naturally."""
        reason = handoff.get("reason")
        if reason == "eos_token":
            finish = FinishReason.EOS_TOKEN
        elif reason in ("stop_string", "stop"):
            finish = FinishReason.STOP_STRING
        elif reason in ("error", "timeout", "canceled"):
            self._fail_relay_request(request, FinishReason.ERROR)
            return
        else:
            finish = FinishReason.LENGTH
        request.finish_reason = finish
        if request._output_queue is not None:
            final = TokenOutput(
                request_id=request.request_id,
                token_id=-1,
                token_text="",
                finished=True,
                finish_reason=finish,
                generated_text="",
            )
            self.relay_seal_pending.append(
                (request.output_queue.async_q, final)
            )
        request.mark_finished(finish)
        self.complete_requests([request])
        if logger.isEnabledFor(logging.INFO):
            logger.info(
                "relay: terminal cleanup %s pending=%s remote=%d reserved=%d",
                request.request_id, request.request_id in self.pending_free_blocks,
                len(self.remote_kv_requests), self.pending_kv_decode_blocks,
            )
        logger.info(
            "relay: terminal handoff %s reason=%s",
            request.request_id,
            reason,
        )

    def _fail_relay_request(self, request: InferenceRequest, reason: FinishReason) -> None:
        """Explicit relay failure: never silently restart generation."""
        request.finish_reason = reason
        if request._output_queue is not None:
            final = TokenOutput(
                request_id=request.request_id,
                token_id=-1,
                token_text="",
                finished=True,
                finish_reason=reason,
                generated_text="",
            )
            self.relay_seal_pending.append(
                (request.output_queue.async_q, final)
            )
        request.mark_failed(reason)
        self.complete_requests([request])

    def drain_relay_seal_pending(self) -> list:
        """Return scheduler-produced relay finish frames (ordered channel)."""
        sealed = self.relay_seal_pending
        self.relay_seal_pending = []
        return sealed

    def _build_extend_batch(self) -> Optional[SchedulerOutput]:
        """Form a relay extend batch.

        Soft policy: at most 4 requests / 128 new tokens, further capped by
        the engine's max_batch_size and max_num_batched_tokens (review P1-7).
        A single request may exceed the soft token budget but never the hard
        engine limit, so promotion cannot stall behind its own budget.
        """
        max_requests = min(4, max(1, self.max_batch_size))
        token_budget = min(128, self.max_num_batched_tokens)
        chosen: List[InferenceRequest] = []
        total_k = 0
        for req in list(self.extend_ready.values()):
            if req.is_finished():
                self.extend_ready.pop(req.request_id, None)
                self.complete_requests([req])
                continue
            k = len(req.relay_extend_ids or [])
            if chosen and (
                len(chosen) >= max_requests or total_k + k > token_budget
            ):
                break
            if not chosen and k > self.max_num_batched_tokens:
                logger.error(
                    "relay: extend K=%d exceeds max_num_batched_tokens=%d "
                    "for %s; failing request",
                    k,
                    self.max_num_batched_tokens,
                    req.request_id,
                )
                self.extend_ready.pop(req.request_id, None)
                self._fail_relay_request(req, FinishReason.ERROR)
                continue
            chosen.append(req)
            total_k += k
        if not chosen:
            return None
        for req in chosen:
            self.extend_ready.pop(req.request_id, None)
        logger.info(
            "relay: scheduling extend batch of %d requests (total K=%d)",
            len(chosen),
            total_k,
        )
        return SchedulerOutput(
            scheduled_requests=chosen,
            is_prefill=True,
            is_extend=True,
            speculative_cache_ops=self.speculative_cache_ops,
        )

    def complete_requests(self, requests: List[InferenceRequest]):
        """Handle completed requests and free their blocks."""
        for req in requests:
            if req.status in [
                RequestStatus.FINISHED,
                RequestStatus.CANCELED,
                RequestStatus.FAILED,
                RequestStatus.TIMEOUT,
            ]:
                self.relay_active_requests.pop(req.request_id, None)
                self.extend_ready.pop(req.request_id, None)
                pop_handoff(req.request_id)
                delay_free_blocks = False
                if self.connector is not None:
                    delay_free_blocks, _ = self.connector.request_finished(
                        req, req.block_table, self.block_size
                    )
                    if (
                        delay_free_blocks
                        and (req.kv_transfer_params or {}).get("relay_kv_published")
                        and (req.relay_write_done or req.relay_write_failed)
                    ):
                        # The producer already consumed the final send result.
                        delay_free_blocks = False

                if req.request_id in self.remote_kv_requests:
                    self.pending_kv_decode_blocks -= (
                        req.sampling_params.max_tokens + self.block_size - 1
                    ) // self.block_size
                    self.remote_kv_requests.pop(req.request_id, None)
                    if req.request_id in self.finished_receiving_kv_req_ids:
                        self.finished_receiving_kv_req_ids.discard(req.request_id)
                        self.failed_receiving_kv_req_ids.discard(req.request_id)
                    else:
                        delay_free_blocks = True
                if req.block_table and not delay_free_blocks:
                    self.cache_manager.free_blocks(req.block_table)
                elif req.block_table and delay_free_blocks:
                    self.pending_free_blocks[req.request_id] = list(req.block_table)
                if self.mamba_cache_manager is not None:
                    self.mamba_cache_manager.free(req.mamba_cache_index)
                    req.mamba_cache_index = None

                if req.status == RequestStatus.CANCELED:
                    logger.info(
                        f"Request {req.request_id[:8]}... canceled: {req.finish_reason}"
                    )
                elif req.status == RequestStatus.FAILED:
                    logger.error(
                        f"Request {req.request_id[:8]}... failed: {req.finish_reason}"
                    )
                elif req.status == RequestStatus.TIMEOUT:
                    logger.error(
                        f"Request {req.request_id[:8]}... timed out: {req.finish_reason}"
                    )
            else:
                # Still running, put back in running queue
                self.running_queue.sync_q.put(req)

    def can_accept_request(
        self,
        request: InferenceRequest,
        num_local_computed_tokens: int,
        current_prefill_extra_blocks: int = 0,
    ) -> bool:
        if (
            self.mamba_cache_manager is not None
            and request.mamba_cache_index is None
            and not self.mamba_cache_manager.can_allocate()
        ):
            return False

        total_required_blocks = 0

        # Calculate blocks needed for running requests
        running_queue_size = self.running_queue.sync_q.qsize()
        for _ in range(running_queue_size):
            req = self.running_queue.sync_q.get()
            remaining_tokens = (
                req.sampling_params.max_tokens - req.get_num_generated_tokens()
            )
            num_blocks_needed = (
                remaining_tokens + self.block_size - 1
            ) // self.block_size
            total_required_blocks += num_blocks_needed
            self.running_queue.sync_q.put(req)

        # Calculate blocks needed for the new request
        total_length = request.get_prompt_length() - num_local_computed_tokens
        total_length += request.sampling_params.max_tokens
        num_blocks_needed = (total_length + self.block_size - 1) // self.block_size
        total_required_blocks += num_blocks_needed

        # Include decode headroom for WAITING_FOR_REMOTE_KVS requests, which
        # hold prompt blocks but will also need decode blocks once promoted.
        total_required_blocks += self.pending_kv_decode_blocks

        # Relay: extend-ready requests already hold their prompt and extend
        # blocks but still need their remaining decode blocks. Count a
        # conservative upper bound so new admissions cannot oversubscribe
        # the pool (review P0-3).
        for ready_req in self.extend_ready.values():
            total_needed = (
                ready_req.get_prompt_length()
                + ready_req.sampling_params.max_tokens
                + self.block_size - 1
            ) // self.block_size
            total_required_blocks += max(
                0, total_needed - len(ready_req.block_table)
            )

        # Include decode headroom for requests accepted earlier in this batch.
        total_required_blocks += current_prefill_extra_blocks

        # Compare with total usable blocks in cache manager
        return total_required_blocks <= self.cache_manager.get_total_usable_blocks()

    def _get_prefill_extra_blocks(self, request: InferenceRequest) -> int:
        total_length = request.get_prompt_length()
        total_length += request.sampling_params.max_tokens
        total_required_blocks = (total_length + self.block_size - 1) // self.block_size
        return max(total_required_blocks - len(request.block_table), 0)

    def commit_computed_tokens(
        self, request: InferenceRequest, num_computed_tokens: int
    ) -> None:
        if not self.enable_prefix_caching or self.has_mamba_cache:
            return

        indexed_blocks = request.num_cache_indexed_blocks
        target_blocks = min(
            num_computed_tokens // self.block_size,
            len(request.block_table),
            len(request.block_hashes),
        )
        if target_blocks == indexed_blocks:
            return

        request.num_cache_indexed_blocks = self.cache_manager.publish_computed_blocks(
            request.block_table,
            request.block_hashes,
            request.num_cache_indexed_blocks,
            num_computed_tokens,
        )

    def update_from_output(self, model_output):
        if self.connector is None or model_output.kv_connector_output is None:
            return

        finished_recving_req_ids = (
            getattr(model_output.kv_connector_output, "finished_recving", None) or []
        )
        finished_sending_req_ids = (
            getattr(model_output.kv_connector_output, "finished_sending", None) or []
        )
        failed_recving_req_ids = (
            getattr(model_output.kv_connector_output, "failed_recving", None) or []
        )
        invalid_block_ids = (
            getattr(model_output.kv_connector_output, "invalid_block_ids", None) or []
        )
        timing_stats = (
            getattr(model_output.kv_connector_output, "kv_connector_stats", None)
            or {}
        )
        if isinstance(timing_stats, dict):
            self._pending_timing_events.extend(timing_stats.values())

        # A failed receive is also a final receive. Handle either a
        # combined completion snapshot or a failure-only notification.
        for req_id in set(finished_recving_req_ids).union(failed_recving_req_ids):
            if req_id in self.pending_free_blocks:
                # Aborted request: transfer complete, now safe to free blocks.
                self.cache_manager.free_blocks(self.pending_free_blocks.pop(req_id))
                logger.debug("KV receive drained after request completion: %s", req_id)
            elif req_id in self.remote_kv_requests:
                # Active request: mark ready for promotion in schedule().
                self.finished_receiving_kv_req_ids.add(req_id)
            # else: already processed or unknown, discard to avoid stale entries.
        for req_id in finished_sending_req_ids:
            self.cache_manager.free_blocks(self.pending_free_blocks.pop(req_id, []))
            relay_req = self.relay_active_requests.get(req_id)
            if relay_req is not None and not relay_req.is_finished():
                # Prompt-KV write complete: stop the producer-side relay
                # decode at the next step boundary.
                relay_req.relay_write_done = True

        for req_id in getattr(model_output.kv_connector_output, "failed_sending", None) or ():
            self.cache_manager.free_blocks(self.pending_free_blocks.pop(req_id, []))
            relay_req = self.relay_active_requests.get(req_id)
            if relay_req is not None and not relay_req.is_finished():
                relay_req.relay_write_failed = True
            logger.error("KV send failed or expired for %s", req_id)

        invalid_set = set(invalid_block_ids)
        for req_id in failed_recving_req_ids:
            req = self.remote_kv_requests.get(req_id)
            if req is None:
                continue

            self.failed_receiving_kv_req_ids.add(req_id)
            if req.has_multimodal_inputs:
                # A physical block boundary can split a media span. Recompute
                # the prompt until multimodal cache-boundary handling is supported.
                req.num_computed_tokens = 0
                continue

            trusted_boundary = req.num_local_cached_tokens
            start_block_idx = req.num_cache_indexed_blocks
            for block_idx, block_id in enumerate(
                req.block_table[start_block_idx:], start=start_block_idx
            ):
                if block_id in invalid_set:
                    trusted_boundary = min(
                        req.num_computed_tokens,
                        block_idx * self.block_size,
                    )
                    break
            req.num_computed_tokens = trusted_boundary

    def pop_timing_events(self) -> list[dict]:
        """Drain connector timing events collected during this model step."""
        events = self._pending_timing_events
        self._pending_timing_events = []
        return events

    def get_cache_stats(self) -> dict:
        """Get cache statistics."""
        stats = {
            "num_blocks": self.cache_manager.num_blocks,
            "block_size": self.cache_manager.block_size,
            "num_free_blocks": self.cache_manager.get_num_free_blocks(),
            "usable_blocks": self.cache_manager.get_total_usable_blocks(),
            "num_used_blocks": len(self.cache_manager.used_block_ids),
        }
        if self.mamba_cache_manager is not None:
            stats.update(
                {
                    "num_mamba_cache_blocks": self.mamba_cache_manager.num_blocks,
                    "num_free_mamba_cache_blocks": self.mamba_cache_manager.get_num_free_blocks(),
                    "num_used_mamba_cache_blocks": len(
                        self.mamba_cache_manager.used_block_ids
                    ),
                }
            )
        return stats
