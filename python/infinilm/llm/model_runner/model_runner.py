import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator

import infinicore
from infinilm.cache.cache import PagedKVCacheConfig, StaticKVCacheConfig
from infinilm.config.engine_config import EngineConfig
from infinilm.distributed import DistConfig
from infinilm.distributed.pipeline_transport import PipelineControlServer
from infinilm.infer_engine import InferEngine, read_hf_config
from infinilm.infinilm_environment import get_forward_bypass_delay_ms
from infinilm.kv_connector import (
    KVConnectorFactory,
    KVConnectorRole,
)
from infinilm.llm.model_runner.speculative_runner import SpeculativeRunner
from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.processors import AutoInfinilmProcessor
from infinilm.timing.config import timing_enabled_for
from infinilm.timing.timestamps import ForwardTiming

logger = logging.getLogger(__name__)


@dataclass
class KVConnectorOutput:
    finished_sending: set[str] | None = None
    finished_recving: set[str] | None = None

    # consumer failed to recv
    failed_recving: set[str] | None = None
    failed_sending: set[str] | None = None

    # IDs of externally computed KV blocks that failed to load.
    # Requests referencing these blocks should be rescheduled to recompute them
    invalid_block_ids: set[int] = field(default_factory=set)  # not used
    kv_connector_finalize_started_at_ns: int | None = None
    kv_connector_finalize_completed_at_ns: int | None = None
    kv_connector_get_finished_started_at_ns: int | None = None
    kv_connector_get_finished_completed_at_ns: int | None = None
    kv_connector_stats: dict = field(default_factory=dict)


@dataclass
class ModelRunnerOutput:
    # [num_reqs]
    req_ids: list[str] = field(default_factory=list)
    sampled_token_ids: list[int | list[int]] = field(default_factory=list)
    kv_connector_output: KVConnectorOutput | None = None
    forward_timing: ForwardTiming | None = None


class ModelRunner:
    def __init__(self, config: EngineConfig, initialize_processor: bool = True):
        self.config = config
        self._closed = False
        self._forward_batch_sequence = 0
        self._forward_timing_enabled = timing_enabled_for(config.cache_type)
        self.kv_transfer_config = config.kv_transfer_config
        logger.info(f"kv_transfer_config: {self.kv_transfer_config}")
        self._is_pd_service = self.kv_transfer_config is not None and bool(
            self.kv_transfer_config.kv_connector
        )
        if config.pipeline_parallel_size > 1 and self._is_pd_service:
            raise NotImplementedError(
                "Pipeline parallelism is not supported with PD disaggregated serving."
            )
        if config.draft_model_path is not None and self._is_pd_service:
            raise NotImplementedError(
                "Speculative decoding is not supported with PD disaggregated serving."
            )
        forward_bypass_delay_ms = get_forward_bypass_delay_ms()
        if forward_bypass_delay_ms is not None:
            if config.draft_model_path is not None:
                raise NotImplementedError(
                    "Forward bypass does not support speculative decoding."
                )
            logger.warning(
                "Forward bypass is enabled with simulated delay=%d ms; "
                "outputs are not valid for correctness checks.",
                forward_bypass_delay_ms,
            )

        hf_config = read_hf_config(config.model_path)
        text_config = hf_config.get("text_config", hf_config)
        max_position_embeddings = text_config.get(
            "max_position_embeddings", config.max_cache_len
        )
        if not 1024 <= config.max_num_batched_tokens <= max_position_embeddings:
            raise ValueError(
                "max_num_batched_tokens must be in "
                f"[1024, {max_position_embeddings}]"
            )

        self._init_device()

        # Initialize KV cache based on cache type
        if config.cache_type == "static":
            cache_config = StaticKVCacheConfig(
                max_batch_size=1, max_cache_len=config.max_cache_len
            )
            logger.info(
                f"Using Static KV Cache with max_cache_len={config.max_cache_len}"
            )
        elif config.cache_type == "paged":
            cache_config = PagedKVCacheConfig(
                num_blocks=config.num_blocks,
                block_size=config.block_size,
                max_batch_size=config.max_batch_size,
            )
            logger.info(f"Using Paged KV Cache with num_blocks={config.num_blocks}")
        else:
            raise ValueError(f"Unsupported cache_type: {config.cache_type}")

        # InferEngine creates the per-node TP communicator first. For PP it then
        # uses the short-lived C++ TCP rendezvous to bootstrap one global
        # InfiniCCL communicator spanning every (PP stage, TP rank) pair.
        self.model_engine = InferEngine(
            model_path=config.model_path,
            device=self.device,
            distributed_config=DistConfig(
                config.tensor_parallel_size,
                moe_ep_backend=config.moe_ep_backend,
                moe_ep_size=config.moe_ep_size,
                pp_size=config.pipeline_parallel_size,
                pp_stage=config.pipeline_parallel_stage,
                master_addr=config.master_addr,
                master_port=config.master_port,
            ),
            cache_config=cache_config,
            enable_graph_compiling=config.enable_graph,
            attention_backend=config.attn_backend,
            use_mla=config.use_mla,
            weight_load_mode=config.weight_load_mode,
            use_legacy_moe=config.use_legacy_moe,
            pre_transpose=config.pre_transpose,
            enable_workspace_manager=config.enable_workspace,
            max_num_batched_tokens=config.max_num_batched_tokens,
        )

        if self.model_engine.model_type == "minicpm_eagle":
            raise RuntimeError(
                "MiniCPM4 Eagle-vLLM is a speculative draft head, not a standalone "
                "causal LM. Use the MiniCPM4-8B base model as --model and pass "
                "this checkpoint through --draft-model for Eagle speculative decoding."
            )

        # Load model weights
        if forward_bypass_delay_ms is None and not self.config.skip_load:
            load_model_state_dict_by_file(
                self.model_engine, config.model_path, dtype=self.model_engine.dtype
            )

        self.speculative_runner = None
        if config.draft_model_path is not None:
            self.speculative_runner = SpeculativeRunner(
                config, self.model_engine, self.device
            )

        self.processor = (
            AutoInfinilmProcessor.from_pretrained(config.model_path)
            if initialize_processor
            else None
        )

        self.pipeline_control = None
        if config.pipeline_parallel_size > 1 and config.pipeline_parallel_stage == 0:
            # The bootstrap listener has closed by this point. Stage 0 now
            # reuses master_port for the persistent Python control plane; tensor
            # activations continue to use the global InfiniCCL communicator.
            self.pipeline_control = PipelineControlServer(
                config.pipeline_parallel_size,
                config.master_port,
            )

        # Initialize KV connector
        self.kv_connector = None
        if self.kv_transfer_config is not None and self.kv_transfer_config.kv_connector:
            connector_name = self.kv_transfer_config.kv_connector
            self.kv_connector = KVConnectorFactory.create_connector(
                connector_name=connector_name,
                role=KVConnectorRole.WORKER,
                kv_transfer_config=self.kv_transfer_config,
            )

            kv_cache_list = self.model_engine.get_kv_cache()
            assert len(kv_cache_list) == self.config.tensor_parallel_size

            kv_caches = {}
            for rank_idx, kv_cache_vec in enumerate(kv_cache_list):
                for layer_idx, layer_kv_cache in enumerate(kv_cache_vec):
                    # print(layer_kv.shape)  # shape：[2, 8, 8, 256, 128]
                    key_name = (
                        f"rank.{rank_idx}.model.layers.{layer_idx}.self_attn.attn"
                    )
                    kv_caches[key_name] = layer_kv_cache

            self.kv_connector.register_kv_caches(kv_caches)

    @property
    def model_type(self):
        return self.model_engine.model_type

    @property
    def eos_token_id(self):
        return self.model_engine.eos_token_id

    def _init_device(self):
        """Initialize infinicore device and dtype."""
        supported_devices = ["cpu", "cuda", "mlu", "musa", "npu"]
        device_str = self.config.device
        if device_str not in supported_devices:
            raise ValueError(
                f"Unsupported device: '{device_str}'. "
                f"Supported devices: {supported_devices}"
            )
        self.device = infinicore.device(device_str, 0)

        dtype_map = {
            "float32": infinicore.float32,
            "float16": infinicore.float16,
            "bfloat16": infinicore.bfloat16,
        }

        if self.config.dtype not in dtype_map:
            raise ValueError(
                f"Unsupported dtype: '{self.config.dtype}'. "
                f"Supported dtypes: {list(dtype_map.keys())}"
            )

        self.dtype = dtype_map[self.config.dtype]

    def execute_model(self, scheduler_output) -> ModelRunnerOutput:
        sampled_tokens_list = []
        kv_connector_output = None
        forward_timing = None

        if self.kv_connector is None:
            sampled_tokens_list, forward_timing = self._model_forward(scheduler_output)
        else:
            with self.maybe_get_kv_connector_output(
                scheduler_output,
            ) as kv_connector_output:
                if scheduler_output.num_requests > 0:
                    sampled_tokens_list, forward_timing = self._model_forward(
                        scheduler_output
                    )

        #  model_runner_output
        req_ids = []
        for i in range(scheduler_output.num_requests):
            req_ids.append(scheduler_output.scheduled_requests[i].request_id)

        return ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled_tokens_list,
            kv_connector_output=kv_connector_output,
            forward_timing=forward_timing,
        )

    def _model_forward(self, scheduler_output):
        # Build model inputs
        model_input = self.processor.build_model_inputs(
            scheduler_output,
            self.config.temperature,
            self.config.top_p,
            self.config.top_k,
        )
        if self._should_skip_prefill_sampling(scheduler_output):
            model_input["skip_sampling"] = True

        if self.speculative_runner is not None:
            sampled_tokens_list = self._model_forward_with_speculative(
                scheduler_output, model_input
            )
            # Speculative decoding can execute multiple internal forwards; the
            # current summary schema does not define timing for that path.
            return sampled_tokens_list, None

        # Wake every stage before stage 0 enters forward. Each worker receives
        # the same metadata and then blocks in its model on the activation from
        # the preceding stage. Stage 0 waits for all acknowledgements afterward.
        if self.pipeline_control is not None:
            self.pipeline_control.dispatch_forward(model_input)
        record_forward_timing = self._should_record_forward_timing(scheduler_output)
        forward_started_at_ns = time.monotonic_ns() if record_forward_timing else 0
        try:
            sampled_tokens = self.model_engine.forward(**model_input)
        except BaseException:
            if self.pipeline_control is not None:
                # A downstream stage may already be blocked waiting for an
                # activation that this stage failed to produce. Waiting for its
                # acknowledgement here would deadlock the coordinator.
                self.pipeline_control.abort()
            raise
        forward_completed_at_ns = time.monotonic_ns() if record_forward_timing else 0
        if self.pipeline_control is not None:
            self.pipeline_control.wait_forward()
        sampled_tokens_list = sampled_tokens.to_numpy().tolist()

        return (
            sampled_tokens_list,
            (
                self._make_forward_timing(
                    forward_started_at_ns, forward_completed_at_ns
                )
                if record_forward_timing
                else None
            ),
        )

    def _make_forward_timing(
        self, started_at_ns: int, completed_at_ns: int
    ) -> ForwardTiming:
        self._forward_batch_sequence += 1
        return ForwardTiming(
            batch_id=f"forward-{os.getpid()}-{self._forward_batch_sequence}",
            forward_started_at_ns=started_at_ns,
            forward_completed_at_ns=completed_at_ns,
        )

    def _should_record_forward_timing(self, scheduler_output) -> bool:
        requests = scheduler_output.scheduled_requests
        return (
            getattr(self, "_forward_timing_enabled", False)
            and getattr(self, "pipeline_control", None) is None
            and bool(requests)
            and all(request.timing is not None for request in requests)
        )

    def _should_skip_prefill_sampling(self, scheduler_output) -> bool:
        if not scheduler_output.is_prefill:
            return False
        if not self._is_pd_service:
            return False
        if self.kv_transfer_config.kv_role != "kv_producer":
            return False

        return all(
            req.kv_transfer_params
            and req.kv_transfer_params.get("do_remote_decode")
            and not req.kv_transfer_params.get("pd_relay")
            for req in scheduler_output.scheduled_requests
        )

    def _model_forward_with_speculative(self, scheduler_output, model_input):
        return self.speculative_runner.forward(scheduler_output, model_input)

    @contextmanager
    def maybe_get_kv_connector_output(
        self, scheduler_output: Any
    ) -> Generator[KVConnectorOutput, None, None]:
        """Context manager for KV connector operations around model forward."""

        output = KVConnectorOutput()
        assert scheduler_output.kv_connector_metadata is not None

        self.kv_connector.bind_connector_metadata(
            scheduler_output.kv_connector_metadata
        )

        self.kv_connector.start_load_kv()

        try:
            yield output
        finally:
            finalize_started_at_ns = (
                time.monotonic_ns() if self._forward_timing_enabled else None
            )
            if finalize_started_at_ns is not None:
                output.kv_connector_finalize_started_at_ns = finalize_started_at_ns

            try:
                get_finished_started_at_ns = (
                    time.monotonic_ns() if self._forward_timing_enabled else None
                )
                if get_finished_started_at_ns is not None:
                    output.kv_connector_get_finished_started_at_ns = (
                        get_finished_started_at_ns
                    )
                try:
                    (
                        output.finished_sending,
                        output.failed_recving,
                        output.finished_recving,
                    ) = self.kv_connector.get_finished("finished_req_ids")
                    output.failed_sending = getattr(
                        self.kv_connector, "last_failed_sending", None
                    )
                finally:
                    if get_finished_started_at_ns is not None:
                        output.kv_connector_get_finished_completed_at_ns = (
                            time.monotonic_ns()
                        )
                output.invalid_block_ids = (
                    self.kv_connector.get_block_ids_with_load_errors()
                )
                output.kv_connector_stats = self.kv_connector.get_kv_connector_stats()
            finally:
                if finalize_started_at_ns is not None:
                    output.kv_connector_finalize_completed_at_ns = time.monotonic_ns()

    def close(self) -> None:
        """Release resources held by the KV connector."""
        if self._closed:
            return
        if self.pipeline_control is not None:
            self.pipeline_control.close()
        if self.kv_connector is not None:
            self.kv_connector.shutdown()
        self._closed = True
