#include "paged_compiler.hpp"
#include "../../global_state/global_state.hpp"
#include "../../utils.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infinilm::engine {
namespace {

bool has_mamba_cache(const infinilm::global_state::ForwardContext &forward_context) {
    auto has_state = [](const std::vector<infinicore::Tensor> &state_vec) {
        for (const auto &state : state_vec) {
            if (state) {
                return true;
            }
        }
        return false;
    };

    return has_state(forward_context.conv_state_vec) || has_state(forward_context.ssm_state_vec);
}

} // namespace

PagedCompiler::PagedCompiler(const std::shared_ptr<InfinilmModel> &model, RankBarrier *barrier)
    : GraphCompiler(model, barrier) {
    const auto *paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(
        model_->get_cache_config());
    if (paged_config == nullptr || paged_config->max_batch_size() == 0) {
        return;
    }
    size_t max_batch_size = paged_config->max_batch_size();
    const auto &config = infinilm::global_state::get_infinilm_config();
    if (config.enable_workspace_manager) {
        max_batch_size = std::min(max_batch_size, config.max_num_batched_tokens);
    }
    auto append_batch_size = [&](size_t batch_size) {
        if (batch_size <= max_batch_size) {
            decode_batch_sizes_.push_back(batch_size);
        }
    };

    for (size_t b = 1; b < 256; ++b) {
        append_batch_size(b);
    }
    // for (size_t b = 64; b < 128; b += 16) {
    //     append_batch_size(b);
    // }
    // for (size_t b = 128; b < 256; b += 32) {
    //     append_batch_size(b);
    // }
    for (size_t b = 256; b <= 512; b += 64) {
        append_batch_size(b);
    }
    if (decode_batch_sizes_.empty() || decode_batch_sizes_.back() != max_batch_size) {
        decode_batch_sizes_.push_back(max_batch_size);
    }
}

void PagedCompiler::compile() {
    if (model_->get_cache_config() != nullptr && dynamic_cast<const cache::PagedKVCacheConfig *>(model_->get_cache_config())) {
        size_t nblocks = dynamic_cast<const cache::PagedKVCacheConfig *>(model_->get_cache_config())->num_blocks();
        auto &forward_context = infinilm::global_state::get_forward_context();
        const bool has_mamba_state = has_mamba_cache(forward_context);

        const auto &model_config = model_->get_model_config();
        const size_t position_id_axes = model_config == nullptr
                                          ? 1
                                          : model_config->get_or<size_t>("position_id_axes", 1);
        if (position_id_axes == 0) {
            throw std::runtime_error("PagedCompiler: position_id_axes must be positive");
        }

        size_t max_batch_size = *std::max_element(decode_batch_sizes_.begin(), decode_batch_sizes_.end());
        compiled_map_decode_.clear();
        block_tables_holder_ = infinicore::Tensor::empty(
            {nblocks * max_batch_size}, infinicore::DataType::I32, infinicore::context::getDevice());
        set_zeros(block_tables_holder_);

        auto make_decode_input = [&](size_t b) {
            InfinilmModel::Input input;
            input.input_ids = infinicore::Tensor::empty({1, b}, infinicore::DataType::I64, infinicore::context::getDevice());
            input.position_ids = infinicore::Tensor::empty(
                position_id_axes > 1
                    ? std::vector<size_t>{position_id_axes, b}
                    : std::vector<size_t>{b},
                infinicore::DataType::I64, infinicore::context::getDevice());
            input.total_sequence_lengths = infinicore::Tensor::empty({b}, infinicore::DataType::I32, infinicore::context::getDevice());
            set_zeros(input.input_ids.value());
            set_zeros(input.position_ids.value());
            set_zeros(input.total_sequence_lengths.value());
            std::vector<int32_t> total_sequence_lengths_vec(b, 1);
            infinicore::context::memcpyH2D(input.total_sequence_lengths.value()->data(), total_sequence_lengths_vec.data(), b * sizeof(int32_t), false);
            input.input_offsets = infinicore::Tensor::empty({b + 1}, infinicore::DataType::I32, infinicore::context::getDevice());
            std::vector<int32_t> input_offsets_vec(b + 1, 0);
            for (size_t i = 0; i <= b; i++) {
                input_offsets_vec[i] = i;
            }
            infinicore::context::memcpyH2D(input.input_offsets.value()->data(), input_offsets_vec.data(), (b + 1) * sizeof(int32_t), false);
            input.cu_seqlens = infinicore::Tensor::empty({b + 1}, infinicore::DataType::I32, infinicore::context::getDevice());
            infinicore::context::memcpyH2D(input.cu_seqlens.value()->data(), input_offsets_vec.data(), (b + 1) * sizeof(int32_t), false);
            const size_t block_per_req = nblocks;
            input.block_tables = block_tables_holder_->as_strided({b, block_per_req}, {(ptrdiff_t)block_per_req, 1});
            input.slot_mapping = infinicore::Tensor::empty({b}, infinicore::DataType::I64, infinicore::context::getDevice());
            set_zeros(input.slot_mapping.value());

            if (has_mamba_state) {
                input.mamba_init_state_indices = infinicore::Tensor::empty(
                    {b}, infinicore::DataType::I32, infinicore::context::getDevice());
                input.mamba_final_state_indices = infinicore::Tensor::empty(
                    {b}, infinicore::DataType::I32, infinicore::context::getDevice());
                std::vector<int32_t> init_state_indices_vec(b, 0);
                std::vector<int32_t> final_state_indices_vec(b, 1);
                infinicore::context::memcpyH2D(
                    input.mamba_init_state_indices.value()->data(),
                    init_state_indices_vec.data(),
                    b * sizeof(int32_t),
                    false);
                infinicore::context::memcpyH2D(
                    input.mamba_final_state_indices.value()->data(),
                    final_state_indices_vec.data(),
                    b * sizeof(int32_t),
                    false);
            }

            // Attention reads attn_metadata from thread-local forward context.
            forward_context.attn_metadata = {
                input.past_sequence_lengths,
                input.total_sequence_lengths,
                input.input_offsets,
                input.cu_seqlens,
                input.block_tables,
                input.slot_mapping,
            };
            // Hybrid linear-attention layers read cache indices from the same
            // thread-local context. These tensors remain alive in CompiledResult
            // and are updated in place before every graph replay.
            forward_context.mamba_metadata = {
                input.input_offsets,
                input.mamba_init_state_indices,
                input.mamba_final_state_indices,
            };
            return input;
        };

        {
            const size_t warmup_batch_size = std::min(max_batch_size, static_cast<size_t>(64));
            auto input = make_decode_input(warmup_batch_size);
            model_->forward(input);
            infinicore::context::syncStream();
            // Warmup runs the eager Marlin path and may leave per-layer lock
            // workspaces dirty. Reset before CUDA graph capture so capture
            // starts from the same all-zero lock state as normal execution.
            model_->reset_runtime_state();
            infinicore::context::syncStream();
        }

        for (size_t b : decode_batch_sizes_) {
            auto input = make_decode_input(b);

            barrier_->wait();
            (void)model_->forward(input);
            infinicore::context::syncStream();
            // Capture must not start with stale Marlin locks from previous
            // warmup/capture attempts. This reset is intentionally outside
            // graph capture; the current implementation still pays a memset
            // before every graph replay in get_compiled().
            model_->reset_runtime_state();
            infinicore::context::syncStream();
            const auto &config = infinilm::global_state::get_infinilm_config();
            if (config.enable_workspace_manager) {
                forward_context.workspace_manager.reset_runtime_buffers();
            }
            infinicore::context::startGraphRecording();
            auto output = model_->forward(input);
            auto graph = infinicore::context::stopGraphRecording();
            barrier_->wait();

            auto shared_output = std::shared_ptr<InfinilmModel::Output>(
                new InfinilmModel::Output{infinicore::graph::GraphTensor(output.logits)});

            compiled_map_decode_[b] = CompiledResult{std::move(input), std::make_tuple(graph, shared_output)};
        }

        // PREFILL_GRAPH_IMPL: capture prefill graphs for common token buckets
        // Wrapped in try-catch: OOM falls back to eager prefill gracefully
        try {
            const auto &config = infinilm::global_state::get_infinilm_config();
            const size_t max_tokens = config.max_num_batched_tokens;

            // Initialize bucket list: controlled by INFINILM_PREFILL_BUCKETS
            // Default: powers of 2 from 512 to 16384 (6 buckets)
            prefill_token_buckets_.clear();
            const char *bucket_env = getenv("INFINILM_PREFILL_BUCKETS");
            if (bucket_env != nullptr) {
                // Parse comma-separated list
                std::string env_str(bucket_env);
                size_t pos = 0;
                while (pos < env_str.size()) {
                    size_t comma = env_str.find(',', pos);
                    if (comma == std::string::npos) comma = env_str.size();
                    try {
                        size_t bucket = std::stoul(env_str.substr(pos, comma - pos));
                        if (bucket > 0 && bucket <= max_tokens) {
                            prefill_token_buckets_.push_back(bucket);
                        }
                    } catch (...) {}
                    pos = comma + 1;
                }
            } else {
                // Default: powers of 2 from 512 to 16384
                for (size_t bucket = 512; bucket <= 16384 && bucket <= max_tokens; bucket *= 2) {
                    prefill_token_buckets_.push_back(bucket);
                }
            }
            std::sort(prefill_token_buckets_.begin(), prefill_token_buckets_.end());

            auto make_prefill_input = [&](size_t total_tokens) {
                InfinilmModel::Input input;
                const auto device = infinicore::context::getDevice();

                // Single request, all tokens flattened: [1, total_tokens]
                input.input_ids = infinicore::Tensor::empty(
                    {1, total_tokens}, infinicore::DataType::I64, device);
                input.position_ids = infinicore::Tensor::empty(
                    {1, total_tokens}, infinicore::DataType::I64, device);
                set_zeros(input.input_ids.value());
                set_zeros(input.position_ids.value());

                // MULTI_REQ_PREFILL: fixed-size metadata for multi-request support.
                // max_batch_slots = max number of requests in a prefill batch.
                // Unused slots are zero-length (cu_seqlens[last] repeated).
                const auto *pgc = dynamic_cast<const cache::PagedKVCacheConfig *>(
                    model_->get_cache_config());
                const size_t max_batch_slots = std::min<size_t>(
                    pgc ? pgc->max_batch_size() : 1, 128);
                const size_t meta_size = max_batch_slots + 1;

                // total_sequence_lengths: [1, max_batch_slots]
                // First entry = total_tokens, rest = 0 (padding)
                input.total_sequence_lengths = infinicore::Tensor::empty(
                    {1, max_batch_slots}, infinicore::DataType::I32, device);
                {
                    std::vector<int32_t> total_lens_vec(max_batch_slots, 0);
                    total_lens_vec[0] = static_cast<int32_t>(total_tokens);
                    infinicore::context::memcpyH2D(
                        input.total_sequence_lengths.value()->data(),
                        total_lens_vec.data(),
                        max_batch_slots * sizeof(int32_t), false);
                }

                // input_offsets: [1, max_batch_slots + 1]
                // [0, total_tokens, total_tokens, ..., total_tokens]
                // First request has all tokens; rest are zero-length.
                input.input_offsets = infinicore::Tensor::empty(
                    {1, meta_size}, infinicore::DataType::I32, device);
                {
                    std::vector<int32_t> offsets_vec(meta_size,
                        static_cast<int32_t>(total_tokens));
                    offsets_vec[0] = 0;
                    infinicore::context::memcpyH2D(
                        input.input_offsets.value()->data(),
                        offsets_vec.data(),
                        meta_size * sizeof(int32_t), false);
                }

                // cu_seqlens: [1, max_batch_slots + 1]
                // Same as input_offsets (single request, rest zero-length)
                input.cu_seqlens = infinicore::Tensor::empty(
                    {1, meta_size}, infinicore::DataType::I32, device);
                {
                    std::vector<int32_t> cu_vec(meta_size,
                        static_cast<int32_t>(total_tokens));
                    cu_vec[0] = 0;
                    infinicore::context::memcpyH2D(
                        input.cu_seqlens.value()->data(),
                        cu_vec.data(),
                        meta_size * sizeof(int32_t), false);
                }

                // MULTI_REQ_PREFILL: block_tables: [max_batch_slots, nblocks]
                const auto *pc = dynamic_cast<const cache::PagedKVCacheConfig *>(
                    model_->get_cache_config());
                const size_t bs = pc ? pc->block_size() : 256;
                const size_t nblocks =
                    (total_tokens + bs - 1) / bs;
                input.block_tables = block_tables_holder_->as_strided(
                    {max_batch_slots, nblocks},
                    {(ptrdiff_t)(block_tables_holder_->size(0) / max_batch_slots * nblocks), 1});
                // Fallback: simple as_strided if the above doesn't work
                // input.block_tables = block_tables_holder_->as_strided(
                //     {max_batch_slots, nblocks}, {(ptrdiff_t)nblocks, 1});

                // slot_mapping: [total_tokens]
                input.slot_mapping = infinicore::Tensor::empty(
                    {total_tokens}, infinicore::DataType::I64, device);
                set_zeros(input.slot_mapping.value());

                // Set attention metadata for prefill (no prefix)
                forward_context.attn_metadata = {
                    input.past_sequence_lengths,
                    input.total_sequence_lengths,
                    input.input_offsets,
                    input.cu_seqlens,
                    input.block_tables,
                    input.slot_mapping,
                };
                // Mark as prefill_no_prefix so MUBIN path is selected
                forward_context.attn_metadata.prefill_no_prefix = true;
                forward_context.attn_metadata.max_query_length = total_tokens;
                forward_context.attn_metadata.max_sequence_length = total_tokens;

                return input;
            };

            // Warmup prefill path (eager, bootstraps MATE/MUBIN)
            if (!prefill_token_buckets_.empty()) {
                auto warmup_input =
                    make_prefill_input(prefill_token_buckets_[0]);
                (void)model_->forward(warmup_input);
                infinicore::context::syncStream();
                model_->reset_runtime_state();
                infinicore::context::syncStream();
            }

            // Capture prefill graphs
            for (size_t bucket : prefill_token_buckets_) {
                auto input = make_prefill_input(bucket);

                barrier_->wait();
                // Reset workspace before capture
                if (config.enable_workspace_manager) {
                    forward_context.workspace_manager.reset_runtime_buffers();
                }
                model_->reset_runtime_state();
                infinicore::context::syncStream();

                infinicore::context::startGraphRecording();
                auto output = model_->forward(input);
                auto graph = infinicore::context::stopGraphRecording();
                barrier_->wait();

                auto shared_output = std::shared_ptr<InfinilmModel::Output>(
                    new InfinilmModel::Output{
                        infinicore::graph::GraphTensor(output.logits)});

                compiled_map_prefill_[bucket] = CompiledResult{
                    std::move(input),
                    std::make_tuple(graph, shared_output)};
            }
        } catch (const std::exception &e) {
            // OOM or other error during prefill graph capture:
            // clear prefill graphs, fall back to eager prefill
            compiled_map_prefill_.clear();
            prefill_token_buckets_.clear();
        }
    }
}

PagedCompiler::Compiled PagedCompiler::get_compiled(const InfinilmModel::Input &input) {
    if (model_->get_cache_config() != nullptr && dynamic_cast<const cache::PagedKVCacheConfig *>(model_->get_cache_config())) {
        size_t batch_size = input.block_tables.value()->size(0);
        size_t block_per_req = input.block_tables.value()->size(1);

        // only support decode only batch
        if (batch_size != input.input_ids.value()->size(1)) {
            // PREFILL_GRAPH_IMPL: try prefill graph replay
            if (!compiled_map_prefill_.empty()
                && input.input_ids.has_value()) {
                const size_t total_tokens =
                    input.input_ids.value()->numel();
                const size_t bucket = find_prefill_bucket(total_tokens);
                if (bucket > 0) {
                    auto result = compiled_map_prefill_.find(bucket);
                    if (result != compiled_map_prefill_.end()) {
                        auto &graph_input = result->second.input;

                        // Copy actual data into graph input tensors.
                        // Handle shape mismatches: actual may be 1D [total_tokens]
                        // or 2D [1, total_tokens]; graph input is [1, bucket].
                        auto copy_token_tensor = [](
                            const infinicore::Tensor &src,
                            infinicore::Tensor &dst,
                            size_t num_valid) {
                            if (!src || !dst) return;
                            if (src->shape() == dst->shape()) {
                                dst->copy_from(src);
                                return;
                            }
                            // Flatten both to 1D for copying
                            // dst is [1, bucket] → view as [bucket]
                            auto dst_flat = dst->ndim() == 2
                                ? dst->view({dst->numel()})
                                : dst;
                            auto src_flat = src->ndim() == 2
                                ? src->view({src->numel()})
                                : src;
                            if (src_flat->shape() == dst_flat->shape()) {
                                dst_flat->copy_from(src_flat);
                            } else {
                                // Narrow dst to [num_valid] and copy
                                dst_flat->narrow({{0, 0, (ptrdiff_t)num_valid}})
                                    ->copy_from(src_flat);
                            }
                        };
                        copy_token_tensor(
                            input.input_ids.value(),
                            graph_input.input_ids.value(),
                            total_tokens);
                        copy_token_tensor(
                            input.position_ids.value(),
                            graph_input.position_ids.value(),
                            total_tokens);
                        // MULTI_REQ_PREFILL: update metadata with zero-length padding.
                        // Read actual cu_seqlens from device, build padded array
                        // with actual values for first N+1 entries and total_tokens
                        // for remaining entries, then write back to graph input.
                        if (input.cu_seqlens.has_value()
                            && graph_input.cu_seqlens.has_value()) {
                            auto actual_cu = input.cu_seqlens.value();
                            auto graph_cu = graph_input.cu_seqlens.value();
                            const size_t actual_n = actual_cu->numel();
                            const size_t graph_n = graph_cu->numel();

                            if (actual_n == graph_n) {
                                // Same size: direct copy
                                graph_cu->copy_from(actual_cu);
                            } else {
                                // Different size: read actual, build padded, write back
                                std::vector<int32_t> host_actual(actual_n);
                                infinicore::context::memcpyD2H(
                                    host_actual.data(),
                                    actual_cu->data(),
                                    actual_n * sizeof(int32_t));

                                std::vector<int32_t> padded(graph_n,
                                    static_cast<int32_t>(total_tokens));
                                for (size_t i = 0; i < actual_n && i < graph_n; i++) {
                                    padded[i] = host_actual[i];
                                }

                                infinicore::context::memcpyH2D(
                                    graph_cu->data(),
                                    padded.data(),
                                    graph_n * sizeof(int32_t), false);
                            }
                        }
                        // input_offsets: same padding strategy as cu_seqlens
                        if (input.input_offsets.has_value()
                            && graph_input.input_offsets.has_value()) {
                            auto actual_io = input.input_offsets.value();
                            auto graph_io = graph_input.input_offsets.value();
                            const size_t actual_n = actual_io->numel();
                            const size_t graph_n = graph_io->numel();

                            if (actual_n == graph_n) {
                                graph_io->copy_from(actual_io);
                            } else {
                                std::vector<int32_t> host_actual(actual_n);
                                infinicore::context::memcpyD2H(
                                    host_actual.data(),
                                    actual_io->data(),
                                    actual_n * sizeof(int32_t));

                                std::vector<int32_t> padded(graph_n,
                                    static_cast<int32_t>(total_tokens));
                                for (size_t i = 0; i < actual_n && i < graph_n; i++) {
                                    padded[i] = host_actual[i];
                                }

                                infinicore::context::memcpyH2D(
                                    graph_io->data(),
                                    padded.data(),
                                    graph_n * sizeof(int32_t), false);
                            }
                        }
                        // total_sequence_lengths: copy first N entries, pad with 0
                        if (input.total_sequence_lengths.has_value()
                            && graph_input.total_sequence_lengths.has_value()) {
                            auto actual_ts = input.total_sequence_lengths.value();
                            auto graph_ts = graph_input.total_sequence_lengths.value();
                            const size_t actual_n = actual_ts->numel();
                            const size_t graph_n = graph_ts->numel();

                            if (actual_n == graph_n) {
                                graph_ts->copy_from(actual_ts);
                            } else {
                                std::vector<int32_t> host_actual(actual_n);
                                infinicore::context::memcpyD2H(
                                    host_actual.data(),
                                    actual_ts->data(),
                                    actual_n * sizeof(int32_t));

                                std::vector<int32_t> padded(graph_n, 0);
                                for (size_t i = 0; i < actual_n && i < graph_n; i++) {
                                    padded[i] = host_actual[i];
                                }

                                infinicore::context::memcpyH2D(
                                    graph_ts->data(),
                                    padded.data(),
                                    graph_n * sizeof(int32_t), false);
                            }
                        }
                        copy_token_tensor(
                            input.slot_mapping.value(),
                            graph_input.slot_mapping.value(),
                            total_tokens);
                        if (input.block_tables.has_value()
                            && graph_input.block_tables.has_value()) {
                            graph_input.block_tables.value()->copy_from(
                                input.block_tables.value());
                        }

                        // Update attention metadata for this replay
                        auto &fc =
                            infinilm::global_state::get_forward_context();
                        fc.attn_metadata = {
                            input.past_sequence_lengths,
                            input.total_sequence_lengths,
                            input.input_offsets,
                            input.cu_seqlens,
                            input.block_tables,
                            input.slot_mapping,
                        };
                        fc.attn_metadata.prefill_no_prefix =
                            input.past_sequence_lengths.has_value()
                                ? false  // has prefix if past_length > 0
                                : true;

                        // Reset runtime state before replay
                        model_->reset_runtime_state();

                        return result->second.compiled;
                    }
                }
            }
            // Fallback: no matching bucket → eager
            return {nullptr, nullptr};
        } else {
            auto result = compiled_map_decode_.find(batch_size);
            if (result == compiled_map_decode_.end()) {
                return {nullptr, nullptr};
            }
            auto &graph_input = result->second.input;

            graph_input.input_ids.value()->copy_from(input.input_ids.value());
            graph_input.position_ids.value()->copy_from(input.position_ids.value());
            graph_input.total_sequence_lengths.value()->copy_from(input.total_sequence_lengths.value());
            graph_input.input_offsets.value()->copy_from(input.input_offsets.value());
            graph_input.cu_seqlens.value()->copy_from(input.cu_seqlens.value());

            const size_t compiled_block_per_req = graph_input.block_tables.value()->size(1);
            if (block_per_req > compiled_block_per_req) {
                // Runtime width exceeds compiled graph slot; fall back to eager path.
                return {nullptr, nullptr};
            }

            // Initialize only the active graph rows to -1, then overwrite the
            // runtime logical region. Avoid clearing the full preallocated
            // holder on every decode token.
            auto &graph_block_tables = graph_input.block_tables.value();
            set_minus_one_device_async(graph_block_tables);
            graph_block_tables->narrow({{1, 0, block_per_req}})->copy_from(input.block_tables.value());
            graph_input.slot_mapping.value()->copy_from(input.slot_mapping.value());

            const bool graph_has_mamba_indices = graph_input.mamba_init_state_indices.has_value() && graph_input.mamba_final_state_indices.has_value();
            const bool input_has_mamba_indices = input.mamba_init_state_indices.has_value() && input.mamba_final_state_indices.has_value();
            if (graph_has_mamba_indices != input_has_mamba_indices) {
                return {nullptr, nullptr};
            }
            if (graph_has_mamba_indices) {
                graph_input.mamba_init_state_indices.value()->copy_from(
                    input.mamba_init_state_indices.value());
                graph_input.mamba_final_state_indices.value()->copy_from(
                    input.mamba_final_state_indices.value());
            }
            // CUDA graph replay reuses the same per-layer Marlin workspaces.
            // The graph itself does not contain a workspace reset, so enqueue
            // one on the same stream before launch. This is correct but costs
            // decode latency; the intended follow-up is a reusable global
            // zero workspace/lock buffer shared by all Marlin layers.
            model_->reset_runtime_state();

            auto graph = std::get<0>(result->second.compiled);
            if (graph != nullptr) {
                const auto &runtime_seq_lens = input.total_sequence_lengths.value();
                if (runtime_seq_lens->device().getType()
                        != infinicore::Device::Type::CPU
                    || runtime_seq_lens->dtype() != infinicore::DataType::I32
                    || runtime_seq_lens->shape().size() != 1
                    || runtime_seq_lens->shape()[0] != batch_size) {
                    throw std::runtime_error(
                        "PagedCompiler expected CPU int32 "
                        "total_sequence_lengths for graph replay");
                }
                graph->bind_host_int_array(
                    graph_input.total_sequence_lengths.value(),
                    reinterpret_cast<const int32_t *>(
                        runtime_seq_lens->data()),
                    batch_size);
            }
            auto shared_output = std::shared_ptr<InfinilmModel::Output>(new InfinilmModel::Output{std::get<1>(result->second.compiled)->logits->resume_from_blob_()});

            return std::make_tuple(graph, shared_output);
        }
    } else {
        return {nullptr, nullptr};
    }
}

// PREFILL_GRAPH_IMPL: find smallest bucket >= total_tokens
size_t PagedCompiler::find_prefill_bucket(size_t total_tokens) const {
    for (size_t bucket : prefill_token_buckets_) {
        if (bucket >= total_tokens) {
            return bucket;
        }
    }
    return 0;  // no bucket large enough
}

} // namespace infinilm::engine
