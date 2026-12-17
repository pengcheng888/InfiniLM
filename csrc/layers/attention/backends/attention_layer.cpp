#include "attention_layer.hpp"
#include "infinicore/ops/vllm_qk_rope.hpp"

#include <type_traits>

namespace infinilm::layers::attention {

AttentionLayer::AttentionLayer(size_t num_heads,
                               size_t head_size,
                               float scale,
                               size_t num_kv_heads,
                               size_t layer_idx,
                               infinicore::Tensor k_scale,
                               infinicore::Tensor v_scale,
                               ::infinilm::backends::AttentionBackend attn_backend) : k_scale_(k_scale), v_scale_(v_scale), layer_idx_(layer_idx), attn_backend_(attn_backend) {
    switch (attn_backend) {
    case ::infinilm::backends::AttentionBackend::STATIC_ATTN:
        attn_backend_impl_ = std::make_shared<backends::StaticAttentionImpl>(num_heads, head_size, scale, num_kv_heads, layer_idx);
        break;
    case ::infinilm::backends::AttentionBackend::PAGED_ATTN:
        attn_backend_impl_ = std::make_shared<backends::PagedAttentionImpl>(num_heads, head_size, scale, num_kv_heads, layer_idx);
        break;
    case ::infinilm::backends::AttentionBackend::FLASH_ATTN:
        attn_backend_impl_ = std::make_shared<backends::FlashAttentionImpl>(num_heads, head_size, scale, num_kv_heads, layer_idx);
        break;
    default:
        throw std::runtime_error("infinilm::layers::attention::AttentionLayer: unsupported attention backend");
    }
}

bool AttentionLayer::try_fused_qk_rope_cache(infinicore::Tensor &q, infinicore::Tensor &k,
                                             const infinicore::Tensor &v, const infinicore::Tensor &qw,
                                             const infinicore::Tensor &kw, const infinicore::Tensor &positions,
                                             const infinicore::Tensor &cos_sin, double eps) const {
    if (attn_backend_ != infinilm::backends::AttentionBackend::FLASH_ATTN
        || !infinicore::op::vllm_qk_rope_cache_available()) {
        return false;
    }
    const auto &ctx = infinilm::global_state::get_forward_context();
    const auto &meta = ctx.attn_metadata;
    if (!meta.prefill_no_prefix || !meta.slot_mapping || layer_idx_ >= ctx.kv_cache_vec.size()) {
        return false;
    }
    const auto &cache = ctx.kv_cache_vec[layer_idx_];
    if (!cache || cache->ndim() != 5 || cache->size(0) != 2 || cache->size(1) == 0 || cache->size(2) == 0
        || cache->size(3) != 8 || cache->size(4) != 128 || !cache->is_contiguous()
        || cache->dtype() != infinicore::DataType::BF16) {
        return false;
    }
    // Flatten the original BSHD storage before the BHSD permutation used by paged_caching_.
    const auto slots = cache->size(1) * cache->size(2);
    const auto width = cache->size(3) * cache->size(4);
    auto kc = cache->narrow({{0, 0, 1}})->view({slots, width});
    auto vc = cache->narrow({{0, 1, 1}})->view({slots, width});
    return infinicore::op::try_vllm_qk_rope_cache(q, k, v, qw, kw, positions, cos_sin, kc, vc,
                                                 meta.slot_mapping.value(), eps);
}

infinicore::Tensor AttentionLayer::forward(infinicore::Tensor &query,
                                           infinicore::Tensor &key,
                                           infinicore::Tensor &value,
                                           bool update) const {
    auto &forward_context = infinilm::global_state::get_forward_context();
    auto &attn_metadata = forward_context.attn_metadata;
    auto &kv_cache = forward_context.kv_cache_vec[layer_idx_];

    return std::visit(
        [&](auto &impl_ptr) -> infinicore::Tensor {
            if constexpr (std::is_same_v<std::decay_t<decltype(*impl_ptr)>, backends::FlashAttentionImpl>) {
                return impl_ptr->forward(*this, query, key, value, kv_cache, attn_metadata, update);
            } else {
                return impl_ptr->forward(*this, query, key, value, kv_cache, attn_metadata);
            }
        },
        attn_backend_impl_);
}

} // namespace infinilm::layers::attention
