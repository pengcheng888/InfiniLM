#pragma once

#include "graph_compiler.hpp"

#include <unordered_map>

namespace infinilm::engine {
class PagedCompiler : public GraphCompiler {
public:
    PagedCompiler(const std::shared_ptr<InfinilmModel> &model, RankBarrier *barrier);

    void compile() override;

    Compiled get_compiled(const InfinilmModel::Input &input) override;

private:
    std::vector<size_t> decode_batch_sizes_;

    infinicore::Tensor block_tables_holder_;

    struct CompiledResult {
        InfinilmModel::Input input;
        Compiled compiled;
    };

    std::unordered_map<
        size_t, // num_requests
        CompiledResult>
        compiled_map_decode_;

    // PREFILL_GRAPH: bucketed prefill graph support
    // Key: total_tokens bucket (power of 2: 512, 1024, 2048, ...)
    // Value: captured graph for that token count
    std::vector<size_t> prefill_token_buckets_;
    std::unordered_map<
        size_t, // total_tokens bucket
        CompiledResult>
        compiled_map_prefill_;

    // Find the smallest bucket >= total_tokens; returns 0 if none
    size_t find_prefill_bucket(size_t total_tokens) const;
};
} // namespace infinilm::engine
