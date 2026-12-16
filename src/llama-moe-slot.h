#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <memory>

struct llama_model;

class llama_moe_slot_runtime {
public:
    explicit llama_moe_slot_runtime(const llama_model & model);
    ~llama_moe_slot_runtime();

    bool uses_layer(int layer) const;
    bool lookahead_prefetch_enabled() const;
    int  lookahead_prefetch_depth() const;
    int  decode_window() const;
    int  window_max_rows() const;

    void set_lookahead_prefetch_depth(int depth);
    void set_lookahead_pred(ggml_tensor * pred_ids);

    /// For a layer without routed experts whose next layer has them: a CPU op that
    /// hands `pred` (target_layer's predicted expert ids) to lookahead prefetch.
    ggml_tensor * build_lookahead_only(ggml_context * ctx, ggml_tensor * pred, int target_layer);

    /// Per-context state for the trained expert predictor. Two banks so a ubatch reads
    /// one while writing the other.
    ggml_tensor * predictor_state(int64_t ne0, int64_t ne1, ggml_backend_buffer_type_t buft);
    uint64_t & predictor_step();

    ggml_tensor * build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer);

    void process(int layer, const ggml_tensor * expert_ids, ggml_tensor * slot_ids,
                 const ggml_tensor * lookahead_pred = nullptr);

private:
    static void map_custom(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_lookahead_only(
        ggml_tensor * dst,
        const ggml_tensor * pred,
        int ith,
        int nth,
        void * userdata);

    struct impl;
    std::unique_ptr<impl> pimpl;
};
