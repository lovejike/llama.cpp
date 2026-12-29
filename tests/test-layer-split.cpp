// tests for the weight-based layer split of --split-mode layer (llama_layer_split_positions)

#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <vector>

// the device each layer is assigned to: std::upper_bound(splits, position) as in llama_model_base::load_tensors
static std::vector<int> split_layer_devices(const std::vector<size_t> & layer_bytes, const std::vector<float> & splits) {
    const std::vector<float> pos = llama_layer_split_positions(layer_bytes);

    std::vector<int> res;
    for (size_t j = 0; j < layer_bytes.size(); ++j) {
        const float f = pos.empty() ? float(j)/layer_bytes.size() : pos[j];
        res.push_back((int) (std::upper_bound(splits.begin(), splits.end(), f) - splits.begin()));
    }
    return res;
}

int main() {
    // layers of the same size (or no weight at all): keep the index split
    {
        GGML_ASSERT(llama_layer_split_positions({}).empty());
        GGML_ASSERT(llama_layer_split_positions({ 100 }).empty());
        GGML_ASSERT(llama_layer_split_positions({ 100, 100, 100, 100 }).empty());
        GGML_ASSERT(llama_layer_split_positions({ 0, 0, 0 }).empty());

        GGML_ASSERT((split_layer_devices({ 100, 100, 100, 100 }, { 0.5f, 1.0f }) == std::vector<int>{ 0, 0, 1, 1 }));
    }

    // a light head and a heavy tail (e.g. the experts of the first layers are on the CPU: --n-cpu-moe):
    // the split point moves into the heavy tail, the index split would put all heavy layers on the last device
    {
        const std::vector<size_t> bytes = { 1, 1, 5, 5 };
        const std::vector<float> pos = llama_layer_split_positions(bytes);
        GGML_ASSERT(pos.size() == bytes.size());

        const std::vector<float> expect = { 0.0f, 1.0f/12.0f, 2.0f/12.0f, 7.0f/12.0f };
        for (size_t j = 0; j < pos.size(); ++j) {
            GGML_ASSERT(fabsf(pos[j] - expect[j]) < 1e-6f);
        }

        // index split: 2 layers per device = 2 vs 10 bytes; weight split: 3 layers on the first device = 7 vs 5 bytes
        GGML_ASSERT((split_layer_devices(bytes, { 0.5f, 1.0f }) == std::vector<int>{ 0, 0, 0, 1 }));
    }

    // three devices
    {
        const std::vector<size_t> bytes = { 10, 10, 10, 30, 30, 10 }; // total 100
        GGML_ASSERT((split_layer_devices(bytes, { 0.25f, 0.5f, 1.0f }) == std::vector<int>{ 0, 0, 0, 1, 2, 2 }));
    }

    return 0;
}
