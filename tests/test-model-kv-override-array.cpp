// llama_model_loader applies metadata overrides in get_key() only; get_arr() reads array keys directly from
// the metadata. an override of a key that holds an array must therefore be rejected instead of silently ignored.

#include "llama.h"
#include "gguf.h"

#include <cstdio>
#include <string>

static std::string g_log;

static void log_callback(ggml_log_level /*level*/, const char * text, void * /*user_data*/) {
    g_log += text;
}

static void set_tensor_data(struct ggml_tensor * /*tensor*/, void * /*userdata*/) {
    // not reached: both loads below stop before the tensors would be filled
}

// a minimal GGUF with an array metadata key, loaded with or without an override of that key
static llama_model * load_model(llama_model_kv_override * overrides) {
    gguf_context * gctx = gguf_init_empty();

    gguf_set_val_str(gctx, "general.architecture", "llama");

    const uint32_t head_count_kv[] = { 1, 1 };
    gguf_set_arr_data(gctx, "llama.attention.head_count_kv", GGUF_TYPE_UINT32, head_count_kv, 2);

    llama_model_params params = llama_model_default_params();
    params.kv_overrides = overrides;

    llama_model * model = llama_model_init_from_user(gctx, set_tensor_data, nullptr, params);

    gguf_free(gctx);
    return model;
}

int main() {
    llama_backend_init();
    llama_log_set(log_callback, nullptr);

    // an override of the array key is rejected
    {
        llama_model_kv_override overrides[2] = {};
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        snprintf(overrides[0].key, sizeof(overrides[0].key), "%s", "llama.attention.head_count_kv");
        overrides[0].val_i64 = 2;
        overrides[1].key[0] = 0;

        g_log.clear();
        llama_model * model = load_model(overrides);
        GGML_ASSERT(model == nullptr);
        GGML_ASSERT(g_log.find("metadata override for key 'llama.attention.head_count_kv' is not supported: the key is an array") != std::string::npos);
    }

    // without the override the array key is accepted (the load stops later, on the missing model metadata)
    {
        g_log.clear();
        llama_model * model = load_model(nullptr);
        GGML_ASSERT(model == nullptr);
        GGML_ASSERT(g_log.find("is not supported: the key is an array") == std::string::npos);
    }

    llama_log_set(nullptr, nullptr);
    llama_backend_free();
    return 0;
}
