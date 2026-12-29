// the BPE tokenizer must normalize the text to NFC when tokenizer.ggml.normalizer.nfc is set (ggml-org/llama.cpp#30747)

#include "llama.h"

#include <cstdio>
#include <string>
#include <vector>

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> tokens(text.size() + 16);
    const int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(),
            tokens.data(), (int32_t) tokens.size(), /*add_special*/ false, /*parse_special*/ true);
    GGML_ASSERT(n >= 0);
    tokens.resize(n);
    return tokens;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vocab.gguf>\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    // the bundled qwen2 vocab has no normalizer.nfc key: set it with a metadata override
    llama_model_kv_override overrides[2] = {};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
    snprintf(overrides[0].key, sizeof(overrides[0].key), "%s", "tokenizer.ggml.normalizer.nfc");
    overrides[0].val_bool = true;
    overrides[1].key[0] = 0;

    llama_model_params params = llama_model_default_params();
    params.vocab_only  = true;
    params.kv_overrides = overrides;

    llama_model * model = llama_model_load_from_file(argv[1], params);
    if (model == nullptr) {
        fprintf(stderr, "failed to load the vocab: %s\n", argv[1]);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // "cafe" + U+00E9 (NFC) and "cafe" + U+0301 (NFD): the NFC normalizer must make both tokenize the same
    const std::string cafe_nfc = "caf\xc3\xa9";
    const std::string cafe_nfd = "cafe\xcc\x81";

    const std::vector<llama_token> tok_nfc = tokenize(vocab, cafe_nfc);
    const std::vector<llama_token> tok_nfd = tokenize(vocab, cafe_nfd);

    GGML_ASSERT(!tok_nfc.empty());
    GGML_ASSERT(tok_nfc == tok_nfd);

    // ASCII is not affected by the normalizer
    GGML_ASSERT(tokenize(vocab, "cafe") != tok_nfc);

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
