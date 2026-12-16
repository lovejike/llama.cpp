#include "llama-moe-slot.h"

#include "ggml-cpp.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-experts.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace {

constexpr int kLesIoThreadsDefault = 4;

static int les_io_threads() {
    static const int n = []() {
        const char * s = std::getenv("LLAMA_MOE_IO_THREADS");
        const int v = s ? std::atoi(s) : 0;
        return (v > 0 && v <= 64) ? v : kLesIoThreadsDefault;
    }();
    return n;
}

constexpr int32_t kSlotFree    = -1;
// Claimed by the prefetch worker, content not written yet.
constexpr int32_t kSlotPending = -2;

static void moe_log(const char * fmt, ...) {
    char buf[768];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[les] %s\n", buf);
    fflush(stderr);
    LLAMA_LOG_INFO("[les] %s\n", buf);
}

} // namespace

// Decode-only prefetch of the next layer's predicted experts into its decode window.
struct lookahead_expert_prefetch {
    static constexpr int32_t kMaxDepth = 16;

    bool enabled = false;
    int32_t depth = 8;
    int32_t n_expert = 0;
    int32_t last_moe_layer = -1;

    std::thread th;
    std::mutex mtx;
    std::condition_variable cv_go;
    std::condition_variable cv_done;
    bool quit = false;
    bool job_pending = false;
    bool job_running = false;
    int32_t job_layer = -1;
    int32_t job_n = 0;
    int32_t job_expert[kMaxDepth] = {};

    using read_expert_fn = std::function<bool(int, int)>;
    read_expert_fn read_fn;
    bool ready = false;

    void init(int32_t experts, int32_t last_moe, read_expert_fn fn) {
        n_expert = experts;
        last_moe_layer = last_moe;
        read_fn = std::move(fn);
        ready = true;

        int want = 8;
        const char * on = std::getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH");
        if (on && on[0] == '0') {
            want = 0;
        } else if (const char * d = std::getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH")) {
            const int v = std::atoi(d);
            if (v >= 0 && v <= kMaxDepth) {
                want = v;
            }
        }
        set_depth(want);
    }

    void set_depth(int32_t want) {
        if (!ready) {
            return;
        }
        if (want < 0) {
            want = 0;
        }
        if (want > kMaxDepth) {
            want = kMaxDepth;
        }
        const int32_t cur = enabled ? depth : 0;
        if (want == cur && (want == 0 || th.joinable())) {
            return;
        }

        {
            std::unique_lock<std::mutex> lk(mtx);
            if (job_running) {
                cv_done.wait(lk, [this]() { return !job_running; });
            }
            job_pending = false;
            if (want > 0) {
                depth = want;
                enabled = true;
            } else {
                enabled = false;
            }
        }

        if (enabled && !th.joinable()) {
            quit = false;
            th = std::thread([this]() { worker(); });
        }

        if (enabled) {
            moe_log("lookahead-prefetch: on depth=%d", (int) depth);
        } else {
            moe_log("lookahead-prefetch: off (depth=0)");
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            quit = true;
        }
        cv_go.notify_all();
        if (th.joinable()) {
            th.join();
        }
        enabled = false;
    }

    void drain() {
        if (!enabled) {
            return;
        }
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [this]() { return !job_running && !job_pending; });
    }

    void arm(int32_t layer_next, const std::vector<int32_t> & candidates) {
        if (!enabled || layer_next < 1 || layer_next > last_moe_layer || candidates.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx);
        if (job_pending || job_running) {
            return;
        }
        job_layer = layer_next;
        job_n = 0;
        std::vector<uint8_t> seen((size_t) n_expert, 0);
        for (int32_t e : candidates) {
            if (job_n >= depth) {
                break;
            }
            if (e < 0 || e >= n_expert || seen[(size_t) e]) {
                continue;
            }
            seen[(size_t) e] = 1;
            job_expert[job_n++] = e;
        }
        if (job_n <= 0) {
            return;
        }
        for (int k = job_n; k < kMaxDepth; ++k) {
            job_expert[k] = -1;
        }
        job_pending = true;
        cv_go.notify_one();
    }

    void worker() {
        for (;;) {
            int32_t layer = -1;
            int32_t n = 0;
            int32_t ex[kMaxDepth];
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_go.wait(lk, [this]() { return quit || job_pending; });
                if (quit) {
                    return;
                }
                job_pending = false;
                job_running = true;
                layer = job_layer;
                n = job_n;
                memcpy(ex, job_expert, sizeof(ex));
            }
            const int n_th = std::max(1, std::min(les_io_threads(), n));
            std::atomic<int> next{0};
            auto read_one = [&]() {
                for (;;) {
                    const int k = next.fetch_add(1, std::memory_order_relaxed);
                    if (k >= n) {
                        break;
                    }
                    if (ex[k] < 0) {
                        continue;
                    }
                    try {
                        read_fn(layer, ex[k]);
                    } catch (...) {
                        ex[k] = -1;
                    }
                }
            };
            if (n_th == 1) {
                read_one();
            } else {
                std::vector<std::thread> helpers;
                helpers.reserve((size_t) n_th);
                for (int t = 0; t < n_th; ++t) {
                    helpers.emplace_back(read_one);
                }
                for (auto & h : helpers) {
                    h.join();
                }
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                job_running = false;
            }
            cv_done.notify_all();
        }
    }
};

struct llama_moe_slot_runtime::impl {
    struct binding {
        ggml_tensor * tensor = nullptr;
        const llama_moe_experts_entry * entry = nullptr;
    };

    struct layer_state {
        bool enabled = false;
        bool pack_ok = false;
        int32_t window_width = 0;
        size_t pack_base = 0;
        size_t pack_bytes = 0;
        size_t pack_stride = 0;
        std::string pack_path;
        std::vector<binding> bindings;
        std::vector<size_t> pack_order;

        bool dec_pack_ok = false;
        size_t dec_pack_base = 0;
        size_t dec_pack_stride = 0;
        std::string dec_pack_path;
        std::vector<binding> dec_bindings;
        std::vector<size_t> dec_pack_order;

        std::vector<int32_t> slot_to_expert;
        std::vector<int32_t> expert_to_slot;
        std::vector<uint64_t> slot_age;
        uint64_t age = 0;
        std::mutex mutex;
    };

    struct map_userdata {
        llama_moe_slot_runtime * runtime = nullptr;
        int layer = -1;
    };

    struct pending_install {
        int32_t expert = -1;
        int32_t slot = -1;
    };

    const llama_model & model;
    int32_t n_expert;
    int32_t n_slots;
    int n_enabled = 0;
    int n_pack_ok = 0;
    int32_t decode_window = 0;
    int32_t prefetch_slots = 0;
    std::vector<int32_t> layer_width;
    bool was_window = false;
    int last_moe_layer = -1;
    int first_moe_layer = -1;
    int32_t cur_n_tokens = 0;
    std::vector<layer_state> layers;
    std::vector<map_userdata> userdata;
    std::unordered_map<std::string, int> fds;
    std::mutex fd_mutex;
    std::mutex io_mutex;
    lookahead_expert_prefetch lookahead;
    ggml_tensor * lookahead_pending = nullptr;

    ggml_context_ptr        pred_ctx;
    ggml_backend_buffer_ptr pred_buf;
    ggml_tensor *           pred_state = nullptr;
    uint64_t                pred_step = 0;

    explicit impl(const llama_model & model) :
        model(model),
        n_expert((int32_t) model.hparams.n_expert),
        n_slots(model.moe_slot_bank_size()),
        layers(model.layers.size()),
        userdata(model.layers.size()) {
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto & state = layers[il];
            const auto & layer = model.layers[il];

            bind(state, layer.ffn_gate_up_exps, n_slots);
            bind(state, layer.ffn_gate_exps,    n_slots);
            bind(state, layer.ffn_up_exps,      n_slots);
            bind(state, layer.ffn_down_exps,    n_slots);

            if (state.bindings.empty()) {
                continue;
            }
            if (!layer.ffn_down_exps ||
                (!layer.ffn_gate_up_exps && (!layer.ffn_gate_exps || !layer.ffn_up_exps))) {
                throw std::runtime_error(format("incomplete MoE slot bindings for layer %zu", il));
            }

            state.enabled = true;
            finalize_pack(state);
            state.slot_to_expert.assign(n_slots, kSlotFree);
            state.expert_to_slot.assign(n_expert, kSlotFree);
            state.slot_age.assign(n_slots, 0);
            userdata[il] = { nullptr, (int) il };
            n_enabled++;
            if (first_moe_layer < 0) {
                first_moe_layer = (int) il;
            }
            last_moe_layer = (int) il;
            if (state.pack_ok) {
                n_pack_ok++;
            }
        }

        for (const auto & layer : layers) {
            if (layer.enabled && !layer.pack_ok) {
                throw std::runtime_error(
                    "MoE experts layer is not packed; preadv loading requires gate/up/down contiguous per expert");
            }
            for (const auto & b : layer.bindings) {
                if (!b.tensor->buffer || !ggml_backend_buffer_is_host_addressable(b.tensor->buffer)) {
                    throw std::runtime_error(format(
                        "MoE slot tensor '%s' is not CPU-addressable; preadv loading requires host-visible slots",
                        ggml_get_name(b.tensor)));
                }
            }
        }

        moe_log("init pack=%d/%d bank=%d experts=%d io_threads=%d",
            n_pack_ok, n_enabled, (int) n_slots, (int) n_expert, les_io_threads());

        lookahead.init(n_expert, last_moe_layer,
            [this](int layer, int expert) {
                return install_prefetch_into_window(layer, expert);
            });
        resolve_decode_window();
    }

    ~impl() {
        lookahead.stop();
        for (const auto & item : fds) {
#ifdef _WIN32
            _close(item.second);
#else
            close(item.second);
#endif
        }
    }

    void bind(layer_state & state, ggml_tensor * tensor, int32_t expect_slots,
              std::vector<binding> * out = nullptr) {
        if (!tensor) {
            return;
        }
        const auto * entry = model.moe_experts_entry(ggml_get_name(tensor));
        if (!entry) {
            throw std::runtime_error(format("missing experts entry for tensor '%s'", ggml_get_name(tensor)));
        }
        if (tensor->ne[2] != expect_slots ||
            ggml_nbytes(tensor) != entry->bytes_per_expert * (size_t) expect_slots) {
            throw std::runtime_error(format("invalid virtual slot tensor '%s'", ggml_get_name(tensor)));
        }
        (out ? *out : state.bindings).push_back({ tensor, entry });
    }

    static void finalize_pack(std::vector<binding> & bindings, std::vector<size_t> & order,
                              bool & ok, size_t & base, size_t & stride, std::string & path) {
        ok = false;
        if (bindings.empty()) {
            return;
        }
        const std::string & p = bindings[0].entry->path;
        const size_t st = bindings[0].entry->expert_stride;
        if (st == 0) {
            return;
        }
        size_t min_off = (size_t) -1;
        size_t max_end = 0;
        for (const auto & b : bindings) {
            if (b.entry->path != p || b.entry->expert_stride != st) {
                return;
            }
            min_off = std::min(min_off, b.entry->offset);
            max_end = std::max(max_end, b.entry->offset + b.entry->bytes_per_expert);
        }
        if (min_off == (size_t) -1 || max_end <= min_off || (max_end - min_off) > st) {
            return;
        }
        for (const auto & b : bindings) {
            if (b.entry->offset < min_off) {
                return;
            }
            if ((b.entry->offset - min_off) + b.entry->bytes_per_expert > st) {
                return;
            }
        }
        ok = true;
        base = min_off;
        stride = st;
        path = p;

        order.resize(bindings.size());
        for (size_t i = 0; i < bindings.size(); ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return bindings[a].entry->offset < bindings[b].entry->offset;
        });
    }

    static void finalize_pack(layer_state & state) {
        finalize_pack(state.bindings, state.pack_order, state.pack_ok,
                      state.pack_base, state.pack_stride, state.pack_path);
        state.pack_bytes = state.pack_stride;
    }

    static void clear_layer_cache(layer_state & st) {
        for (auto & e : st.slot_to_expert) {
            if (e != kSlotPending) {
                e = kSlotFree;
            }
        }
        std::fill(st.expert_to_slot.begin(), st.expert_to_slot.end(), kSlotFree);
    }

    int32_t claim_slot_in_window(layer_state & st, int32_t expert) {
        if (decode_window <= 0 || expert < 0 || expert >= n_expert) {
            return -1;
        }
        if (st.expert_to_slot[(size_t) expert] >= 0) {
            return -1;
        }
        const int32_t w = st.window_width > 0 ? st.window_width : decode_window + prefetch_slots;

        int32_t slot = -1;
        for (int32_t cand = 0; cand < w; ++cand) {
            if (st.slot_to_expert[(size_t) cand] == kSlotFree) {
                slot = cand;
                break;
            }
        }
        if (slot < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int32_t cand = 0; cand < w; ++cand) {
                const int32_t resident = st.slot_to_expert[(size_t) cand];
                if (resident == kSlotPending) {
                    continue;
                }
                if (st.slot_age[(size_t) cand] < oldest) {
                    oldest = st.slot_age[(size_t) cand];
                    slot = cand;
                }
            }
        }
        if (slot < 0) {
            return -1;
        }
        const int32_t evicted = st.slot_to_expert[(size_t) slot];
        if (evicted >= 0) {
            st.expert_to_slot[(size_t) evicted] = kSlotFree;
        }
        st.slot_to_expert[(size_t) slot] = kSlotPending;
        return slot;
    }

    bool publish_slot_in_window(layer_state & st, int32_t expert, int32_t slot) {
        if (st.expert_to_slot[(size_t) expert] >= 0) {
            st.slot_to_expert[(size_t) slot] = kSlotFree;
            return false;
        }
        st.slot_to_expert[(size_t) slot] = expert;
        st.expert_to_slot[(size_t) expert] = slot;
        st.slot_age[(size_t) slot] = ++st.age;
        return true;
    }

    bool install_prefetch_into_window(int layer, int32_t expert) {
        if (layer < 0 || layer >= (int) layers.size() || decode_window <= 0 || prefetch_slots <= 0) {
            return false;
        }
        auto & st = layers[(size_t) layer];
        if (!st.enabled || expert < 0 || expert >= n_expert) {
            return false;
        }

        int32_t slot = -1;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            slot = claim_slot_in_window(st, expert);
        }
        if (slot < 0) {
            return false;
        }

        try {
            read_expert_directv(st, expert, slot, true);
        } catch (...) {
            std::lock_guard<std::mutex> lock(st.mutex);
            st.slot_to_expert[(size_t) slot] = kSlotFree;
            throw;
        }

        std::lock_guard<std::mutex> lock(st.mutex);
        return publish_slot_in_window(st, expert, slot);
    }

    void resolve_decode_window() {
        const int32_t want = model.moe_decode_window();
        if (want < 1) {
            lookahead.set_depth(0);
            moe_log("decode-cache: off");
            return;
        }

        decode_window = want;
        prefetch_slots = lookahead.enabled ? (int32_t) lookahead.depth : 0;

        const std::vector<int32_t> per_layer_c = model.moe_layer_windows();
        layer_width.assign(layers.size(), 0);
        size_t moe_index = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            auto & st = layers[il];
            if (!st.enabled) {
                continue;
            }
            const int32_t c_il = moe_index < per_layer_c.size() ? per_layer_c[moe_index] : decode_window;
            const int32_t w = c_il + prefetch_slots;
            st.window_width = w;
            layer_width[il] = w;
            if ((size_t) w > st.slot_to_expert.size()) {
                st.slot_to_expert.resize((size_t) w, kSlotFree);
                st.slot_age.resize((size_t) w, 0);
            }
            ++moe_index;
        }

        int n_dec = 0;
        std::string fail;
        for (size_t il = 0; il < layers.size() && fail.empty(); ++il) {
            auto & st = layers[il];
            if (!st.enabled) {
                continue;
            }
            const auto & layer = model.layers[il];
            const std::pair<ggml_tensor *, const char *> fam[4] = {
                { layer.ffn_gate_up_exps_dec, "gate_up" },
                { layer.ffn_gate_exps_dec,    "gate"    },
                { layer.ffn_up_exps_dec,      "up"      },
                { layer.ffn_down_exps_dec,    "down"    },
            };
            for (int k = 0; k < 4 && fail.empty(); ++k) {
                if (!fam[k].first) {
                    continue;
                }
                try {
                    bind(st, fam[k].first, layer_width[il], &st.dec_bindings);
                } catch (const std::exception & e) {
                    fail = format("layer %zu family %s: %s", il, fam[k].second, e.what());
                }
            }
            if (fail.empty() && st.dec_bindings.empty()) {
                fail = format("layer %zu has no decode tensors", il);
            }
            if (fail.empty()) {
                finalize_pack(st.dec_bindings, st.dec_pack_order, st.dec_pack_ok,
                              st.dec_pack_base, st.dec_pack_stride, st.dec_pack_path);
                n_dec++;
            }
        }

        if (!fail.empty()) {
            moe_log("decode-cache: binding failed, falling back to shared bank: %s", fail.c_str());
            for (auto & st : layers) {
                st.dec_bindings.clear();
                st.dec_pack_order.clear();
                st.dec_pack_ok = false;
            }
            decode_window = 0;
            prefetch_slots = 0;
            lookahead.set_depth(0);
            return;
        }

        moe_log("decode-cache: %d layers, window %d + prefetch %d",
                n_dec, (int) decode_window, (int) prefetch_slots);
    }

    int fd_for(const std::string & path) {
        std::lock_guard<std::mutex> lock(fd_mutex);
        const auto found = fds.find(path);
        if (found != fds.end()) {
            return found->second;
        }
#ifdef _WIN32
        const int fd = _open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
#endif
        if (fd < 0) {
            throw std::runtime_error(format("failed to open MoE experts file '%s': %s", path.c_str(), std::strerror(errno)));
        }
        fds.emplace(path, fd);
        return fd;
    }

    void readv_span(int fd, size_t offset, struct iovec * iov, int niov) {
        size_t total = 0;
        for (int i = 0; i < niov; ++i) {
            total += iov[i].iov_len;
        }
        size_t done = 0;
        while (done < total) {
            struct iovec cur[8];
            int cn = 0;
            size_t skip = done;
            for (int i = 0; i < niov; ++i) {
                if (skip >= iov[i].iov_len) {
                    skip -= iov[i].iov_len;
                    continue;
                }
                cur[cn].iov_base = (uint8_t *) iov[i].iov_base + skip;
                cur[cn].iov_len  = iov[i].iov_len - skip;
                skip = 0;
                cn++;
            }
#ifdef _WIN32
            std::lock_guard<std::mutex> lock(io_mutex);
            if (_lseeki64(fd, (int64_t) (offset + done), SEEK_SET) < 0) {
                throw std::runtime_error("failed to seek MoE experts");
            }
            const ssize_t result = _read(fd, cur[0].iov_base, (unsigned int) cur[0].iov_len);
#else
            const ssize_t result = preadv(fd, cur, cn, (off_t) (offset + done));
#endif
            if (result < 0 && errno == EINTR) {
                continue;
            }
            if (result <= 0) {
                throw std::runtime_error(format("failed to read MoE experts at offset %zu", offset + done));
            }
            done += (size_t) result;
        }
    }

    void read_expert_directv(const layer_state & state, int32_t expert, int32_t slot, bool window_mode) {
        const std::vector<binding> & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const std::vector<size_t>  & order    = window_mode ? state.dec_pack_order : state.pack_order;
        const std::string          & path     = window_mode ? state.dec_pack_path  : state.pack_path;
        const size_t base   = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride = window_mode ? state.dec_pack_stride : state.pack_stride;

        struct iovec iov[8];
        const int n = (int) order.size();
        if (n <= 0 || n > 8) {
            throw std::runtime_error("invalid MoE packed family count for preadv");
        }
        for (int i = 0; i < n; ++i) {
            const binding & b = bindings[order[(size_t) i]];
            iov[i].iov_base = (uint8_t *) b.tensor->data + (size_t) slot * b.entry->bytes_per_expert;
            iov[i].iov_len  = b.entry->bytes_per_expert;
        }
        readv_span(fd_for(path), base + (size_t) expert * stride, iov, n);
    }

    static const uint8_t * host_data(const ggml_tensor * tensor) {
        if (!tensor || !tensor->data || (tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer))) {
            return nullptr;
        }
        return (const uint8_t *) tensor->data;
    }

    static uint8_t * host_data(ggml_tensor * tensor) {
        return const_cast<uint8_t *>(host_data((const ggml_tensor *) tensor));
    }

    void read_i32_ids(const ggml_tensor * tensor, std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        ids.resize((size_t) (n_ids * n_tokens));
        if (const uint8_t * src = host_data(tensor)) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                memcpy(ids.data() + token * n_ids, src + (size_t) token * tensor->nb[1], row_bytes);
            }
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            ggml_backend_tensor_get(
                tensor,
                ids.data() + token * n_ids,
                (size_t) token * tensor->nb[1],
                row_bytes);
        }
    }

    void write_i32_ids(ggml_tensor * tensor, const std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        if (ids.size() != (size_t) (n_ids * n_tokens)) {
            throw std::runtime_error("MoE slot id count does not match tensor shape");
        }
        if (uint8_t * dst = host_data(tensor)) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                memcpy(dst + (size_t) token * tensor->nb[1], ids.data() + token * n_ids, row_bytes);
            }
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            ggml_backend_tensor_set(
                tensor,
                ids.data() + token * n_ids,
                (size_t) token * tensor->nb[1],
                row_bytes);
        }
    }

    void install_pending(layer_state & state, const std::vector<pending_install> & pending, bool window_mode) {
        const int n = (int) pending.size();
        if (n <= 0) {
            return;
        }
        std::vector<std::string> errs((size_t) n);
        auto read_one = [&](int i) {
            try {
                read_expert_directv(state, pending[(size_t) i].expert, pending[(size_t) i].slot, window_mode);
            } catch (const std::exception & e) {
                errs[(size_t) i] = e.what();
            }
        };

        const int n_th = std::max(1, std::min(les_io_threads(), n));
        if (n_th == 1) {
            for (int i = 0; i < n; ++i) {
                read_one(i);
            }
        } else {
            std::atomic<int> next{0};
            std::vector<std::thread> threads;
            threads.reserve((size_t) n_th);
            for (int th = 0; th < n_th; ++th) {
                threads.emplace_back([&]() {
                    for (;;) {
                        const int i = next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= n) {
                            break;
                        }
                        read_one(i);
                    }
                });
            }
            for (auto & th : threads) {
                th.join();
            }
        }
        for (int i = 0; i < n; ++i) {
            if (!errs[(size_t) i].empty()) {
                throw std::runtime_error(errs[(size_t) i]);
            }
        }
    }
};

void llama_moe_slot_runtime::map_custom(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    data->runtime->process(data->layer, src, dst);
}

void llama_moe_slot_runtime::map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    data->runtime->process(data->layer, a, dst, b);
}

llama_moe_slot_runtime::llama_moe_slot_runtime(const llama_model & model) :
    pimpl(std::make_unique<impl>(model)) {
    for (auto & item : pimpl->userdata) {
        item.runtime = this;
    }
}

llama_moe_slot_runtime::~llama_moe_slot_runtime() = default;

bool llama_moe_slot_runtime::uses_layer(int layer) const {
    return layer >= 0 && layer < (int) pimpl->layers.size() && pimpl->layers[layer].enabled;
}

bool llama_moe_slot_runtime::lookahead_prefetch_enabled() const {
    return pimpl->lookahead.enabled;
}

int llama_moe_slot_runtime::lookahead_prefetch_depth() const {
    return pimpl->lookahead.enabled ? (int) pimpl->lookahead.depth : 0;
}

int llama_moe_slot_runtime::decode_window() const {
    return (int) pimpl->decode_window;
}

int llama_moe_slot_runtime::window_max_rows() const {
    return 1;
}

void llama_moe_slot_runtime::set_lookahead_prefetch_depth(int depth) {
    if (pimpl->decode_window <= 0 || pimpl->prefetch_slots <= 0) {
        depth = 0;
    }
    pimpl->lookahead.set_depth(depth);
}

void llama_moe_slot_runtime::set_lookahead_pred(ggml_tensor * pred_ids) {
    pimpl->lookahead_pending = pred_ids;
}

ggml_tensor * llama_moe_slot_runtime::build_lookahead_only(ggml_context * ctx, ggml_tensor * pred, int target_layer) {
    if (!pred || !uses_layer(target_layer) || !pimpl->lookahead.enabled) {
        return nullptr;
    }
    return ggml_map_custom1(ctx, pred, map_custom_lookahead_only, 1, &pimpl->userdata[(size_t) target_layer]);
}

void llama_moe_slot_runtime::map_custom_lookahead_only(
        ggml_tensor * dst,
        const ggml_tensor * pred,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    auto * p = data->runtime->pimpl.get();
    const int target = data->layer;
    const int n = (int) pred->ne[0];
    memcpy(dst->data, pred->data, (size_t) n * sizeof(int32_t));
    if (!p->lookahead.enabled) {
        return;
    }
    // Arming before the first window phase would write into slots that the first
    // window process clears.
    if (p->decode_window > 0 && !p->was_window) {
        return;
    }
    std::vector<int32_t> ids;
    p->read_i32_ids(pred, ids);
    p->lookahead.arm(target, ids);
}

ggml_tensor * llama_moe_slot_runtime::predictor_state(int64_t ne0, int64_t ne1, ggml_backend_buffer_type_t buft) {
    if (pimpl->pred_state) {
        if (pimpl->pred_state->ne[0] != ne0 || pimpl->pred_state->ne[1] != ne1) {
            throw std::runtime_error("predictor_state: shape changed after first use");
        }
        return pimpl->pred_state;
    }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    pimpl->pred_ctx.reset(ggml_init(ip));
    pimpl->pred_state = ggml_new_tensor_2d(pimpl->pred_ctx.get(), GGML_TYPE_F32, ne0, ne1);
    ggml_set_name(pimpl->pred_state, "moe_pred_prev_state");
    pimpl->pred_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(pimpl->pred_ctx.get(), buft));
    if (!pimpl->pred_buf) {
        throw std::runtime_error("predictor_state: buffer allocation failed");
    }
    ggml_backend_buffer_clear(pimpl->pred_buf.get(), 0);
    pimpl->pred_step = 0;
    return pimpl->pred_state;
}

uint64_t & llama_moe_slot_runtime::predictor_step() {
    return pimpl->pred_step;
}

ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    ggml_tensor * pred = pimpl->lookahead_pending;
    pimpl->lookahead_pending = nullptr;
    if (pimpl->lookahead.enabled && pred) {
        return ggml_map_custom2(ctx, expert_ids, pred, map_custom_lookahead, 1, &pimpl->userdata[(size_t) layer]);
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom, 1, &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::process(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * slot_ids,
        const ggml_tensor * lookahead_pred) {
    if (!uses_layer(layer) ||
        expert_ids->type != GGML_TYPE_I32 ||
        slot_ids->type != GGML_TYPE_I32 ||
        expert_ids->ne[0] != slot_ids->ne[0] ||
        expert_ids->ne[1] != slot_ids->ne[1]) {
        throw std::runtime_error(format(
            "invalid MoE slot map tensors at layer %d type=%s/%s shape=%lldx%lld vs %lldx%lld",
            layer,
            ggml_type_name(expert_ids ? expert_ids->type : GGML_TYPE_COUNT),
            ggml_type_name(slot_ids ? slot_ids->type : GGML_TYPE_COUNT),
            expert_ids ? (long long) expert_ids->ne[0] : -1,
            expert_ids ? (long long) expert_ids->ne[1] : -1,
            slot_ids ? (long long) slot_ids->ne[0] : -1,
            slot_ids ? (long long) slot_ids->ne[1] : -1));
    }

    auto & state = pimpl->layers[layer];
    const int32_t n_rows = (int32_t) expert_ids->ne[1];
    if (layer == pimpl->first_moe_layer) {
        pimpl->cur_n_tokens = n_rows;
    }
    const int32_t n_tokens_ub = pimpl->cur_n_tokens > 0 ? pimpl->cur_n_tokens : n_rows;
    const bool decode = n_tokens_ub == 1;
    const bool window_mode = pimpl->decode_window > 0 && decode;
    const bool lookahead_step = pimpl->lookahead.enabled && decode;

    // The prefetch worker may write into the windows. Wait before a prefill, which
    // reuses the shared bank (and before the window mapping is cleared).
    if (pimpl->lookahead.enabled && !decode) {
        pimpl->lookahead.drain();
    }

    std::lock_guard<std::mutex> lock(state.mutex);

    if (window_mode && !pimpl->was_window) {
        for (auto & st : pimpl->layers) {
            if (!st.enabled || &st == &state) {
                continue;
            }
            std::lock_guard<std::mutex> lk(st.mutex);
            impl::clear_layer_cache(st);
        }
        impl::clear_layer_cache(state);
    }
    pimpl->was_window = window_mode;

    if (!window_mode) {
        impl::clear_layer_cache(state);
    }

    std::vector<int32_t> experts;
    pimpl->read_i32_ids(expert_ids, experts);
    const size_t count = experts.size();
    std::vector<int32_t> slots(count);
    std::vector<uint8_t> requested((size_t) pimpl->n_expert, 0);
    for (size_t i = 0; i < count; ++i) {
        if (experts[i] < 0 || experts[i] >= pimpl->n_expert) {
            throw std::runtime_error("MoE expert id is out of range");
        }
        requested[(size_t) experts[i]] = 1;
    }

    int32_t alloc_lo = 0;
    int32_t alloc_hi = pimpl->n_slots;
    if (window_mode) {
        alloc_hi = state.window_width > 0 ? state.window_width : pimpl->decode_window + pimpl->prefetch_slots;
    }

    std::vector<impl::pending_install> pending;
    pending.reserve((size_t) std::min<int32_t>(pimpl->n_slots, pimpl->n_expert));

    for (size_t pos = 0; pos < count; ++pos) {
        const int32_t expert = experts[pos];
        if (state.expert_to_slot[(size_t) expert] >= 0) {
            slots[pos] = state.expert_to_slot[(size_t) expert];
            continue;
        }

        int32_t slot = -1;
        for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
            if (state.slot_to_expert[(size_t) candidate] == kSlotFree) {
                slot = candidate;
                break;
            }
        }
        if (slot < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
                const int32_t resident = state.slot_to_expert[(size_t) candidate];
                if (resident == kSlotPending) {
                    continue;
                }
                if (!requested[(size_t) resident] && state.slot_age[(size_t) candidate] < oldest) {
                    oldest = state.slot_age[(size_t) candidate];
                    slot = candidate;
                }
            }
        }
        if (slot < 0) {
            throw std::runtime_error(format(
                "layer %d requires more than %d unique experts in one graph; reduce ubatch or increase --moe-slot-bank",
                layer, alloc_hi - alloc_lo));
        }

        const int32_t evicted = state.slot_to_expert[(size_t) slot];
        if (evicted >= 0) {
            state.expert_to_slot[(size_t) evicted] = kSlotFree;
        }
        state.slot_to_expert[(size_t) slot] = expert;
        state.expert_to_slot[(size_t) expert] = slot;
        state.slot_age[(size_t) slot] = ++state.age;
        slots[pos] = slot;
        pending.push_back({ expert, slot });
    }

    pimpl->install_pending(state, pending, window_mode);

    if (lookahead_step && window_mode && lookahead_pred) {
        std::vector<int32_t> pred;
        pimpl->read_i32_ids(lookahead_pred, pred);
        pimpl->lookahead.arm(layer + 1, pred);
    }

    for (size_t i = 0; i < count; ++i) {
        if (slots[i] < 0) {
            throw std::runtime_error("MoE expert was not installed");
        }
        state.slot_age[(size_t) slots[i]] = ++state.age;
    }
    pimpl->write_i32_ids(slot_ids, slots);
}
