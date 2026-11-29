// Minimal int8 inference engine for llama2.c-style models (see python/export.py).
// Portable C++: uses ESP32-S3 vector instructions on the board, plain C elsewhere.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace tinylm {

static const uint32_t MAGIC = 0x314D4C54;  // "TLM1"
static const int BLOCK = 32;               // int8 row lengths are padded to this
static const int MAX_LAYERS = 16;
static const int BOS = 1;

struct Matrix {
    int rows, cols, stride;  // stride = cols padded to a multiple of BLOCK
    const float* scale;      // one per row
    const int8_t* data;      // rows * stride, 16-byte aligned (e.g. in flash)
    int fast_first, fast_rows;  // rows [fast_first, fast_first + fast_rows) are read from `fast`
    const int8_t* fast;      // copy of those rows in faster memory
};

struct Layer { Matrix wq, wk, wv, wo, w1, w2, w3; };

// Precision of the stored keys and values. BF16 halves their memory.
enum KvFormat { KV_F32, KV_BF16 };

struct Config { int dim, hidden, layers, heads, kv_heads, vocab, seq; };

// Splits [0, rows) between workers and calls fn(ctx, first, last) on each.
typedef void (*RowFn)(void* ctx, int first, int last);
typedef void (*ParallelFor)(int rows, int stride, RowFn fn, void* ctx);
// Returns `bytes` of memory aligned to 16, or nullptr.
typedef void* (*Alloc)(size_t bytes);

// Large, releasable memory (PSRAM on the board) for the KV cache and weight copies.
struct Pool {
    Alloc alloc;
    void (*release)(void*);
    size_t (*available)();  // largest block that may still be allocated
};

class Engine {
public:
    // `blob` must be 16-byte aligned and stay valid while the engine is used.
    bool load(const uint8_t* blob, size_t size, Alloc alloc, ParallelFor parallel = nullptr);
    // Chooses what this engine computes: layers [first, last) and the output rows
    // [head_first, head_last). Allocates the KV cache for those layers, then copies
    // as many of the weights they use into the pool as fit (if `copy_weights`).
    // May be called again; earlier allocations are released.
    bool configure(const Pool& pool, int first, int last, int head_first, int head_last,
                   bool copy_weights, KvFormat kv_format = KV_F32);
    size_t copied_bytes() const { return copied; }
    size_t used_bytes() const { return used; }  // weight bytes this configuration reads
    // Processes one token at position `pos` and returns config().vocab logits.
    const float* forward(int token, int pos);

    // The same work in three steps, so that layers can run on different boards.
    void embed(int token);                          // token -> hidden()
    void run_layers(int first, int last, int pos);  // layers [first, last) on hidden()
    const float* head();                            // hidden() -> logits
    const float* head(int first, int last);         // fills only logits[first, last)
    float* hidden() { return x; }                   // config().dim values
    // Raw bytes of a token (not null-terminated).
    const char* piece(int token, int* length) const;
    const Config& config() const { return cfg; }

private:
    // out[r] for rows [first, last), using the quantised input in xq
    void matvec(const Matrix& m, float* out, int first, int last);
    void matvec(const Matrix& m, float* out) { matvec(m, out, 0, m.rows); }
    void release_all();
    void cache_rows(Matrix& m, int first, int last);
    void quantise(const float* x, int n);

    Config cfg;
    ParallelFor parallel_for;
    const float *final_norm, *att_norm, *ffn_norm;
    Matrix emb;
    Layer layer[MAX_LAYERS];
    const uint8_t* vocab_data;  // null if the file has no vocabulary
    Pool pool = {nullptr, nullptr, nullptr};
    void* owned[2 + MAX_LAYERS * 7 + 1];
    int owned_count = 0, kv_first = 0, kv_last = 0;
    size_t copied = 0, used = 0;
    int8_t* xq;
    float xq_scale;
    float *x, *normed, *q, *k, *v, *att_out, *tmp, *h1, *h3, *logits, *score;
    uint8_t *key_cache = nullptr, *value_cache = nullptr;  // float or uint16_t entries
    KvFormat format = KV_F32;
    float *rope_cos, *rope_sin;
};

}  // namespace tinylm
