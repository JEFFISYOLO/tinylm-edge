// Mirrors python/tinylm.py (int8 mode) operation for operation.
#include "tinylm.h"

#include <math.h>
#include <string.h>

#include <initializer_list>

#if defined(ARDUINO_ARCH_ESP32)
#include <sdkconfig.h>
#endif

namespace tinylm {

// Dot product of two 16-byte aligned int8 rows of length n (a multiple of BLOCK).
static inline int32_t dot(const int8_t* a, const int8_t* b, int n) {
#if defined(CONFIG_IDF_TARGET_ESP32S3)
    int32_t result;
    const uint32_t iterations = n / BLOCK;
    asm volatile(
        "ee.zero.accx\n"
        "loopnez %[n], 1f\n"
        "ee.vld.128.ip q0, %[a], 16\n"
        "ee.vld.128.ip q1, %[b], 16\n"
        "ee.vld.128.ip q2, %[a], 16\n"
        "ee.vld.128.ip q3, %[b], 16\n"
        "ee.vmulas.s8.accx q0, q1\n"
        "ee.vmulas.s8.accx q2, q3\n"
        "1:\n"
        "rur.accx_0 %[r]\n"
        : [r] "=r"(result), [a] "+r"(a), [b] "+r"(b)
        : [n] "r"(iterations)
        : "memory");
    return result;
#else
    int32_t acc = 0;
    for (int i = 0; i < n; i++) acc += (int32_t)a[i] * b[i];
    return acc;
#endif
}

static inline size_t kv_bytes(KvFormat f) { return f == KV_BF16 ? 2 : 4; }

struct MatvecJob { const Matrix* m; const int8_t* xq; float xs; float* out; int base; };

static void matvec_rows(void* ctx, int first, int last) {
    const MatvecJob& j = *(const MatvecJob*)ctx;
    const Matrix& m = *j.m;
    for (int r = j.base + first; r < j.base + last; r++) {
        // a view may start part-way through the matrix: fast rows are [skip, skip + count)
        const bool quick = m.fast && r >= m.fast_first && r < m.fast_first + m.fast_rows;
        const int8_t* row = quick ? m.fast + (size_t)(r - m.fast_first) * m.stride
                                  : m.data + (size_t)r * m.stride;
        const int32_t sum = dot(row, j.xq, m.stride);
        j.out[r] = (float)sum * j.xs * m.scale[r];
    }
}

void Engine::matvec(const Matrix& m, float* out, int first, int last) {
    MatvecJob job = {&m, xq, xq_scale, out, first};
    if (last <= first) return;
    if (parallel_for) parallel_for(last - first, m.stride, matvec_rows, &job);
    else matvec_rows(&job, 0, last - first);
}

void Engine::release_all() {
    while (owned_count) pool.release(owned[--owned_count]);
    key_cache = value_cache = nullptr;
    kv_first = kv_last = 0;
    copied = used = 0;
    emb.fast = nullptr;
    emb.fast_rows = 0;
    for (int i = 0; i < cfg.layers; i++) {
        Layer& l = layer[i];
        for (Matrix* m : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w1, &l.w2, &l.w3}) {
            m->fast = nullptr;
            m->fast_rows = 0;
        }
    }
}

// Copies as many of rows [first, last) into the pool as there is room for.
void Engine::cache_rows(Matrix& m, int first, int last) {
    used += (size_t)(last - first) * m.stride;
    size_t rows = pool.available() / m.stride;
    if (rows > (size_t)(last - first)) rows = last - first;
    if (rows == 0) return;
    int8_t* copy = (int8_t*)pool.alloc(rows * m.stride);
    if (!copy) return;
    memcpy(copy, m.data + (size_t)first * m.stride, rows * m.stride);
    owned[owned_count++] = copy;
    m.fast = copy;
    m.fast_first = first;
    m.fast_rows = rows;
    copied += rows * m.stride;
}

bool Engine::configure(const Pool& new_pool, int first, int last, int head_first, int head_last,
                       bool copy_weights, KvFormat kv_format) {
    if (first < 0 || last < first || last > cfg.layers || head_first < 0 ||
        head_last < head_first || head_last > cfg.vocab) return false;
    if (pool.release) release_all();
    pool = new_pool;
    const int kv = cfg.kv_heads * (cfg.dim / cfg.heads);
    format = kv_format;
    const size_t bytes = (size_t)(last - first) * cfg.seq * kv * kv_bytes(format);
    if (bytes) {
        key_cache = (uint8_t*)pool.alloc(bytes);
        if (key_cache) owned[owned_count++] = key_cache;
        value_cache = (uint8_t*)pool.alloc(bytes);
        if (value_cache) owned[owned_count++] = value_cache;
        if (!key_cache || !value_cache) { release_all(); return false; }
    }
    kv_first = first;
    kv_last = last;
    if (!copy_weights) return true;
    for (int i = first; i < last; i++) {
        Layer& l = layer[i];
        for (Matrix* m : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w1, &l.w2, &l.w3})
            cache_rows(*m, 0, m->rows);
    }
    if (head_last > head_first) cache_rows(emb, head_first, head_last);
    return true;
}

// Symmetric int8 quantisation of the input vector; padding is zeroed.
void Engine::quantise(const float* in, int n) {
    float largest = 0;
    for (int i = 0; i < n; i++) largest = fmaxf(largest, fabsf(in[i]));
    xq_scale = largest == 0 ? 1.0f : largest / 127.0f;
    for (int i = 0; i < n; i++) xq[i] = (int8_t)lrintf(in[i] / xq_scale);
    memset(xq + n, 0, (BLOCK - n % BLOCK) % BLOCK);
}

static void rms_norm(float* out, const float* in, const float* weight, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++) sum += in[i] * in[i];
    const float inv = 1.0f / sqrtf(sum / n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = weight[i] * in[i] * inv;
}

static void rope(float* vec, int length, int head_size, const float* c, const float* s) {
    for (int i = 0; i + 1 < length; i += 2) {
        const int f = (i % head_size) / 2;
        const float a = vec[i], b = vec[i + 1];
        vec[i] = a * c[f] - b * s[f];
        vec[i + 1] = a * s[f] + b * c[f];
    }
}

static inline float load_kv(const float* p) { return *p; }
static inline float load_kv(const uint16_t* p) {  // bfloat16 is the top half of a float
    const uint32_t bits = (uint32_t)*p << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}
static void store_kv(float* p, const float* in, int n) { memcpy(p, in, n * sizeof(float)); }
static void store_kv(uint16_t* p, const float* in, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &in[i], sizeof(bits));
        p[i] = (uint16_t)((bits + 0x8000u) >> 16);  // round half up
    }
}

// Stores the newest key and value, then runs causal multi-head attention for that
// position over the `pos + 1` cached entries.
// Kept out of run_layers: inlined there, the ESP32 compiler crashes.
template <typename T>
static __attribute__((noinline)) void attend(const float* q, const float* k, const float* v,
                                             T* keys, T* values, int pos, int heads, int rep,
                                             int head, int kv, float root, float* score,
                                             float* att_out) {
    store_kv(keys + (size_t)pos * kv, k, kv);
    store_kv(values + (size_t)pos * kv, v, kv);
    for (int h = 0; h < heads; h++) {
        const float* qh = q + h * head;
        const int offset = (h / rep) * head;
        float largest = -INFINITY;
        for (int t = 0; t <= pos; t++) {
            const T* key = keys + (size_t)t * kv + offset;
            float sum = 0;
            for (int i = 0; i < head; i++) sum += qh[i] * load_kv(key + i);
            score[t] = sum / root;
            largest = fmaxf(largest, score[t]);
        }
        float total = 0;
        for (int t = 0; t <= pos; t++) {
            score[t] = expf(score[t] - largest);
            total += score[t];
        }
        float* out = att_out + h * head;
        memset(out, 0, head * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            const float weight = score[t] / total;
            const T* value = values + (size_t)t * kv + offset;
            for (int i = 0; i < head; i++) out[i] += weight * load_kv(value + i);
        }
    }
}

namespace {
struct Reader {
    const uint8_t* base;
    size_t size, pos;
    bool ok;
    const uint8_t* take(size_t bytes) {  // every section starts on a 16-byte boundary
        pos = (pos + 15) & ~(size_t)15;
        if (pos > size || bytes > size - pos) { ok = false; return base; }
        const uint8_t* p = base + pos;
        pos += bytes;
        return p;
    }
    Matrix matrix(int rows, int cols) {
        Matrix m;
        m.rows = rows;
        m.cols = cols;
        m.stride = (cols + BLOCK - 1) / BLOCK * BLOCK;
        m.fast = nullptr;
        m.fast_first = m.fast_rows = 0;
        m.scale = (const float*)take(rows * sizeof(float));
        m.data = (const int8_t*)take((size_t)rows * m.stride);
        return m;
    }
};
}  // namespace

bool Engine::load(const uint8_t* blob, size_t size, Alloc alloc, ParallelFor parallel) {
    if (size < 64) return false;
    const uint32_t* header = (const uint32_t*)blob;
    if (header[0] != MAGIC) return false;
    cfg = {(int)header[1], (int)header[2], (int)header[3], (int)header[4],
           (int)header[5], (int)header[6], (int)header[7]};
    if (cfg.dim <= 0 || cfg.hidden <= 0 || cfg.vocab <= 0 || cfg.seq <= 0 || cfg.layers <= 0 ||
        cfg.layers > MAX_LAYERS || cfg.heads <= 0 || cfg.kv_heads <= 0 ||
        cfg.dim % cfg.heads || cfg.heads % cfg.kv_heads) return false;
    parallel_for = parallel;

    const int d = cfg.dim, head = d / cfg.heads, kv = cfg.kv_heads * head;
    Reader r = {blob, size, 64, true};
    final_norm = (const float*)r.take(d * sizeof(float));
    att_norm = (const float*)r.take(cfg.layers * d * sizeof(float));
    ffn_norm = (const float*)r.take(cfg.layers * d * sizeof(float));
    emb = r.matrix(cfg.vocab, d);
    for (int i = 0; i < cfg.layers; i++) {
        Layer& l = layer[i];
        l.wq = r.matrix(d, d);
        l.wk = r.matrix(kv, d);
        l.wv = r.matrix(kv, d);
        l.wo = r.matrix(d, d);
        l.w1 = r.matrix(cfg.hidden, d);
        l.w2 = r.matrix(d, cfg.hidden);
        l.w3 = r.matrix(cfg.hidden, d);
    }
    vocab_data = header[8] ? r.take(0) : nullptr;
    if (!r.ok) return false;

    const int longest = (cfg.hidden > d ? cfg.hidden : d) + BLOCK;
    xq = (int8_t*)alloc(longest);
    auto floats = [&](size_t n) { return (float*)alloc(n * sizeof(float)); };
    x = floats(d); normed = floats(d); q = floats(d); k = floats(kv); v = floats(kv);
    att_out = floats(d); tmp = floats(d); h1 = floats(cfg.hidden); h3 = floats(cfg.hidden);
    logits = floats(cfg.vocab); score = floats(cfg.seq);
    rope_cos = floats((size_t)cfg.seq * head / 2); rope_sin = floats((size_t)cfg.seq * head / 2);
    if (!xq || !x || !normed || !q || !k || !v || !att_out || !tmp || !h1 || !h3 || !logits ||
        !score || !rope_cos || !rope_sin) return false;

    // Per-row scales are small and read on every pass: keep them in working memory.
    auto keep = [&](Matrix& m) {
        float* copy = floats(m.rows);
        if (!copy) return false;
        memcpy(copy, m.scale, m.rows * sizeof(float));
        m.scale = copy;
        return true;
    };
    if (!keep(emb)) return false;
    for (int i = 0; i < cfg.layers; i++) {
        Layer& l = layer[i];
        for (Matrix* m : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w1, &l.w2, &l.w3})
            if (!keep(*m)) return false;
    }

    for (int f = 0; f < head / 2; f++) {
        const double freq = 1.0 / pow(10000.0, (double)(2 * f) / head);
        for (int pos = 0; pos < cfg.seq; pos++) {
            rope_cos[pos * (head / 2) + f] = (float)cos(pos * freq);
            rope_sin[pos * (head / 2) + f] = (float)sin(pos * freq);
        }
    }
    return true;
}

const float* Engine::forward(int token, int pos) {
    embed(token);
    run_layers(0, cfg.layers, pos);
    return head();
}

void Engine::embed(int token) {
    const int d = cfg.dim;
    const bool quick = emb.fast && token >= emb.fast_first && token < emb.fast_first + emb.fast_rows;
    const int8_t* row = quick ? emb.fast + (size_t)(token - emb.fast_first) * emb.stride
                              : emb.data + (size_t)token * emb.stride;
    for (int i = 0; i < d; i++) x[i] = row[i] * emb.scale[token];
}

void Engine::run_layers(int first, int last, int pos) {
    if (first < kv_first || last > kv_last) return;  // not configured for these layers
    const int d = cfg.dim, head = d / cfg.heads, kv = cfg.kv_heads * head;
    const int rep = cfg.heads / cfg.kv_heads;
    const float* c = rope_cos + pos * (head / 2);
    const float* s = rope_sin + pos * (head / 2);
    const float root = sqrtf((float)head);

    for (int l = first; l < last; l++) {
        const Layer& w = layer[l];

        // attention
        rms_norm(normed, x, att_norm + l * d, d);
        quantise(normed, d);
        matvec(w.wq, q);
        matvec(w.wk, k);
        matvec(w.wv, v);
        rope(q, d, head, c, s);
        rope(k, kv, head, c, s);
        const size_t offset = (size_t)(l - kv_first) * cfg.seq * kv * kv_bytes(format);
        if (format == KV_BF16)
            attend(q, k, v, (uint16_t*)(key_cache + offset), (uint16_t*)(value_cache + offset),
                   pos, cfg.heads, rep, head, kv, root, score, att_out);
        else
            attend(q, k, v, (float*)(key_cache + offset), (float*)(value_cache + offset),
                   pos, cfg.heads, rep, head, kv, root, score, att_out);
        quantise(att_out, d);
        matvec(w.wo, tmp);
        for (int i = 0; i < d; i++) x[i] += tmp[i];

        // feed-forward
        rms_norm(normed, x, ffn_norm + l * d, d);
        quantise(normed, d);
        matvec(w.w1, h1);
        matvec(w.w3, h3);
        for (int i = 0; i < cfg.hidden; i++) h1[i] = h1[i] / (1.0f + expf(-h1[i])) * h3[i];
        quantise(h1, cfg.hidden);
        matvec(w.w2, tmp);
        for (int i = 0; i < d; i++) x[i] += tmp[i];
    }

}

const float* Engine::head() { return head(0, cfg.vocab); }

const float* Engine::head(int first, int last) {
    const int d = cfg.dim;
    rms_norm(normed, x, final_norm, d);
    quantise(normed, d);
    matvec(emb, logits, first, last);
    return logits;
}

const char* Engine::piece(int token, int* length) const {
    if (!vocab_data) { *length = 0; return ""; }
    const uint8_t* p = vocab_data;
    for (int i = 0; i < token; i++) p += 2 + (p[0] | (p[1] << 8));
    *length = p[0] | (p[1] << 8);
    return (const char*)p + 2;
}

}  // namespace tinylm
