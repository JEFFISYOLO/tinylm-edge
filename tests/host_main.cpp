// Runs the engine on the PC (plain C kernel) and prints the same log lines as the board.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "prompts.h"
#include "tinylm.h"

static void* aligned(size_t bytes) { return aligned_alloc(16, (bytes + 15) / 16 * 16); }

// A pool with a limited budget, to exercise partly copied weights.
static size_t budget = 0;
static void* pool_alloc(size_t bytes) { return aligned(bytes); }
static void pool_release(void* p) { free(p); }
static size_t pool_available() { return budget; }
static void* budget_alloc(size_t bytes) { return pool_alloc(bytes); }
static const tinylm::Pool POOL = {budget_alloc, pool_release, pool_available};

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.tlm [bf16]\n", argv[0]); return 2; }
    const tinylm::KvFormat kv = argc > 2 ? tinylm::KV_BF16 : tinylm::KV_F32;
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror("open"); return 1; }
    fseek(f, 0, SEEK_END);
    const size_t size = ftell(f);
    rewind(f);
    uint8_t* blob = (uint8_t*)aligned(size);
    if (!blob || fread(blob, 1, size, f) != size) { fprintf(stderr, "read failed\n"); return 1; }
    fclose(f);

    tinylm::Engine engine;
    if (!engine.load(blob, size, aligned)) { fprintf(stderr, "bad model\n"); return 1; }
    const tinylm::Config& c = engine.config();

    // A truncated file must be rejected, not read past its end.
    tinylm::Engine other;
    if (other.load(blob, size / 2, aligned)) { fprintf(stderr, "truncated model accepted\n"); return 1; }

    if (!engine.configure(POOL, 0, c.layers, 0, c.vocab, false, kv)) return 1;

    // Two engines, each with part of the layers, part of the output rows and only
    // some weights copied, must together give logits identical to one engine.
    {
        static tinylm::Engine front, back;
        if (!front.load(blob, size, aligned) || !back.load(blob, size, aligned)) return 1;
        const int steps = CASE_LEN[0] < 25 ? CASE_LEN[0] : 25;
        const int rows[] = {0, 1, c.vocab / 3, c.vocab};
        int configurations = 0;
        for (int split = 0; split <= c.layers; split++) {
            for (int head_split : rows) {
                budget = (size_t)(split + 1) * 1000 + head_split;  // arbitrary partial sizes
                if (!front.configure(POOL, 0, split, 0, head_split, true, kv) ||
                    !back.configure(POOL, split, c.layers, head_split, c.vocab, true, kv) ||
                    !engine.configure(POOL, 0, c.layers, 0, c.vocab, false, kv)) return 1;
                for (int pos = 0; pos < steps; pos++) {
                    const int token = CASE_TOKENS[0][pos];
                    const float* want = engine.forward(token, pos);
                    front.embed(token);
                    front.run_layers(0, split, pos);
                    memcpy(back.hidden(), front.hidden(), c.dim * sizeof(float));
                    back.run_layers(split, c.layers, pos);
                    memcpy(front.hidden(), back.hidden(), c.dim * sizeof(float));
                    const float* a = front.head(0, head_split);
                    const float* b = back.head(head_split, c.vocab);
                    if (memcmp(want, a, head_split * sizeof(float)) ||
                        memcmp(want + head_split, b + head_split,
                               (c.vocab - head_split) * sizeof(float))) {
                        fprintf(stderr, "split %d/%d differs at %d\n", split, head_split, pos);
                        return 1;
                    }
                }
                configurations++;
            }
        }
        fprintf(stderr, "split test: %d configurations bit-identical\n", configurations);
        budget = 0;
        if (!engine.configure(POOL, 0, c.layers, 0, c.vocab, false, kv)) return 1;
    }

    // Feed the reference tokens and record the engine's prediction at every step.
    for (int p = 0; p < CASE_COUNT; p++) {
        std::vector<int> top;
        std::vector<float> best;
        for (int pos = 0; pos < CASE_LEN[p]; pos++) {
            const float* logits = engine.forward(CASE_TOKENS[p][pos], pos);
            int t = 0;
            for (int i = 1; i < c.vocab; i++) if (logits[i] > logits[t]) t = i;
            top.push_back(t);
            best.push_back(logits[t]);
        }
        printf("TOP,pc,1,%d,", p);
        for (int t : top) printf("%d ", t);
        printf("\nLOGITS,pc,1,%d,", p);
        for (float v : best) printf("%.5f ", v);
        printf("\n");
    }
    return 0;
}
