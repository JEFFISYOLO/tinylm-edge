// Reassembly under random loss, duplication and reordering.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

#include "protocol.h"

static wire::Frame frame(const std::vector<uint8_t>& msg, uint32_t id, int i) {
    wire::Frame f = {};
    f.magic = wire::MAGIC;
    f.type = wire::ACTIVATION;
    f.session = 7;
    f.id = id;
    f.bytes = msg.size();
    f.total = wire::fragments(msg.size());
    f.frag = i;
    memcpy(f.payload, msg.data() + i * wire::FRAG_BYTES, wire::fragment_length(msg.size(), i));
    return f;
}

int main() {
    std::mt19937 rng(1);
    static wire::Reassembler r;
    int messages = 0, attempts = 0;
    for (uint32_t id = 1; id <= 20000; id++) {
        std::vector<uint8_t> msg(1 + rng() % wire::MAX_MESSAGE);
        for (auto& b : msg) b = rng();
        bool done = false;
        while (!done) {
            attempts++;
            std::vector<int> order;
            for (int i = 0; i < wire::fragments(msg.size()); i++) {
                if (rng() % 100 < 20) continue;           // 20% loss
                order.push_back(i);
                if (rng() % 100 < 10) order.push_back(i);  // 10% duplicates
            }
            std::shuffle(order.begin(), order.end(), rng);
            for (int i : order) {
                const wire::Frame f = frame(msg, id, i);
                if (r.add(f, wire::HEADER_BYTES + wire::fragment_length(msg.size(), i))) {
                    assert(r.size() == msg.size() && !memcmp(r.data(), msg.data(), msg.size()));
                    done = true;
                }
            }
        }
        messages++;
    }
    // malformed frames are ignored
    std::vector<uint8_t> msg(500, 1);
    wire::Frame f = frame(msg, 99999, 0);
    assert(!r.add(f, 3));
    f.frag = 200;
    assert(!r.add(f, sizeof f));
    f = frame(msg, 99999, 0);
    f.bytes = 60000;
    assert(!r.add(f, sizeof f));
    f = frame(msg, 99999, 0);
    assert(!r.add(f, wire::HEADER_BYTES + 5));
    printf("protocol test passed: %d messages, %d attempts\n", messages, attempts);
}
