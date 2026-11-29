// Wire format and reassembly for the two-board pipeline. Portable C++, no ESP headers.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace wire {

static const uint32_t MAGIC = 0x324D4C54;  // "TLM2"
static const size_t FRAG_BYTES = 228;
static const size_t MAX_MESSAGE = 4096;    // room for 1024 float32 activations

enum Type : uint8_t {
    HELLO, HELLO_ACK,
    CONFIG, READY,  // coordinator chooses the split; worker confirms
    ACTIVATION,     // coordinator -> worker: hidden vector after `split` layers
    HIDDEN,         // worker -> coordinator: final hidden vector (shared output step)
    TOKEN,          // worker -> coordinator: best token from the worker's output rows
};

struct __attribute__((packed)) Frame {
    uint32_t magic;
    uint8_t type;
    uint8_t split;        // layers already run by the sender
    uint8_t frag, total;  // fragment index and count
    uint32_t session;     // changes when the coordinator restarts
    uint32_t id;          // request number; a retransmission keeps it
    uint16_t pos;         // token position in the sequence
    uint16_t bytes;       // length of the whole message
    uint8_t payload[FRAG_BYTES];
};
static const size_t HEADER_BYTES = sizeof(Frame) - FRAG_BYTES;
static_assert(sizeof(Frame) <= 250, "ESP-NOW frame too large");

struct __attribute__((packed)) Setup {
    int32_t split;       // layers on the coordinator
    int32_t head_split;  // output rows on the coordinator (the worker takes the rest)
    int32_t kv_format;   // tinylm::KvFormat used by both boards
};

struct __attribute__((packed)) Ready {
    uint8_t ok;
    uint32_t copied_bytes, used_bytes;  // weights in PSRAM / weights this board reads
};

struct __attribute__((packed)) Reply {
    int32_t token;
    float logit;
    uint32_t compute_us;
};

inline uint8_t fragments(size_t bytes) { return (bytes + FRAG_BYTES - 1) / FRAG_BYTES; }
inline size_t fragment_length(size_t bytes, int frag) {
    const size_t left = bytes - frag * FRAG_BYTES;
    return left < FRAG_BYTES ? left : FRAG_BYTES;
}

// Collects the fragments of one message. Tolerates loss, duplicates and any order.
class Reassembler {
public:
    // `len` is the received frame length. Returns true each time a message completes.
    bool add(const Frame& f, size_t len) {
        if (len < HEADER_BYTES || f.bytes == 0 || f.bytes > MAX_MESSAGE ||
            f.total != fragments(f.bytes) || f.frag >= f.total ||
            len != HEADER_BYTES + fragment_length(f.bytes, f.frag)) return false;
        if (f.session != session || f.id != id || f.bytes != bytes) {
            session = f.session;
            id = f.id;
            bytes = f.bytes;
            seen = 0;
        }
        memcpy(buffer + f.frag * FRAG_BYTES, f.payload, len - HEADER_BYTES);
        seen |= 1u << f.frag;
        if (seen != (1u << f.total) - 1) return false;
        seen = 0;  // a full retransmission will complete it again
        return true;
    }
    const uint8_t* data() const { return buffer; }
    size_t size() const { return bytes; }

private:
    uint32_t session = 0, id = 0, seen = 0;
    uint16_t bytes = 0;
    uint8_t buffer[MAX_MESSAGE];
};
static_assert((MAX_MESSAGE + FRAG_BYTES - 1) / FRAG_BYTES < 32, "fragment mask too small");

}  // namespace wire
