// Inference split across two ESP32-S3 boards over ESP-NOW.
//
// A configuration is (split, head_split):
//   coordinator: layers [0, split) and output rows [0, head_split)
//   worker:      layers [split, end) and output rows [head_split, vocab)
// Activations are sent as float32, so results equal those of a single board.
// Each board fills its PSRAM with the weights it uses; the rest stay in flash.
//
// Stop-and-wait: the coordinator retransmits until the matching reply arrives, and
// the worker never runs the same request twice.
#include <Arduino.h>
#include <WiFi.h>
#include <esp_heap_caps.h>
#include <esp_now.h>
#include <esp_partition.h>
#include <esp_timer.h>
#include <esp_wifi.h>

#include "prompts.h"
#include "protocol.h"
#include "tinylm.h"

static const uint8_t CHANNEL = 1;
static const wifi_phy_rate_t RATE = WIFI_PHY_RATE_24M;

static void fail(const char* why) {
    for (;;) {
        Serial.printf("ERROR,%s\n", why);
        delay(3000);
    }
}

// ---- two-core row splitting -------------------------------------------------
static const int PARALLEL_MIN_WEIGHTS = 8192;
static tinylm::RowFn job_fn;
static void* job_ctx;
static int job_first, job_last;
static TaskHandle_t main_task, helper_task;

static void helper(void*) {
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        job_fn(job_ctx, job_first, job_last);
        xTaskNotifyGive(main_task);
    }
}

static void parallel_for(int rows, int stride, tinylm::RowFn fn, void* ctx) {
    if (rows * stride < PARALLEL_MIN_WEIGHTS) {
        fn(ctx, 0, rows);
        return;
    }
    job_fn = fn;
    job_ctx = ctx;
    job_first = rows / 2;
    job_last = rows;
    xTaskNotifyGive(helper_task);
    fn(ctx, 0, rows / 2);
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
}

// ---- model ------------------------------------------------------------------
static const size_t PSRAM_RESERVE = 64 * 1024;

static void* psram_alloc(size_t bytes) {
    return heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM);
}
static void psram_release(void* p) { heap_caps_free(p); }
static size_t psram_available() {
    const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);
    return largest > PSRAM_RESERVE ? largest - PSRAM_RESERVE : 0;
}
static const tinylm::Pool POOL = {psram_alloc, psram_release, psram_available};

// Small working vectors go to fast internal RAM.
static void* engine_alloc(size_t bytes) {
    if (bytes <= 8192) {
        void* p = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (p) return p;
    }
    return psram_alloc(bytes);
}

static tinylm::Engine engine;
static uint32_t model_bytes;

static void load_model() {
    const esp_partition_t* part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "model");
    if (!part || esp_partition_read(part, part->size - 4, &model_bytes, 4) != ESP_OK ||
        model_bytes == 0 || model_bytes > part->size - 4) fail("no model in flash");
    const void* mapped = nullptr;
    static spi_flash_mmap_handle_t handle;
    if (esp_partition_mmap(part, 0, model_bytes, SPI_FLASH_MMAP_DATA, &mapped, &handle) != ESP_OK)
        fail("cannot map model");
    if (!engine.load((const uint8_t*)mapped, model_bytes, engine_alloc, parallel_for))
        fail("engine load failed");
    if (engine.config().dim * sizeof(float) > wire::MAX_MESSAGE) fail("activation too large");
}

static int argmax(const float* v, int first, int last) {
    int top = first;
    for (int i = first + 1; i < last; i++) if (v[i] > v[top]) top = i;
    return top;
}

// ---- radio ------------------------------------------------------------------
struct Packet { uint8_t mac[6]; uint16_t len; wire::Frame frame; };

static QueueHandle_t rx_queue;
static SemaphoreHandle_t tx_done;
static volatile bool tx_ok;
static const uint8_t BROADCAST[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

static void on_recv(const uint8_t* mac, const uint8_t* data, int len) {
    if (len < (int)wire::HEADER_BYTES || len > (int)sizeof(wire::Frame)) return;
    static Packet p;  // only the Wi-Fi task runs this callback
    memcpy(p.mac, mac, 6);
    p.len = len;
    memcpy(&p.frame, data, len);
    if (p.frame.magic == wire::MAGIC) xQueueSend(rx_queue, &p, 0);
}

static void on_sent(const uint8_t*, esp_now_send_status_t status) {
    tx_ok = status == ESP_NOW_SEND_SUCCESS;
    xSemaphoreGive(tx_done);
}

static void add_peer(const uint8_t* mac) {
    if (esp_now_is_peer_exist(mac)) return;
    esp_now_peer_info_t peer = {};
    memcpy(peer.peer_addr, mac, 6);
    peer.channel = CHANNEL;
    peer.ifidx = WIFI_IF_STA;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
}

static bool send_frame(const uint8_t* mac, const wire::Frame& f, size_t payload) {
    xSemaphoreTake(tx_done, 0);
    if (esp_now_send(mac, (const uint8_t*)&f, wire::HEADER_BYTES + payload) != ESP_OK) return false;
    return xSemaphoreTake(tx_done, pdMS_TO_TICKS(100)) == pdTRUE && tx_ok;
}

// Sends a message as fragments; returns the number that were not acknowledged.
static int send_message(const uint8_t* mac, wire::Frame f, const void* data, size_t bytes) {
    int unacknowledged = 0;
    f.magic = wire::MAGIC;
    f.bytes = bytes;
    f.total = wire::fragments(bytes);
    for (int i = 0; i < f.total; i++) {
        const size_t n = wire::fragment_length(bytes, i);
        f.frag = i;
        memcpy(f.payload, (const uint8_t*)data + i * wire::FRAG_BYTES, n);
        if (!send_frame(mac, f, n)) unacknowledged++;
    }
    return unacknowledged;
}

static void start_radio() {
    rx_queue = xQueueCreate(24, sizeof(Packet));
    tx_done = xSemaphoreCreateBinary();
    WiFi.mode(WIFI_STA);
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(CHANNEL, WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_now_init());
    esp_now_register_recv_cb(on_recv);
    esp_now_register_send_cb(on_sent);
    ESP_ERROR_CHECK(esp_wifi_config_espnow_rate(WIFI_IF_STA, RATE));
    add_peer(BROADCAST);
}

void setup() {
    Serial.setRxBufferSize(1024);
    Serial.begin(115200);
    delay(3000);
    main_task = xTaskGetCurrentTaskHandle();
    xTaskCreatePinnedToCore(helper, "helper", 4096, nullptr, 1, &helper_task, 1 - xPortGetCoreID());
    load_model();
    start_radio();
}

#if !ROLE_COORDINATOR
// ---- worker -----------------------------------------------------------------
static void reply_with(const uint8_t* mac, const wire::Frame& request, wire::Type type,
                       const void* data, size_t bytes) {
    wire::Frame r = {};
    r.type = type;
    r.session = request.session;
    r.id = request.id;
    send_message(mac, r, data, bytes);
}

void loop() {
    static Packet p;
    static wire::Reassembler message;
    static uint32_t session = 0, done_id = 0;
    static wire::Setup setup_now = {};
    static wire::Ready ready = {};
    static wire::Reply reply;
    static float final_hidden[wire::MAX_MESSAGE / sizeof(float)];
    if (xQueueReceive(rx_queue, &p, portMAX_DELAY) != pdTRUE) return;
    const wire::Frame& f = p.frame;
    const tinylm::Config& c = engine.config();
    const size_t hidden_bytes = c.dim * sizeof(float);

    if (f.type == wire::HELLO) {
        add_peer(p.mac);
        reply_with(p.mac, f, wire::HELLO_ACK, &model_bytes, sizeof(model_bytes));
        return;
    }
    if ((f.type != wire::CONFIG && f.type != wire::ACTIVATION) || !message.add(f, p.len)) return;
    if (f.session != session) {
        session = f.session;
        done_id = 0;
        ready = {};
    }
    if (f.id < done_id) return;  // stale request
    add_peer(p.mac);

    if (f.type == wire::CONFIG) {
        if (message.size() != sizeof(wire::Setup)) return;
        if (f.id > done_id) {
            memcpy(&setup_now, message.data(), sizeof(setup_now));
            ready.ok = engine.configure(POOL, setup_now.split, c.layers, setup_now.head_split,
                                        c.vocab, true, (tinylm::KvFormat)setup_now.kv_format);
            ready.copied_bytes = engine.copied_bytes();
            ready.used_bytes = engine.used_bytes();
            done_id = f.id;
        }
        reply_with(p.mac, f, wire::READY, &ready, sizeof(ready));
        return;
    }

    if (!ready.ok || message.size() != hidden_bytes || f.pos >= c.seq ||
        f.split != setup_now.split) return;
    // When both boards share the output step, the coordinator needs the final vector.
    const bool share = setup_now.head_split > 0 && setup_now.split < c.layers;
    if (f.id > done_id) {
        const int64_t t0 = esp_timer_get_time();
        memcpy(engine.hidden(), message.data(), hidden_bytes);
        engine.run_layers(setup_now.split, c.layers, f.pos);
        if (share) {
            memcpy(final_hidden, engine.hidden(), hidden_bytes);
            reply_with(p.mac, f, wire::HIDDEN, final_hidden, hidden_bytes);
        }
        const float* logits = engine.head(setup_now.head_split, c.vocab);
        reply.token = argmax(logits, setup_now.head_split, c.vocab);
        reply.logit = logits[reply.token];
        reply.compute_us = esp_timer_get_time() - t0;
        done_id = f.id;
    } else if (share) {  // a reply was lost: send the stored results again
        reply_with(p.mac, f, wire::HIDDEN, final_hidden, hidden_bytes);
    }
    reply_with(p.mac, f, wire::TOKEN, &reply, sizeof(reply));
}

#else
// ---- coordinator ------------------------------------------------------------
static const uint32_t REPLY_TIMEOUT_MS = 2000;  // longer than any worker computation
static const uint32_t CONFIG_TIMEOUT_MS = 20000;
static const int MAX_ATTEMPTS = 10;
static uint8_t peer[6];
static bool found = false;
static uint32_t session, next_id;

struct Stats {
    int64_t total_us = 0, own_us = 0, worker_us = 0;
    int tokens = 0, retransmits = 0, unacknowledged = 0;
};
struct Result { int token; float logit; };

// What has arrived so far for the current request.
struct Inbox {
    uint32_t id;
    bool has_hidden, has_token, has_ready;
    float hidden[wire::MAX_MESSAGE / sizeof(float)];
    wire::Reply reply;
    wire::Ready ready;
};
static Inbox inbox;

// Reads packets until `wanted` becomes true or the time runs out.
static bool collect(const bool& wanted, uint32_t timeout_ms) {
    static Packet p;
    static wire::Reassembler message;
    const int64_t end = esp_timer_get_time() + timeout_ms * 1000LL;
    int64_t left;
    while (!wanted && (left = end - esp_timer_get_time()) > 0) {
        if (xQueueReceive(rx_queue, &p, pdMS_TO_TICKS(left / 1000 + 1)) != pdTRUE) continue;
        const wire::Frame& f = p.frame;
        if (f.session != session || f.id != inbox.id || !message.add(f, p.len)) continue;
        if (f.type == wire::TOKEN && message.size() == sizeof(inbox.reply)) {
            memcpy(&inbox.reply, message.data(), message.size());
            inbox.has_token = true;
        } else if (f.type == wire::READY && message.size() == sizeof(inbox.ready)) {
            memcpy(&inbox.ready, message.data(), message.size());
            inbox.has_ready = true;
        } else if (f.type == wire::HIDDEN &&
                   message.size() == engine.config().dim * sizeof(float)) {
            memcpy(inbox.hidden, message.data(), message.size());
            inbox.has_hidden = true;
        }
    }
    return wanted;
}

static wire::Frame request(wire::Type type, int split, int pos) {
    wire::Frame f = {};
    f.type = type;
    f.split = split;
    f.session = session;
    f.id = ++next_id;
    f.pos = pos;
    inbox.id = f.id;
    inbox.has_hidden = inbox.has_token = inbox.has_ready = false;
    return f;
}

// Sends the request again each time `wanted` fails to arrive in time.
static bool await(const bool& wanted, const wire::Frame& f, const void* data, size_t bytes,
                  uint32_t timeout_ms, Stats& s) {
    for (int attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
        if (collect(wanted, timeout_ms)) return true;
        s.retransmits++;
        s.unacknowledged += send_message(peer, f, data, bytes);
    }
    return false;
}

static bool split_step(int token, int pos, int split, int head_split, Result& out, Stats& s) {
    static float sent[wire::MAX_MESSAGE / sizeof(float)];
    const tinylm::Config& c = engine.config();
    const size_t bytes = c.dim * sizeof(float);
    const int64_t t0 = esp_timer_get_time();
    engine.embed(token);
    engine.run_layers(0, split, pos);
    memcpy(sent, engine.hidden(), bytes);  // kept for retransmission
    int64_t own = esp_timer_get_time() - t0;

    const wire::Frame f = request(wire::ACTIVATION, split, pos);
    s.unacknowledged += send_message(peer, f, sent, bytes);

    int top = -1;
    const float* logits = nullptr;
    if (head_split > 0) {
        if (split < c.layers) {
            if (!await(inbox.has_hidden, f, sent, bytes, REPLY_TIMEOUT_MS, s)) return false;
            memcpy(engine.hidden(), inbox.hidden, bytes);
        }
        const int64_t t1 = esp_timer_get_time();
        logits = engine.head(0, head_split);
        top = argmax(logits, 0, head_split);
        own += esp_timer_get_time() - t1;
    }
    if (!await(inbox.has_token, f, sent, bytes, REPLY_TIMEOUT_MS, s)) return false;

    out = {inbox.reply.token, inbox.reply.logit};
    // ties go to the lower token number, as on a single board
    if (top >= 0 && logits[top] >= out.logit) out = {top, logits[top]};
    s.total_us += esp_timer_get_time() - t0;
    s.own_us += own;
    s.worker_us += inbox.reply.compute_us;
    s.tokens++;
    return true;
}

#ifndef DEMO
#define DEMO 0
#endif
static const int REPEATS = 3;
static int local_top[CASE_COUNT][512];
static float local_logit[CASE_COUNT][512];

// split < 0 runs the whole model on this board (the baseline).
static bool run_config(int split, int head_split, tinylm::KvFormat kv, int repeat) {
    static int top[512];
    static float best[512];
    const tinylm::Config& c = engine.config();
    const bool local = split < 0;
    Stats s;
    int same = 0;
    float largest = 0;
    char name[24], shape[16];
    if (local) snprintf(shape, sizeof(shape), "local");
    else snprintf(shape, sizeof(shape), "k%dh%d", split, head_split);
    snprintf(name, sizeof(name), "%s-%s-r%d", shape, kv == tinylm::KV_BF16 ? "bf16" : "f32", repeat);

    if (!engine.configure(POOL, 0, local ? c.layers : split, 0, local ? c.vocab : head_split, true,
                          kv)) {
        Serial.printf("ERROR,%s,does not fit on the coordinator\n", name);
        return true;
    }
    Serial.printf("MEM,%s,coordinator,psram=%u,weights=%u\n", name,
                  (unsigned)engine.copied_bytes(), (unsigned)engine.used_bytes());
    if (!local) {
        const wire::Setup setup_now = {split, head_split, kv};
        const wire::Frame f = request(wire::CONFIG, split, 0);
        send_message(peer, f, &setup_now, sizeof(setup_now));
        if (!await(inbox.has_ready, f, &setup_now, sizeof(setup_now), CONFIG_TIMEOUT_MS, s)) {
            found = false;
            return false;
        }
        if (!inbox.ready.ok) {
            Serial.printf("ERROR,%s,does not fit on the worker\n", name);
            return true;
        }
        Serial.printf("MEM,%s,worker,psram=%u,weights=%u\n", name,
                      (unsigned)inbox.ready.copied_bytes, (unsigned)inbox.ready.used_bytes);
        s = Stats();
    }

    static uint32_t took[512];  // microseconds per token position
    for (int p = 0; p < CASE_COUNT; p++) {
        for (int pos = 0; pos < CASE_LEN[p]; pos++) {
            Result r;
            const int64_t before = s.total_us;
            if (local) {
                const int64_t t0 = esp_timer_get_time();
                const float* logits = engine.forward(CASE_TOKENS[p][pos], pos);
                r.token = argmax(logits, 0, c.vocab);
                s.total_us += esp_timer_get_time() - t0;
                s.tokens++;
                r.logit = logits[r.token];
                local_top[p][pos] = r.token;
                local_logit[p][pos] = r.logit;
            } else {
                if (!split_step(CASE_TOKENS[p][pos], pos, split, head_split, r, s)) {
                    Serial.printf("ERROR,lost worker,%s,case=%d,pos=%d\n", name, p, pos);
                    found = false;
                    return false;
                }
                same += r.token == local_top[p][pos] && r.logit == local_logit[p][pos];
                largest = fmaxf(largest, fabsf(r.logit - local_logit[p][pos]));
            }
            top[pos] = r.token;
            best[pos] = r.logit;
            took[pos] = s.total_us - before;
            delay(1);  // not timed
        }
        Serial.printf("TIMES,%s,2,%d,", name, p);
        for (int i = 0; i < CASE_LEN[p]; i++) Serial.printf("%u ", (unsigned)took[i]);
        Serial.println();
        Serial.printf("TOP,%s,2,%d,", name, p);
        for (int i = 0; i < CASE_LEN[p]; i++) Serial.printf("%d ", top[i]);
        Serial.printf("\nLOGITS,%s,2,%d,", name, p);
        for (int i = 0; i < CASE_LEN[p]; i++) Serial.printf("%.5f ", best[i]);
        Serial.println();
    }
    const float n = s.tokens;
    Serial.printf("SPEED,%s,tokens=%d,tokens_per_s=%.3f,ms_per_token=%.2f", name, s.tokens,
                  n * 1e6 / s.total_us, s.total_us / n / 1000);
    if (!local) {
        Serial.printf(",coordinator_ms=%.2f,worker_ms=%.2f,retransmits=%d,unacked=%d",
                      s.own_us / n / 1000, s.worker_us / n / 1000, s.retransmits,
                      s.unacknowledged);
        Serial.printf("\nEXACT,%s,identical=%d/%d,max_logit_diff=%.6f", name, same, s.tokens, largest);
    }
    Serial.println();
    return true;
}

// Looks for a worker holding the same model.
static bool find_worker() {
    static Packet p;
    session = esp_random();
    next_id = 0;
    wire::Frame f = {};
    f.type = wire::HELLO;
    f.session = session;
    const uint8_t none = 0;
    send_message(BROADCAST, f, &none, 1);
    uint32_t other = 0;
    if (xQueueReceive(rx_queue, &p, pdMS_TO_TICKS(500)) == pdTRUE &&
        p.frame.type == wire::HELLO_ACK && p.frame.session == session)
        memcpy(&other, p.frame.payload, 4);
    if (other != model_bytes) {
        if (other) Serial.println("worker has a different model");
        return false;
    }
    memcpy(peer, p.mac, 6);
    add_peer(peer);
    found = true;
    return true;
}

#if DEMO
// ---- demo: the PC sends a prompt, the boards stream tokens back --------------
//   RUN <1|2> <steps> <token> <token> ...     1 = this board only, 2 = both boards
static int active = 0;  // number of boards in the current configuration

static bool set_mode(int boards) {
    if (boards == active) return true;
    const tinylm::Config& c = engine.config();
    const int split = boards == 2 ? c.layers / 2 : c.layers;
    const int rows = boards == 2 ? 4 * (c.vocab / 8) : c.vocab;
    active = 0;
    if (!engine.configure(POOL, 0, split, 0, rows, true, tinylm::KV_BF16)) {
        Serial.println("FAIL,model does not fit on this board");
        return false;
    }
    if (boards == 2) {
        if (!found && !find_worker()) {
            Serial.println("FAIL,worker board not found");
            return false;
        }
        const wire::Setup setup_now = {split, rows, tinylm::KV_BF16};
        const wire::Frame f = request(wire::CONFIG, split, 0);
        Stats s;
        send_message(peer, f, &setup_now, sizeof(setup_now));
        if (!await(inbox.has_ready, f, &setup_now, sizeof(setup_now), 3000, s) || !inbox.ready.ok) {
            found = false;
            Serial.println("FAIL,worker did not accept the configuration");
            return false;
        }
    }
    Serial.printf("MODE,%d,layers_here=%d,output_rows_here=%d,weights_in_psram=%u\n", boards, split,
                  rows, (unsigned)engine.copied_bytes());
    active = boards;
    return true;
}

static void generate(int boards, int steps, const int* prompt, int length) {
    if (!set_mode(boards)) return;
    const tinylm::Config& c = engine.config();
    Stats s;
    int token = prompt[0];
    int64_t total = 0;
    int pos = 0;
    for (; pos < steps && pos < c.seq; pos++) {
        Result r;
        const int64_t t0 = esp_timer_get_time();
        if (boards == 2) {
            if (!split_step(token, pos, c.layers / 2, 4 * (c.vocab / 8), r, s)) {
                found = false;
                active = 0;
                Serial.println("FAIL,lost the worker board");
                return;
            }
        } else {
            const float* logits = engine.forward(token, pos);
            r.token = argmax(logits, 0, c.vocab);
        }
        const int64_t us = esp_timer_get_time() - t0;
        total += us;
        const bool given = pos + 1 < length;  // still reading the prompt
        token = given ? prompt[pos + 1] : r.token;
        if (!given && token == tinylm::BOS) break;
        Serial.printf("T,%d,%u,%d\n", token, (unsigned)us, given);
        delay(1);
    }
    const int done = pos < steps ? pos + 1 : pos;
    Serial.printf("END,tokens=%d,tokens_per_s=%.2f,retransmits=%d\n", done,
                  done * 1e6 / (total ? total : 1), s.retransmits);
}

void loop() {
    static char line[1024];
    static size_t used = 0;
    while (Serial.available()) {
        const char ch = Serial.read();
        if (ch != '\n') {
            if (used < sizeof(line) - 1) line[used++] = ch;
            continue;
        }
        line[used] = 0;
        used = 0;
        static int prompt[128];
        int boards = 0, steps = 0, length = 0, consumed = 0;
        if (sscanf(line, "RUN %d %d%n", &boards, &steps, &consumed) != 2 || boards < 1 || boards > 2) {
            Serial.println("FAIL,unknown command");
            continue;
        }
        const char* rest = line + consumed;
        int value, n;
        while (length < 128 && sscanf(rest, "%d%n", &value, &n) == 1) {
            if (value < 0 || value >= engine.config().vocab) break;
            prompt[length++] = value;
            rest += n;
        }
        if (length == 0) {
            Serial.println("FAIL,empty prompt");
            continue;
        }
        generate(boards, steps, prompt, length);
    }
    delay(5);
}
#else
void loop() {
    if (!found) {
        if (!find_worker()) Serial.println("waiting for worker board...");
        return;
    }
    const tinylm::Config& c = engine.config();
    const int L = c.layers;
    // {layers on coordinator, output rows on coordinator}; the first is the baseline,
    // which must run first because the others are compared with it
    const int configs[][2] = {
        {-1, 0}, {L / 2, 0}, {L, 0}, {L / 2, 4 * (c.vocab / 8)},
    };
    const int count = sizeof(configs) / sizeof(configs[0]);
    Serial.println("\n=== split ===");
    Serial.printf("INFO,dim=%d,layers=%d,vocab=%d,model_bytes=%u,activation_bytes=%u,rate=24M\n",
                  c.dim, L, c.vocab, (unsigned)model_bytes, (unsigned)(c.dim * sizeof(float)));
    for (int repeat = 1; repeat <= REPEATS; repeat++) {
        for (tinylm::KvFormat kv : {tinylm::KV_F32, tinylm::KV_BF16}) {
            for (int i = 0; i < count; i++) {
                // rotate the order of the split runs between repeats
                const int j = i == 0 ? 0 : 1 + (i - 1 + repeat - 1) % (count - 1);
                if (!run_config(configs[j][0], configs[j][1], kv, repeat)) return;
            }
        }
    }
    Serial.println("=== done, repeating in 15 s ===");
    delay(15000);
}
#endif  // DEMO
#endif
