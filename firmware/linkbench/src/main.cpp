// ESP-NOW benchmark modelling one pipeline step: the pinger sends an
// activation-sized message (fragmented), and the echo board replies with a
// 4-byte "token" once every fragment has arrived. No application-level retries,
// so a lost message is counted as lost.
#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_timer.h>
#include <esp_wifi.h>

static const uint32_t MAGIC = 0x4C4D4531;
static const uint8_t CHANNEL = 1;
static const size_t FRAG_BYTES = 236;  // 14-byte header keeps frames within 250

enum Type : uint8_t { HELLO, HELLO_ACK, DATA, REPLY };

struct __attribute__((packed)) Frame {
    uint32_t magic;
    uint8_t type, rate, frag, total;
    uint32_t seq;
    uint16_t len;
    uint8_t payload[FRAG_BYTES];
};
static const size_t HEADER_BYTES = sizeof(Frame) - FRAG_BYTES;
static_assert(sizeof(Frame) <= ESP_NOW_MAX_DATA_LEN, "frame too large");

struct Packet { uint8_t mac[6]; Frame frame; };

static QueueHandle_t rx_queue;
static SemaphoreHandle_t tx_done;
static volatile bool tx_ok;
static const uint8_t BROADCAST[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

static void on_recv(const uint8_t* mac, const uint8_t* data, int len) {
    if (len < (int)HEADER_BYTES || len > (int)sizeof(Frame)) return;
    Packet p = {};
    memcpy(p.mac, mac, 6);
    memcpy(&p.frame, data, len);
    if (p.frame.magic == MAGIC) xQueueSend(rx_queue, &p, 0);
}

static void on_sent(const uint8_t*, esp_now_send_status_t status) {
    tx_ok = status == ESP_NOW_SEND_SUCCESS;  // unicast: peer acknowledged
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

static bool send_frame(const uint8_t* mac, Frame& f) {
    xSemaphoreTake(tx_done, 0);  // clear any old signal
    if (esp_now_send(mac, (const uint8_t*)&f, HEADER_BYTES + f.len) != ESP_OK) return false;
    return xSemaphoreTake(tx_done, pdMS_TO_TICKS(100)) == pdTRUE && tx_ok;
}

static void set_rate(uint8_t rate) {
    static int current = -1;
    if (rate == current) return;
    esp_err_t err = esp_wifi_config_espnow_rate(WIFI_IF_STA, (wifi_phy_rate_t)rate);
    if (err == ESP_OK) current = rate;
    else Serial.printf("ERROR,set_rate,%u,%s\n", rate, esp_err_to_name(err));
}

static Frame make_frame(Type type, uint32_t seq, uint8_t rate) {
    Frame f = {};
    f.magic = MAGIC;
    f.type = type;
    f.seq = seq;
    f.rate = rate;
    f.total = 1;
    return f;
}

void setup() {
    Serial.begin(115200);
    delay(2000);
    rx_queue = xQueueCreate(32, sizeof(Packet));
    tx_done = xSemaphoreCreateBinary();
    WiFi.mode(WIFI_STA);
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));  // power saving adds large delays
    ESP_ERROR_CHECK(esp_wifi_set_channel(CHANNEL, WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_now_init());
    esp_now_register_recv_cb(on_recv);
    esp_now_register_send_cb(on_sent);
    add_peer(BROADCAST);
}

#if !ROLE_PINGER

void loop() {
    static uint32_t seq = 0, seen = 0;
    static Packet p;
    if (xQueueReceive(rx_queue, &p, portMAX_DELAY) != pdTRUE) return;
    const Frame& f = p.frame;
    if (f.type == HELLO) {
        add_peer(p.mac);
        Frame r = make_frame(HELLO_ACK, f.seq, f.rate);
        send_frame(p.mac, r);
    } else if (f.type == DATA && f.total <= 32 && f.frag < f.total) {
        if (f.seq != seq) { seq = f.seq; seen = 0; }
        seen |= 1u << f.frag;
        const uint32_t all = f.total == 32 ? UINT32_MAX : (1u << f.total) - 1;
        if (seen == all) {
            add_peer(p.mac);
            set_rate(f.rate);
            Frame r = make_frame(REPLY, f.seq, f.rate);
            r.len = 4;
            send_frame(p.mac, r);
            seen = 0;
        }
    }
}

#else

static const int TRIALS = 500;
static uint8_t peer_mac[6];
static bool found = false;
static uint32_t next_seq;
static uint32_t samples[TRIALS];

struct Rate { const char* name; wifi_phy_rate_t value; };
static const Rate RATES[] = {{"1M", WIFI_PHY_RATE_1M_L}, {"6M", WIFI_PHY_RATE_6M},
                             {"24M", WIFI_PHY_RATE_24M}, {"54M", WIFI_PHY_RATE_54M}};
static const size_t SIZES[] = {64, 256, 512, 1024, 2048};

static bool wait_for(Type type, uint32_t seq, uint32_t timeout_ms, Packet& p) {
    const int64_t end = esp_timer_get_time() + timeout_ms * 1000LL;
    int64_t left;
    while ((left = end - esp_timer_get_time()) > 0) {
        if (xQueueReceive(rx_queue, &p, pdMS_TO_TICKS(left / 1000 + 1)) == pdTRUE &&
            p.frame.type == type && p.frame.seq == seq) return true;
    }
    return false;
}

static void run_case(const Rate& rate, size_t bytes) {
    const uint8_t total = (bytes + FRAG_BYTES - 1) / FRAG_BYTES;
    int ok = 0, lost = 0, send_fail = 0;
    static Packet p;
    set_rate(rate.value);
    for (int t = 0; t < TRIALS; t++) {
        const uint32_t seq = ++next_seq;
        bool sent = true;
        const int64_t t0 = esp_timer_get_time();
        for (uint8_t i = 0; i < total && sent; i++) {
            Frame f = make_frame(DATA, seq, rate.value);
            f.frag = i;
            f.total = total;
            f.len = min(FRAG_BYTES, bytes - i * FRAG_BYTES);
            memset(f.payload, i, f.len);
            sent = send_frame(peer_mac, f);
        }
        if (!sent) send_fail++;
        // A reply can arrive even if the link-layer ACK for a fragment was lost.
        if (wait_for(REPLY, seq, sent ? 100 : 20, p)) samples[ok++] = esp_timer_get_time() - t0;
        else lost++;
        if (t % 50 == 49) delay(1);
    }
    std::sort(samples, samples + ok);
    Serial.printf("RESULT,%s,%u,%u,%d,%d,%d,%u,%u,%u,%u\n", rate.name, (unsigned)bytes, total,
                  TRIALS, lost, send_fail,
                  ok ? samples[ok / 2] : 0, ok ? samples[ok * 95 / 100] : 0,
                  ok ? samples[ok * 99 / 100] : 0, ok ? samples[ok - 1] : 0);
}

void loop() {
    static Packet p;
    if (!found) {
        Frame f = make_frame(HELLO, ++next_seq, WIFI_PHY_RATE_1M_L);
        send_frame(BROADCAST, f);
        if (wait_for(HELLO_ACK, f.seq, 500, p)) {
            memcpy(peer_mac, p.mac, 6);
            add_peer(peer_mac);
            found = true;
        } else {
            Serial.println("waiting for echo board...");
        }
        return;
    }
    Serial.println("\n=== linkbench ===");
    Serial.printf("INFO,pinger,%s\n", WiFi.macAddress().c_str());
    Serial.printf("INFO,echo,%02X:%02X:%02X:%02X:%02X:%02X\n", peer_mac[0], peer_mac[1],
                  peer_mac[2], peer_mac[3], peer_mac[4], peer_mac[5]);
    Serial.printf("INFO,channel,%u\n", CHANNEL);
    Serial.println("HEADER,rate,bytes,frags,trials,lost,send_fail,median_us,p95_us,p99_us,max_us");
    for (const Rate& rate : RATES)
        for (size_t bytes : SIZES) run_case(rate, bytes);
    Serial.println("=== done, repeating in 15 s ===");
    delay(15000);
}

#endif
