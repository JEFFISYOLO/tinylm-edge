// Runs the int8 engine on one ESP32-S3, with weights either memory-mapped from
// flash or copied to PSRAM, on one or two cores. Results go to serial.
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_partition.h>
#include <esp_timer.h>

#include "prompts.h"
#include "tinylm.h"

// ---- two-core row splitting -------------------------------------------------
static const int PARALLEL_MIN_WEIGHTS = 8192;  // smaller matrices stay on one core
static tinylm::RowFn job_fn;
static void* job_ctx;
static int job_first, job_last;
static TaskHandle_t main_task, worker_task;

static void worker(void*) {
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
    xTaskNotifyGive(worker_task);
    fn(ctx, 0, rows / 2);
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
}

// ---- model ------------------------------------------------------------------
static void* psram_alloc(size_t bytes) {
    return heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM);
}
// Working vectors go to fast internal RAM when small; large buffers to PSRAM.
static void* engine_alloc(size_t bytes) {
    if (bytes <= 8192) {
        void* p = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (p) return p;
    }
    return psram_alloc(bytes);
}

static void release(void* p) { heap_caps_free(p); }
static size_t unused() { return 0; }
static const tinylm::Pool POOL = {psram_alloc, release, unused};

static const uint8_t* flash_model;
static size_t model_bytes;
static uint8_t* psram_model;
static tinylm::Engine engines[2][2];  // [flash, psram][one core, two cores]

static void fail(const char* why) {
    for (;;) {
        Serial.printf("ERROR,%s\n", why);
        delay(3000);
    }
}

void setup() {
    Serial.begin(115200);
    delay(3000);
    main_task = xTaskGetCurrentTaskHandle();
    xTaskCreatePinnedToCore(worker, "worker", 4096, nullptr, 1, &worker_task, 1 - xPortGetCoreID());

    const esp_partition_t* part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "model");
    const void* mapped = nullptr;
    spi_flash_mmap_handle_t handle;
    // python/flash.py stores the model length in the last 4 bytes of the partition
    uint32_t length = 0;
    if (!part || esp_partition_read(part, part->size - 4, &length, 4) != ESP_OK ||
        length == 0 || length > part->size - 4) fail("no model in flash");
    if (esp_partition_mmap(part, 0, length, SPI_FLASH_MMAP_DATA, &mapped, &handle) != ESP_OK)
        fail("cannot map model");
    flash_model = (const uint8_t*)mapped;
    model_bytes = length;
    psram_model = (uint8_t*)psram_alloc(model_bytes);
    if (!psram_model) fail("model does not fit in PSRAM");
    memcpy(psram_model, flash_model, model_bytes);

    for (int m = 0; m < 2; m++)
        for (int c = 0; c < 2; c++)
            if (!engines[m][c].load(m ? psram_model : flash_model, model_bytes, engine_alloc,
                                    c ? parallel_for : nullptr))
                fail("engine load failed");
    for (int m = 0; m < 2; m++)
        for (int c = 0; c < 2; c++) {
            const tinylm::Config& k = engines[m][c].config();
            if (!engines[m][c].configure(POOL, 0, k.layers, 0, k.vocab, false))
                fail("engine configure failed");
        }
}

static void run_case(tinylm::Engine& engine, const char* memory, int cores, int p,
                     int64_t& total_us, int& total_tokens) {
    static int top[512];
    static float best[512];
    const int n = CASE_LEN[p], vocab = engine.config().vocab;
    for (int pos = 0; pos < n; pos++) {
        const int64_t t0 = esp_timer_get_time();
        const float* logits = engine.forward(CASE_TOKENS[p][pos], pos);
        int t = 0;
        for (int i = 1; i < vocab; i++) if (logits[i] > logits[t]) t = i;
        total_us += esp_timer_get_time() - t0;
        top[pos] = t;
        best[pos] = logits[t];
        if (pos % 32 == 31) delay(1);  // feeds the watchdog; not timed
    }
    total_tokens += n;
    Serial.printf("TOP,%s,%d,%d,", memory, cores, p);
    for (int i = 0; i < n; i++) Serial.printf("%d ", top[i]);
    Serial.printf("\nLOGITS,%s,%d,%d,", memory, cores, p);
    for (int i = 0; i < n; i++) Serial.printf("%.5f ", best[i]);
    Serial.println();
}

// Free-running greedy generation, printed as text.
static void demo(tinylm::Engine& engine) {
    Serial.print("TEXT,");
    int token = tinylm::BOS;
    for (int pos = 0; pos < STEPS_DEMO; pos++) {
        const float* logits = engine.forward(token, pos);
        int t = 0;
        for (int i = 1; i < engine.config().vocab; i++) if (logits[i] > logits[t]) t = i;
        if (t == tinylm::BOS) break;
        int length;
        const char* text = engine.piece(t, &length);
        for (int i = 0; i < length; i++) Serial.print(text[i] == '\n' ? ' ' : text[i]);
        token = t;
        if (pos % 32 == 31) delay(1);
    }
    Serial.println();
}

void loop() {
    const tinylm::Config& c = engines[0][0].config();
    Serial.println("\n=== engine ===");
    Serial.printf("INFO,model_bytes,%u\n", (unsigned)model_bytes);
    Serial.printf("INFO,config,dim=%d layers=%d vocab=%d seq=%d\n", c.dim, c.layers, c.vocab, c.seq);
    Serial.printf("INFO,free_psram,%u\n", (unsigned)ESP.getFreePsram());
    Serial.printf("INFO,free_sram,%u\n", (unsigned)ESP.getFreeHeap());
    demo(engines[1][1]);
    for (int m = 0; m < 2; m++) {
        for (int cores = 1; cores <= 2; cores++) {
            const char* memory = m ? "psram" : "flash";
            int64_t us = 0;
            int tokens = 0;
            for (int p = 0; p < CASE_COUNT; p++)
                run_case(engines[m][cores - 1], memory, cores, p, us, tokens);
            Serial.printf("SPEED,%s,%d,tokens=%d,tokens_per_s=%.2f\n", memory, cores, tokens,
                          tokens * 1e6 / us);
        }
    }
    Serial.println("=== done, repeating in 15 s ===");
    delay(15000);
}
