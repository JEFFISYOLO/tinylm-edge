// Memory benchmark for ESP32-S3: internal SRAM vs PSRAM vs memory-mapped flash.
// Plain C and SIMD int8 kernels, on one and two cores. Prints CSV lines over serial.
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_partition.h>
#include <esp_timer.h>

static const size_t SRAM_BYTES  = 32 * 1024;
static const size_t LARGE_BYTES = 4 * 1024 * 1024;  // far larger than the data cache
static const size_t ROW = 256;                      // weights per matrix row
static const int    RUNS = 5;

static int8_t sram_buf[SRAM_BYTES] __attribute__((aligned(16)));  // internal RAM
static int8_t x_vec[ROW] __attribute__((aligned(16)));
static volatile int32_t sink;  // stops the compiler removing the work

// Raw sequential read, 32 bits at a time.
static __attribute__((noinline)) int32_t read_words(const int8_t* data, size_t bytes) {
    const uint32_t* p = (const uint32_t*)data;
    uint32_t acc = 0;
    for (size_t i = 0; i < bytes / 4; i += 8) {
        acc += p[i] + p[i + 1] + p[i + 2] + p[i + 3];
        acc += p[i + 4] + p[i + 5] + p[i + 6] + p[i + 7];
    }
    return (int32_t)acc;
}

// int8 matrix-vector product: the core operation of quantised inference.
static __attribute__((noinline)) int32_t matvec(const int8_t* w, size_t bytes) {
    int32_t total = 0;
    for (size_t r = 0; r < bytes / ROW; r++) {
        const int8_t* row = w + r * ROW;
        int32_t acc = 0;
        for (size_t c = 0; c < ROW; c++) acc += (int32_t)row[c] * x_vec[c];
        total += acc;
    }
    return total;
}

// Dot product of ROW int8 values using the ESP32-S3 vector instructions.
// Both pointers must be 16-byte aligned. 32 values are processed per iteration,
// with loads ordered so a register is not used right after it is loaded.
static inline int32_t dot_simd(const int8_t* a, const int8_t* b) {
    int32_t result;
    const uint32_t iterations = ROW / 32;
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
}

static __attribute__((noinline)) int32_t matvec_simd(const int8_t* w, size_t bytes) {
    int32_t total = 0;
    for (size_t r = 0; r < bytes / ROW; r++) total += dot_simd(w + r * ROW, x_vec);
    return total;
}

// Checks the SIMD kernel against plain C, row by row. Returns mismatching rows.
static uint32_t verify_rows(const int8_t* w, size_t bytes) {
    uint32_t bad = 0;
    for (size_t r = 0; r < bytes / ROW; r++) {
        const int8_t* row = w + r * ROW;
        if (dot_simd(row, x_vec) != matvec(row, ROW)) bad++;
    }
    return bad;
}

// Random data over the full int8 range, plus the two extreme cases.
static void self_test() {
    uint32_t bad = 0, rows = 0;
    for (int trial = 0; trial < 20; trial++) {
        esp_fill_random(sram_buf, SRAM_BYTES);
        esp_fill_random(x_vec, ROW);
        bad += verify_rows(sram_buf, SRAM_BYTES);
        rows += SRAM_BYTES / ROW;
    }
    const int8_t extremes[] = {-128, 127};
    for (int8_t a : extremes) {
        for (int8_t b : extremes) {
            memset(sram_buf, a, ROW);
            memset(x_vec, b, ROW);
            bad += verify_rows(sram_buf, ROW);
            rows++;
        }
    }
    Serial.printf("CHECK,random_and_extreme,rows,%u,mismatches,%u\n", (unsigned)rows, (unsigned)bad);
}

typedef int32_t (*kernel_t)(const int8_t*, size_t);

// Second worker, pinned to the core that does not run loop().
struct Job { kernel_t fn; const int8_t* buf; size_t bytes; size_t passes; };
static Job job;
static SemaphoreHandle_t job_start, job_done;

static void worker(void*) {
    for (;;) {
        xSemaphoreTake(job_start, portMAX_DELAY);
        for (size_t i = 0; i < job.passes; i++) sink = job.fn(job.buf, job.bytes);
        xSemaphoreGive(job_done);
    }
}

// Processes LARGE_BYTES in total, repeating the buffer if it is smaller.
// With two cores, each core takes one half of the buffer.
static void bench(const char* memory, const char* test, kernel_t fn,
                  const int8_t* buf, size_t bytes, int cores) {
    const size_t passes = LARGE_BYTES / bytes;
    const size_t share = bytes / cores;
    int64_t best = INT64_MAX, worst = 0;
    for (int run = 0; run < RUNS; run++) {
        job = {fn, buf + share, share, passes};
        int64_t t0 = esp_timer_get_time();
        if (cores == 2) xSemaphoreGive(job_start);
        for (size_t i = 0; i < passes; i++) sink = fn(buf, share);
        if (cores == 2) xSemaphoreTake(job_done, portMAX_DELAY);
        int64_t dt = esp_timer_get_time() - t0;
        if (dt < best) best = dt;
        if (dt > worst) worst = dt;
        delay(10);  // let the watchdog and USB serial run
    }
    // bytes per microsecond == MB/s (1 MB = 10^6 bytes)
    const double total = (double)(passes * bytes);
    Serial.printf("RESULT,%s,%s,%d,%.2f,%.2f\n", memory, test, cores, total / worst, total / best);
}

static void bench_all(const char* memory, const int8_t* buf, size_t bytes) {
    bench(memory, "read32", read_words, buf, bytes, 1);
    for (int cores = 1; cores <= 2; cores++) {
        bench(memory, "int8_matvec_c", matvec, buf, bytes, cores);
        bench(memory, "int8_matvec_simd", matvec_simd, buf, bytes, cores);
    }
    Serial.printf("CHECK,%s,rows,%u,mismatches,%u\n", memory, (unsigned)(bytes / ROW),
                  (unsigned)verify_rows(buf, bytes));
}

void setup() {
    Serial.begin(115200);
    delay(3000);
    job_start = xSemaphoreCreateBinary();
    job_done = xSemaphoreCreateBinary();
    xTaskCreatePinnedToCore(worker, "worker", 4096, nullptr, 1, nullptr, 1 - xPortGetCoreID());
}

void loop() {
    Serial.println("\n=== membench ===");
    Serial.printf("INFO,cpu_mhz,%u\n", (unsigned)getCpuFrequencyMhz());
    Serial.printf("INFO,flash_bytes,%u\n", (unsigned)ESP.getFlashChipSize());
    Serial.printf("INFO,flash_hz,%u\n", (unsigned)ESP.getFlashChipSpeed());
    Serial.printf("INFO,psram_bytes,%u\n", (unsigned)ESP.getPsramSize());
    Serial.printf("INFO,psram_free_bytes,%u\n", (unsigned)ESP.getFreePsram());
    Serial.printf("INFO,sram_free_bytes,%u\n", (unsigned)ESP.getFreeHeap());

    self_test();
    for (size_t i = 0; i < ROW; i++) x_vec[i] = (int8_t)(i % 15) - 7;
    for (size_t i = 0; i < SRAM_BYTES; i++) sram_buf[i] = (int8_t)(i * 31);

    Serial.println("HEADER,memory,test,cores,min_MBps,max_MBps");
    bench_all("sram", sram_buf, SRAM_BYTES);

    int8_t* psram = (int8_t*)heap_caps_aligned_alloc(16, LARGE_BYTES, MALLOC_CAP_SPIRAM);
    if (psram) {
        for (size_t i = 0; i < LARGE_BYTES; i++) psram[i] = (int8_t)(i * 31);
        bench_all("psram", psram, LARGE_BYTES);
        heap_caps_free(psram);
    } else {
        Serial.println("ERROR,psram allocation failed");
    }

    // Flash contents do not affect read speed, so the partition needs no data.
    const esp_partition_t* part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "model");
    const void* mapped = nullptr;
    spi_flash_mmap_handle_t handle;
    if (part && esp_partition_mmap(part, 0, LARGE_BYTES, SPI_FLASH_MMAP_DATA,
                                   &mapped, &handle) == ESP_OK) {
        bench_all("flash", (const int8_t*)mapped, LARGE_BYTES);
        spi_flash_munmap(handle);
    } else {
        Serial.println("ERROR,flash mapping failed");
    }

    Serial.println("=== done, repeating in 15 s ===");
    delay(15000);
}
