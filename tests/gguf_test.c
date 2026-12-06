// GGUF parser on hostile input: a small valid file must open; every truncation and each corrupted field must fail
// cleanly (no crash, no read outside the file). No model needed.
// usage: gguf_test
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint8_t buf[4096]; static size_t len;
static void put(const void *p, size_t n) { memcpy(buf + len, p, n); len += n; }
static void u32(uint32_t v) { put(&v, 4); }
static void u64(uint64_t v) { put(&v, 8); }
static void str(const char *s) { u64(strlen(s)); put(s, strlen(s)); }

// offsets of the fields the corruptions overwrite
static size_t at_nkv, at_strlen, at_type, at_arr_et, at_align, at_ndim, at_ttype, at_ne0, at_off;

static void build(void) {
    len = 0;
    put("GGUF", 4); u32(3);
    u64(1);                                     // n_tensors
    at_nkv = len; u64(3);                       // n_kv
    at_strlen = len; str("general.name"); at_type = len; u32(8); str("tiny");
    str("tokens"); u32(9); at_arr_et = len; u32(5); u64(2); u32(7); u32(9);   // i32 array [7, 9]
    str("general.alignment"); u32(4); at_align = len; u32(32);
    str("w"); at_ndim = len; u32(2); at_ne0 = len; u64(32); u64(2); at_ttype = len; u32(8); at_off = len; u64(0);   // q8_0 [32, 2]
    while (len % 32) buf[len++] = 0;
    memset(buf + len, 1, 68); len += 68;        // two q8_0 rows of one block
}

static int open_bytes(const uint8_t *p, size_t n) {
    char path[] = "/tmp/gguf_test_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0 || write(fd, p, n) != (ssize_t)n) { perror("tmp"); exit(1); }
    close(fd);
    gguf g = {0};
    int r = gguf_open(&g, path);
    unlink(path);
    return r;
}

int main(void) {
    int fails = 0;
    build();
    if (open_bytes(buf, len)) { printf("valid file rejected\n"); fails++; }
    for (size_t n = 0; n < len; n++)            // every truncation: the tensor data no longer fits, or a field is cut
        if (!open_bytes(buf, n)) { printf("truncated to %zu bytes: accepted\n", n); fails++; }
    struct { const char *what; size_t *at; uint64_t v; int w; } bad[] = {
        { "n_kv huge", &at_nkv, 1ULL << 60, 8 },
        { "string length past the end", &at_strlen, 1ULL << 40, 8 },
        { "unknown kv type", &at_type, 99, 4 },
        { "nested array", &at_arr_et, 9, 4 },
        { "array element type out of range", &at_arr_et, 77, 4 },
        { "alignment 0", &at_align, 0, 4 },
        { "alignment not a power of two", &at_align, 48, 4 },
        { "ndim 5", &at_ndim, 5, 4 },
        { "unknown tensor type", &at_ttype, 250, 4 },
        { "row not whole blocks", &at_ne0, 33, 8 },
        { "tensor offset past the end", &at_off, 1ULL << 40, 8 },
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        build();
        memcpy(buf + *bad[i].at, &bad[i].v, bad[i].w);
        if (!open_bytes(buf, len)) { printf("%s: accepted\n", bad[i].what); fails++; }
    }
    printf("%s (%d failures)\n", fails ? "FAIL" : "all passed", fails);
    return fails != 0;
}
