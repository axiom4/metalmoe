#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// Every read checks the end of the file: a model file is input like any other. A read past it sets bad and
// returns zeros, so the parse finishes and gguf_open fails.
typedef struct { const uint8_t *p, *end; int bad; } cur;
static int take(cur *c, uint64_t n) {
    if (c->bad || n > (uint64_t)(c->end - c->p)) { c->bad = 1; return 0; }
    return 1;
}
static uint32_t r32(cur *c) { uint32_t v = 0; if (take(c, 4)) { memcpy(&v, c->p, 4); c->p += 4; } return v; }
static uint64_t r64(cur *c) { uint64_t v = 0; if (take(c, 8)) { memcpy(&v, c->p, 8); c->p += 8; } return v; }
static gstr rstr(cur *c) {
    gstr s = { r64(c), (const char *)c->p };
    if (take(c, s.n)) c->p += s.n; else s.n = 0;
    return s;
}

static const int SCALAR_SZ[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
static int scalar(int t) { return t >= 0 && t <= GT_F64 && t != GT_STR && t != GT_ARR; }

static void skip_val(cur *c, int t) {
    if (t == GT_STR) { rstr(c); return; }
    if (t == GT_ARR) {
        int et = r32(c); uint64_t n = r64(c);
        if (et == GT_STR) for (uint64_t i = 0; i < n && !c->bad; i++) rstr(c);
        else if (!scalar(et) || n > (uint64_t)(c->end - c->p) / SCALAR_SZ[et]) c->bad = 1;   // no nested arrays
        else c->p += n * SCALAR_SZ[et];
        return;
    }
    if (!scalar(t)) { c->bad = 1; return; }
    if (take(c, SCALAR_SZ[t])) c->p += SCALAR_SZ[t];
}

// block size (elements) and bytes per block for the types we meet
static void type_geom(uint32_t t, int *blk, int *bytes) {
    switch (t) {
    case 0: *blk = 1; *bytes = 4; break;     case 1: *blk = 1; *bytes = 2; break;
    case 30: *blk = 1; *bytes = 2; break;
    case 2: *blk = 32; *bytes = 18; break;   case 8: *blk = 32; *bytes = 34; break;
    case 12: *blk = 256; *bytes = 144; break; case 13: *blk = 256; *bytes = 176; break;
    case 14: *blk = 256; *bytes = 210; break; case 10: *blk = 256; *bytes = 84; break;
    case 11: *blk = 256; *bytes = 110; break; case 20: *blk = 32; *bytes = 18; break;
    case 39: *blk = 32; *bytes = 17; break;  case 40: *blk = 64; *bytes = 36; break;
    default: *blk = 1; *bytes = 0;
    }
}

static int parse(gguf *g, int fd);

int gguf_open(gguf *g, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    int r = parse(g, fd);
    if (r) close(fd); else g->fd = fd;
    return r;
}

int gguf_open_all(gguf *g, int max, const char *path) {
    if (gguf_open(&g[0], path)) { fprintf(stderr, "cannot open %s\n", path); return 0; }
    const gkv *sc = gguf_find(&g[0], "split.count");
    if (!sc || sc->v.u <= 1) return 1;
    const char *p = strstr(path, "-00001-of-");
    if (!p) { fprintf(stderr, "split model: pass the -00001-of- shard\n"); return 0; }
    if (sc->v.u > (uint64_t)max) { fprintf(stderr, "split model: more than %d files\n", max); return 0; }
    for (int i = 2; i <= (int)sc->v.u; i++) {   // ...-00001-of-0000N.gguf -> its siblings
        char sp[1024]; snprintf(sp, sizeof sp, "%.*s-%05d%s", (int)(p - path), path, i, p + 6);
        if (gguf_open(&g[i - 1], sp)) { fprintf(stderr, "cannot open %s\n", sp); return 0; }
    }
    return (int)sc->v.u;
}

static int parse(gguf *g, int fd) {
    struct stat st;
    if (fstat(fd, &st) || st.st_size < 24) return -2;
    g->size = st.st_size;
    g->map = mmap(NULL, g->size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (g->map == MAP_FAILED || memcmp(g->map, "GGUF", 4)) return -2;
    cur c = { g->map + 4, g->map + g->size, 0 };
    uint32_t ver = r32(&c);
    if (ver != 3) return -3;
    g->n_tensors = r64(&c); g->n_kv = r64(&c);
    // every kv takes at least 12 bytes and every tensor info 24: larger counts cannot fit the file
    if (g->n_kv > g->size / 12 || g->n_tensors > g->size / 24) return -4;
    g->kv = calloc(g->n_kv + 1, sizeof *g->kv);
    g->t = calloc(g->n_tensors + 1, sizeof *g->t);
    if (!g->kv || !g->t) return -4;
    for (uint64_t i = 0; i < g->n_kv && !c.bad; i++) {
        gkv *k = &g->kv[i];
        k->key = rstr(&c); k->type = r32(&c);
        const uint8_t *start = c.p;
        skip_val(&c, k->type);   // bounds and type checks first, then the value from start
        if (c.bad) break;
        cur d = { start, c.p, 0 };
        switch (k->type) {
        case GT_U8: case GT_BOOL: k->v.u = *d.p; break;
        case GT_I8: k->v.i = (int8_t)*d.p; break;
        case GT_U16: { uint16_t x; memcpy(&x, d.p, 2); k->v.u = x; break; }
        case GT_I16: { int16_t x; memcpy(&x, d.p, 2); k->v.i = x; break; }
        case GT_U32: k->v.u = r32(&d); break;
        case GT_I32: k->v.i = (int32_t)r32(&d); break;
        case GT_F32: { float x; memcpy(&x, d.p, 4); k->v.f = x; break; }
        case GT_U64: k->v.u = r64(&d); break;
        case GT_I64: k->v.i = (int64_t)r64(&d); break;
        case GT_F64: { double x; memcpy(&x, d.p, 8); k->v.f = x; break; }
        case GT_STR: k->v.s = rstr(&d); break;
        case GT_ARR: k->v.a.et = r32(&d); k->v.a.n = r64(&d); k->v.a.p = d.p; break;
        }
    }
    uint64_t align = 32;
    const gkv *a = gguf_find(g, "general.alignment");
    if (a) align = a->v.u;
    if (c.bad || !align || (align & (align - 1)) || align > 65536) return -4;
    for (uint64_t i = 0; i < g->n_tensors && !c.bad; i++) {
        gtensor *t = &g->t[i];
        gstr n = rstr(&c);
        snprintf(t->name, sizeof t->name, "%.*s", (int)n.n, n.s);
        t->ndim = r32(&c);
        if (t->ndim > 4) return -4;
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < t->ndim; d++) t->ne[d] = r64(&c);
        t->type = r32(&c);
        t->off = r64(&c);
    }
    if (c.bad) return -4;
    uint64_t base = ((uint64_t)(c.p - g->map) + align - 1) / align * align;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gtensor *t = &g->t[i];
        // the element count must not overflow, and the data must lie inside the file
        uint64_t ne = 1;
        for (int d = 0; d < 4; d++) {
            if (t->ne[d] == 0 || ne > UINT64_MAX / t->ne[d]) return -5;
            ne *= t->ne[d];
        }
        if (ne > (uint64_t)1 << 40) return -5;
        int blk, by; type_geom(t->type, &blk, &by);
        if (!by || t->ne[0] % blk) return -5;   // unknown type, or rows that are not whole blocks
        uint64_t nb = gguf_tensor_nbytes(t);
        if (t->off > g->size || base > g->size - t->off || nb > g->size - base - t->off) return -5;
        t->off += base;
        t->data = g->map + t->off;
    }
    return 0;
}

const gkv *gguf_find(const gguf *g, const char *key) {
    size_t n = strlen(key);
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (g->kv[i].key.n == n && !memcmp(g->kv[i].key.s, key, n)) return &g->kv[i];
    return NULL;
}

const gtensor *gguf_tensor(const gguf *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++) if (!strcmp(g->t[i].name, name)) return &g->t[i];
    return NULL;
}

uint64_t gguf_tensor_nbytes(const gtensor *t) {
    int blk, by; type_geom(t->type, &blk, &by);
    uint64_t n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    return n / blk * by;
}

const char *gguf_type_name(uint32_t t) {
    switch (t) {
    case 0: return "f32"; case 1: return "f16"; case 2: return "q4_0"; case 8: return "q8_0";
    case 10: return "q2_K"; case 11: return "q3_K"; case 12: return "q4_K"; case 13: return "q5_K"; case 14: return "q6_K";
    case 20: return "iq4_nl"; case 30: return "bf16"; case 39: return "mxfp4"; case 40: return "nvfp4"; default: return "?";
    }
}
