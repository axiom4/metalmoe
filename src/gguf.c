#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { const uint8_t *p; } cur;
static uint32_t r32(cur *c) { uint32_t v; memcpy(&v, c->p, 4); c->p += 4; return v; }
static uint64_t r64(cur *c) { uint64_t v; memcpy(&v, c->p, 8); c->p += 8; return v; }
static gstr rstr(cur *c) { gstr s; s.n = r64(c); s.s = (const char *)c->p; c->p += s.n; return s; }

static const int SCALAR_SZ[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};

static void skip_val(cur *c, int t) {
    if (t == GT_STR) { rstr(c); return; }
    if (t == GT_ARR) {
        int et = r32(c); uint64_t n = r64(c);
        if (et == GT_STR) for (uint64_t i = 0; i < n; i++) rstr(c);
        else c->p += n * SCALAR_SZ[et];
        return;
    }
    c->p += SCALAR_SZ[t];
}

int gguf_open(gguf *g, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st; fstat(fd, &st);
    g->size = st.st_size;
    g->map = mmap(NULL, g->size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (g->map == MAP_FAILED || memcmp(g->map, "GGUF", 4)) return -2;
    cur c = { g->map + 4 };
    uint32_t ver = r32(&c);
    if (ver != 3) return -3;
    g->n_tensors = r64(&c); g->n_kv = r64(&c);
    g->kv = calloc(g->n_kv, sizeof *g->kv);
    for (uint64_t i = 0; i < g->n_kv; i++) {
        gkv *k = &g->kv[i];
        k->key = rstr(&c); k->type = r32(&c);
        switch (k->type) {
        case GT_U8: k->v.u = *c.p++; break;
        case GT_I8: k->v.i = (int8_t)*c.p++; break;
        case GT_BOOL: k->v.u = *c.p++; break;
        case GT_U16: { uint16_t x; memcpy(&x, c.p, 2); c.p += 2; k->v.u = x; break; }
        case GT_I16: { int16_t x; memcpy(&x, c.p, 2); c.p += 2; k->v.i = x; break; }
        case GT_U32: k->v.u = r32(&c); break;
        case GT_I32: k->v.i = (int32_t)r32(&c); break;
        case GT_F32: { float x; memcpy(&x, c.p, 4); c.p += 4; k->v.f = x; break; }
        case GT_U64: k->v.u = r64(&c); break;
        case GT_I64: k->v.i = (int64_t)r64(&c); break;
        case GT_F64: { double x; memcpy(&x, c.p, 8); c.p += 8; k->v.f = x; break; }
        case GT_STR: k->v.s = rstr(&c); break;
        case GT_ARR: {
            const uint8_t *start = c.p;
            skip_val(&c, GT_ARR);
            cur d = { start };
            k->v.a.et = r32(&d); k->v.a.n = r64(&d); k->v.a.p = d.p;
            break;
        }
        default: return -4;
        }
    }
    uint64_t align = 32;
    const gkv *a = gguf_find(g, "general.alignment");
    if (a) align = a->v.u;
    g->t = calloc(g->n_tensors, sizeof *g->t);
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gtensor *t = &g->t[i];
        gstr n = rstr(&c);
        snprintf(t->name, sizeof t->name, "%.*s", (int)n.n, n.s);
        t->ndim = r32(&c);
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < t->ndim; d++) t->ne[d] = r64(&c);
        t->type = r32(&c);
        t->off = r64(&c);
    }
    uint64_t base = ((uint64_t)(c.p - g->map) + align - 1) / align * align;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        g->t[i].off += base;
        g->t[i].data = g->map + g->t[i].off;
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

// block size (elements) and bytes per block for the types we meet
static void type_geom(uint32_t t, int *blk, int *bytes) {
    switch (t) {
    case 0: *blk = 1; *bytes = 4; break;     case 1: *blk = 1; *bytes = 2; break;
    case 30: *blk = 1; *bytes = 2; break;
    case 2: *blk = 32; *bytes = 18; break;   case 8: *blk = 32; *bytes = 34; break;
    case 12: *blk = 256; *bytes = 144; break; case 13: *blk = 256; *bytes = 176; break;
    case 14: *blk = 256; *bytes = 210; break; case 10: *blk = 256; *bytes = 84; break;
    case 20: *blk = 32; *bytes = 18; break;
    default: *blk = 1; *bytes = 0;
    }
}

uint64_t gguf_tensor_nbytes(const gtensor *t) {
    int blk, by; type_geom(t->type, &blk, &by);
    uint64_t n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    return n / blk * by;
}

const char *gguf_type_name(uint32_t t) {
    switch (t) {
    case 0: return "f32"; case 1: return "f16"; case 2: return "q4_0"; case 8: return "q8_0";
    case 10: return "q2_K"; case 12: return "q4_K"; case 13: return "q5_K"; case 14: return "q6_K";
    case 20: return "iq4_nl"; case 30: return "bf16"; default: return "?";
    }
}
