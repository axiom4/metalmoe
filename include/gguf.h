// GGUF v3 reader: mmap file, parse KVs and tensor infos. No dependencies.
#pragma once
#include <stdint.h>
#include <stddef.h>

enum { GT_U8, GT_I8, GT_U16, GT_I16, GT_U32, GT_I32, GT_F32, GT_BOOL, GT_STR, GT_ARR, GT_U64, GT_I64, GT_F64 };

typedef struct { uint64_t n; const char *s; } gstr;      // not NUL-terminated, points into mmap

typedef struct {
    gstr key; int type;
    union { uint64_t u; int64_t i; double f; gstr s; struct { int et; uint64_t n; const uint8_t *p; } a; } v;
} gkv;

typedef struct {
    char name[96];
    uint32_t ndim; uint64_t ne[4];
    uint32_t type;          // ggml type id (0=F32 1=F16 2=Q4_0 8=Q8_0 12=Q4_K 13=Q5_K 14=Q6_K 20=IQ4_NL 30=BF16 ...)
    uint64_t off;           // absolute offset inside the mmap
    const uint8_t *data;
} gtensor;

typedef struct {
    uint8_t *map; size_t size;
    int fd;                 // kept open after a successful gguf_open (pread of expert-cache misses)
    uint64_t n_kv, n_tensors;
    gkv *kv; gtensor *t;
} gguf;

int gguf_open(gguf *g, const char *path);
// the file at path into g[0] and, for a split model (path is its ...-00001-of-0000N.gguf), the others after it; returns
// how many, 0 on error (printed)
int gguf_open_all(gguf *g, int max, const char *path);
const gkv *gguf_find(const gguf *g, const char *key);
const gtensor *gguf_tensor(const gguf *g, const char *name);
uint64_t gguf_tensor_nbytes(const gtensor *t);
const char *gguf_type_name(uint32_t t);
