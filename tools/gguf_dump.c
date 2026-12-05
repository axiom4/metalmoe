// usage: gguf_dump file.gguf [tensors]   -> prints KVs (arrays abbreviated), optionally all tensors
#include "gguf.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    gguf g;
    int r = gguf_open(&g, argv[1]);
    if (r) { fprintf(stderr, "open err %d\n", r); return 1; }
    for (uint64_t i = 0; i < g.n_kv; i++) {
        gkv *k = &g.kv[i];
        printf("%.*s = ", (int)k->key.n, k->key.s);
        switch (k->type) {
        case GT_STR: printf("\"%.*s\"", (int)(k->v.s.n > 200 ? 200 : k->v.s.n), k->v.s.s); break;
        case GT_ARR:
            printf("[arr type=%d n=%llu]", k->v.a.et, (unsigned long long)k->v.a.n);
            if (k->v.a.n <= 64 && k->v.a.et != GT_STR) {   // print small numeric arrays
                for (uint64_t j = 0; j < k->v.a.n; j++) {
                    const uint8_t *p = k->v.a.p;
                    switch (k->v.a.et) {
                    case GT_U8: case GT_BOOL: printf(" %u", p[j]); break;
                    case GT_I32: printf(" %d", ((const int32_t *)p)[j]); break;
                    case GT_U32: printf(" %u", ((const uint32_t *)p)[j]); break;
                    case GT_U64: printf(" %llu", (unsigned long long)((const uint64_t *)p)[j]); break;
                    case GT_F32: printf(" %g", ((const float *)p)[j]); break;
                    }
                }
            }
            break;
        case GT_F32: case GT_F64: printf("%g", k->v.f); break;
        case GT_I8: case GT_I16: case GT_I32: case GT_I64: printf("%lld", (long long)k->v.i); break;
        default: printf("%llu", (unsigned long long)k->v.u);
        }
        printf("\n");
    }
    printf("tensors: %llu\n", (unsigned long long)g.n_tensors);
    if (argc > 2) for (uint64_t i = 0; i < g.n_tensors; i++) {
        gtensor *t = &g.t[i];
        printf("%-48s %-7s [%llu,%llu,%llu,%llu] %llu B\n", t->name, gguf_type_name(t->type),
               (unsigned long long)t->ne[0], (unsigned long long)t->ne[1], (unsigned long long)t->ne[2],
               (unsigned long long)t->ne[3], (unsigned long long)gguf_tensor_nbytes(t));
    }
    return 0;
}
