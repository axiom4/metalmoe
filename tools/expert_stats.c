// Expert usage: prefill a text on the GPU, count tokens per (layer, expert), report how concentrated routing is and
// how much of the expert weights sit in RAM (mincore over the mmap).
// usage: expert_stats model-00001.gguf text-file [max_tokens]
#include "metalmoe.h"
#include "metalmoe_internal.h"
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int desc(const void *a, const void *b) { uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b; return (x < y) - (x > y); }

// resident bytes of [p, p + n)
static size_t resident(const void *p, size_t n) {
    size_t pg = getpagesize(), lo = (size_t)p & ~(pg - 1), np = ((size_t)p + n - lo + pg - 1) / pg, r = 0;
    char *v = malloc(np);
    if (!v || mincore((void *)lo, np * pg, v)) { free(v); return 0; }
    for (size_t i = 0; i < np; i++) r += v[i] & 1;
    free(v);
    return r * pg;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: expert_stats model-00001.gguf text-file [max_tokens]\n"); return 1; }
    int maxt = argc > 3 ? atoi(argv[3]) : 8000;
    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    char *text = malloc(len + 1);
    if (fread(text, 1, len, f) != (size_t)len) return 1;
    fclose(f);
    metalmoe *m = metalmoe_load(argv[1], maxt + 16);
    if (!m || metalmoe_gpu_init(m)) return 1;
    int32_t *toks = malloc(sizeof *toks * (len + 16));
    int n = tok_encode(metalmoe_tok(m), text, (int)len, toks, (int)len + 16, 1);
    if (n > maxt) n = maxt;
    if (!metalmoe_eval_gpu(m, toks, n)) return 1;

    int L = m->n_layer, NE = m->n_expert, K = m->n_expert_used;
    uint32_t *cnt = metalmoe_gpu_expert_counts(m), row[256];
    size_t eb = 0, er = 0, ebytes = 0;   // expert bytes, resident, one expert's bytes (all three matrices)
    int dead = 0, c90 = 0, c99 = 0;
    printf("%d tokens, %d routings per layer\nlayer  used  for90%%  for99%%  max/mean  resident\n", n, n * K);
    for (int il = 0; il < L; il++) {
        layer *l = &m->L[il];
        size_t gu = row_bytes(l->gate_exps.type, m->n_embd) * m->n_ff_exp, d = row_bytes(l->down_exps.type, m->n_ff_exp) * m->n_embd;
        size_t lb = (2 * gu + d) * NE, lr = resident(l->gate_exps.d, gu * NE) + resident(l->up_exps.d, gu * NE) + resident(l->down_exps.d, d * NE);
        eb += lb; er += lr; ebytes = 2 * gu + d;
        memcpy(row, cnt + (size_t)il * NE, NE * 4);
        qsort(row, NE, 4, desc);
        int used = 0, a90 = 0, a99 = 0; uint64_t s = 0, tot = (uint64_t)n * K;
        for (int e = 0; e < NE; e++) {
            used += row[e] > 0; s += row[e];
            if (!a90 && s * 10 >= tot * 9) a90 = e + 1;
            if (!a99 && s * 100 >= tot * 99) a99 = e + 1;
        }
        dead += NE - used; c90 += a90; c99 += a99;
        printf("%5d  %4d  %6d  %6d  %8.1f  %5.1f%%\n", il, used, a90, a99, row[0] / ((double)tot / NE), 100.0 * lr / lb);
    }
    printf("experts never used: %d of %d (%.1f%%)\n", dead, L * NE, 100.0 * dead / (L * NE));
    printf("experts for 90%% / 99%% of routings: %d / %d of %d -> %.1f / %.1f GB of %.1f GB\n", c90, c99, L * NE,
           c90 * ebytes / 1e9, c99 * ebytes / 1e9, eb / 1e9);
    printf("expert weights resident now: %.1f GB of %.1f GB\n", er / 1e9, eb / 1e9);
    return 0;
}
