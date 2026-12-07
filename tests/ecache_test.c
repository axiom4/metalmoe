// Expert cache: logits must be bit-identical with and without it. Two GPU engines share the model: one wires every
// expert, one keeps them in a small cache (METALMOE_EXPERT_CACHE_GB, here 0.6 when not set: ~340 of 10240 experts, constant
// eviction). Prefill, plain decode and (with the MTP file) speculative decoding. With METALMOE_SHADOW the misses run on the
// shadow experts, so logits cannot match: it checks the prefill logits correlate and reports greedy tokens in common;
// METALMOE_SHADOW=self (the model's own experts as the shadow) must still be identical.
// usage: ecache_test model-00001.gguf text-file [mtp.gguf]
#include "metalmoe.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_PROMPT = 600, N_GEN = 32 };
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// prefill, then N_GEN plain greedy steps (logits of each into out), then N_GEN tokens of speculative decoding
static void run(metalmoe *m, const int32_t *toks, float *out, int32_t *spec, int nv, double *t_dec) {
    metalmoe_gpu_reset(m);
    float *lg = metalmoe_eval_gpu(m, toks, N_PROMPT);
    memcpy(out, lg, sizeof(float) * nv);
    double t0 = now();
    for (int i = 1; i <= N_GEN; i++) {
        lg = metalmoe_step_gpu(m, metalmoe_sample(lg, nv, 0, 0, 0, 1, 0, 0));
        memcpy(out + (size_t)i * nv, lg, sizeof(float) * nv);
    }
    *t_dec = (now() - t0) / N_GEN;
    if (!spec) return;
    metalmoe_gpu_reset(m);
    spec[0] = metalmoe_sample(metalmoe_eval_gpu(m, toks, N_PROMPT), nv, 0, 0, 0, 1, 0, 0);
    for (int g = 1; g < N_GEN;) {
        int32_t o[METALMOE_SPEC_MAX]; int k = metalmoe_spec_next(m, spec[g - 1], o);
        if (k < 0) { spec[0] = -1; return; }
        for (int i = 0; i < k && g < N_GEN; i++) spec[g++] = o[i];
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: ecache_test model-00001.gguf text-file [mtp.gguf]\n"); return 1; }
    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    static char text[1 << 20]; size_t len = fread(text, 1, sizeof text - 1, f); fclose(f);
    metalmoe *m = metalmoe_load(argv[1], 2048);
    if (!m || (argc > 3 && metalmoe_load_mtp(m, argv[3]))) return 1;
    const char *gb0 = getenv("METALMOE_EXPERT_CACHE_GB");
    char *gb = strdup(gb0 ? gb0 : "0.6");   // the cached engine's size; the full one is built without it
    unsetenv("METALMOE_EXPERT_CACHE_GB");
    if (metalmoe_gpu_init(m)) return 1;
    void *g_full = metalmoe_gpu_swap(m, NULL);   // keep it aside; the next init builds the cached engine
    setenv("METALMOE_EXPERT_CACHE_GB", gb, 1);
    if (metalmoe_gpu_init(m)) return 1;
    void *g_cache = metalmoe_gpu_swap(m, g_full);

    int32_t *toks = malloc(sizeof *toks * (len + 16));
    int n = tok_encode(metalmoe_tok(m), text, (int)len, toks, (int)len + 16, 1), nv = metalmoe_n_vocab(m);
    if (n < N_PROMPT) { fprintf(stderr, "text too short: %d tokens\n", n); return 1; }
    float *a = malloc(sizeof(float) * nv * (N_GEN + 1)), *b = malloc(sizeof(float) * nv * (N_GEN + 1));
    int32_t sa[N_GEN], sb[N_GEN], *ps = argc > 3 ? sa : NULL, *qs = argc > 3 ? sb : NULL;
    double ta, tb;
    run(m, toks, a, ps, nv, &ta);
    metalmoe_gpu_swap(m, g_cache);
    run(m, toks, b, qs, nv, &tb);
    uint64_t hits, loads, pre, pre_used; int slots;
    metalmoe_gpu_expert_cache_stats(m, &hits, &loads, &slots, &pre, &pre_used);
    int same = !memcmp(a, b, sizeof(float) * nv * (N_GEN + 1)), spec_same = !ps || !memcmp(sa, sb, sizeof sa);
    uint64_t sh = metalmoe_gpu_expert_shadowed(m);
    if (sh) {   // greedy runs diverge after the first different token: compare prefill logits, count the common prefix
        double sa2 = 0, sb2 = 0, sab = 0, ma = 0, mb = 0;
        for (int i = 0; i < nv; i++) { ma += a[i]; mb += b[i]; }
        ma /= nv; mb /= nv;
        for (int i = 0; i < nv; i++) { double x = a[i] - ma, y = b[i] - mb; sa2 += x * x; sb2 += y * y; sab += x * y; }
        double corr = sab / sqrt(sa2 * sb2);
        int common = 0;
        while (common < N_GEN && metalmoe_sample(a + (size_t)common * nv, nv, 0, 0, 0, 1, 0, 0) ==
                                 metalmoe_sample(b + (size_t)common * nv, nv, 0, 0, 0, 1, 0, 0)) common++;
        printf("shadow: %llu of %llu routings (%.1f%%) | prefill logits corr %.4f | %d/%d greedy tokens in common | decode %.1f vs %.1f ms/tok\n",
               (unsigned long long)sh, (unsigned long long)hits, 100.0 * sh / (hits ? hits : 1), corr, common, N_GEN, ta * 1e3, tb * 1e3);
        const char *self = getenv("METALMOE_SHADOW");
        int ok = strcmp(self, "self") ? corr > 0.9 && common > 0 : same;
        printf("logits %s\n", same ? "identical" : "differ");
        printf(ok ? "OK\n" : "MISMATCH\n");
        return !ok;
    }
    printf("cache %d slots: %llu routings, %llu loads (%.1f%%), %llu prefetched (%llu used) | decode %.1f vs %.1f ms/tok | logits %s | spec %s\n",
           slots, (unsigned long long)hits, (unsigned long long)loads, 100.0 * loads / (hits ? hits : 1),
           (unsigned long long)pre, (unsigned long long)pre_used, ta * 1e3, tb * 1e3,
           same ? "identical" : "DIFFER", ps ? (spec_same ? "identical" : "DIFFER") : "skipped");
    int ok = same && spec_same && slots > 0;
    printf(ok ? "OK\n" : "MISMATCH\n");
    return !ok;
}
