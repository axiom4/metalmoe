// CPU QSA indexer vs GPU: with indexer top_k lowered to 8 (2 pools of 4), pool selection runs from position ~11.
// Per position, the CPU logits must match the GPU ones (maxdiff < 0.01, against ~2 for the GPU without selection);
// once a router near tie sends the two paths to different experts, later differences are reported, not failed.
// usage: qsa_test model-00001.gguf
#include "metalmoe.h"
#include "metalmoe_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

enum { N = 40 };
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }
static double maxdiff(const float *a, const float *b, int n) { double d = 0; for (int i = 0; i < n; i++) d = fmax(d, fabs(a[i] - b[i])); return d; }

// per-position GPU logits, one token per step
static void gpu_run(metalmoe *m, const int32_t *toks, float *out, int nv) {
    metalmoe_gpu_reset(m);
    for (int i = 0; i < N; i++) memcpy(out + (size_t)i * nv, metalmoe_step_gpu(m, toks[i]), sizeof(float) * nv);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: qsa_test model-00001.gguf\n"); return 1; }
    metalmoe *m = metalmoe_load(argv[1], 512);
    if (!m || metalmoe_gpu_init(m)) return 1;
    const char *text = "The Po is the longest river in Italy. It flows eastward across the north of the country, from the "
                       "Cottian Alps to the Adriatic Sea near Venice, and its basin holds a third of the population.";
    int32_t toks[512];
    int n = tok_encode(metalmoe_tok(m), text, (int)strlen(text), toks, 512, 1), nv = metalmoe_n_vocab(m);
    if (n < N) { fprintf(stderr, "prompt too short: %d\n", n); return 1; }
    float *dense = malloc(sizeof(float) * nv * N), *sel = malloc(sizeof(float) * nv * N);
    m->idx_top_k = 1 << 20; gpu_run(m, toks, dense, nv);
    m->idx_top_k = 8;       gpu_run(m, toks, sel, nv);
    metalmoe_reset(m);
    double effect = 0; int fails = 0, split = -1, matched = 0, bad_route = 0;
    for (int i = 0; i < N; i++) {
        float *cpu = metalmoe_step(m, toks[i]), *g = sel + (size_t)i * nv;
        uint32_t rc, rg; float mg = fminf(metalmoe_router_margin(m, i, &rc), metalmoe_gpu_router_margin(m, i, &rg));
        if (split < 0 && rc != rg) { split = i; bad_route = mg >= METALMOE_ROUTER_TIE; printf("pos %2d routes differ, margin %.2e\n", i, mg); }
        double d = maxdiff(cpu, g, nv), e = maxdiff(dense + (size_t)i * nv, g, nv);
        int ok = d < 0.01 && argmax(cpu, nv) == argmax(g, nv);
        effect = fmax(effect, e); fails += !ok && split < 0; matched += ok && e > 0.1;
        printf("pos %2d cpu-vs-gpu %.5f | dense-vs-selection %.4f %s\n", i, d, e, ok ? "" : split < 0 ? "<-- MISMATCH" : "(after the routes split)");
    }
    int ok = !fails && !bad_route && matched >= 8;   // selection must change, and the CPU match, a fair number of positions
    printf("%d mismatches, routes split at %d%s, %d positions where selection matters match, effect %.4f\n%s\n",
           fails, split, bad_route ? " WITHOUT a near tie" : "", matched, effect, ok ? "OK" : "MISMATCH");
    return !ok;
}
