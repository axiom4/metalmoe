// Compares the Metal path with the CPU path of our own engine, token by token, and times both.
// usage: gpu_test model-00001.gguf ["prompt"]
#include "metalmoe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

int main(int argc, char **argv) {
    const char *prompt = argc > 2 ? argv[2] : "<|im_start|>user\nWhat is the capital of Italy?<|im_end|>\n<|im_start|>assistant\n";
    metalmoe *m = metalmoe_load(argv[1], 4096);
    if (!m || metalmoe_gpu_init(m)) { fprintf(stderr, "init failed\n"); return 1; }
    int cap = (int)strlen(prompt) + 16, nv = metalmoe_n_vocab(m);
    int32_t *toks = malloc(cap * sizeof *toks);
    int n = tok_encode(metalmoe_tok(m), prompt, (int)strlen(prompt), toks, cap, 1);
    float *ref = malloc((size_t)nv * sizeof(float));
    int fails = 0, split = -1, ties = 0, bad_route = 0; double tc = 0, tg = 0, worst = 1;
    for (int i = 0; i < n; i++) {
        // the two paths keep separate state but share n_past/tokens: step CPU, rewind, step GPU
        double t0 = now();
        memcpy(ref, metalmoe_step(m, toks[i]), nv * sizeof(float));
        double t1 = now();
        extern void metalmoe_set_n_past(metalmoe *, int);
        metalmoe_set_n_past(m, i);
        float *a = metalmoe_step_gpu(m, toks[i]);
        double t2 = now();
        if (!a) return 1;
        tc += t1 - t0; tg += t2 - t1;
        double sa = 0, sb = 0, sab = 0, ma = 0, mb = 0, dmax = 0;
        for (int j = 0; j < nv; j++) { ma += a[j]; mb += ref[j]; }
        ma /= nv; mb /= nv;
        for (int j = 0; j < nv; j++) {
            sa += (a[j] - ma) * (a[j] - ma); sb += (ref[j] - mb) * (ref[j] - mb); sab += (a[j] - ma) * (ref[j] - mb);
            if (fabs(a[j] - ref[j]) > dmax) dmax = fabs(a[j] - ref[j]);
        }
        double corr = sab / sqrt(sa * sb);
        if (corr < worst) worst = corr;
        int ok = corr > 0.999 && argmax(a, nv) == argmax(ref, nv);
        // once a near tie routes the two paths to different experts, diverging is legitimate; a split without one is a bug
        uint32_t rc, rg; float mg = fminf(metalmoe_router_margin(m, i, &rc), metalmoe_gpu_router_margin(m, i, &rg));
        if (split < 0 && rc != rg) {
            split = i; bad_route = mg >= METALMOE_ROUTER_TIE;
            printf("pos %4d routes differ, router margin %.2e %s\n", i, mg, bad_route ? "<-- NOT A NEAR TIE" : "(near tie)");
        }
        fails += !ok && split < 0; ties += !ok && split >= 0;
        if (!ok || i < 3) printf("pos %4d corr %.6f maxdiff %.3g argmax %d/%d %s\n", i, corr, dmax, argmax(a, nv), argmax(ref, nv),
                                 ok ? "" : split < 0 ? "<-- MISMATCH" : "(after the routes split)");
    }
    printf("%d positions, %d mismatches, %d after the routes split at a near tie (position %d), worst corr %.6f | cpu %.1f ms/tok, gpu %.1f ms/tok\n",
           n, fails, ties, split, worst, tc / n * 1e3, tg / n * 1e3);
    return fails != 0 || bad_route;
}
