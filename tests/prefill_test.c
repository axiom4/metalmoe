// Checks blocked prefill against token-by-token decode on the Metal path, and times both.
// usage: prefill_test model-00001.gguf [text-file]
#include "metalmoe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

int main(int argc, char **argv) {
    char *text = strdup("<|im_start|>user\nExplain in two sentences why the sky is blue.<|im_end|>\n<|im_start|>assistant\n");
    if (argc > 2) {
        FILE *f = fopen(argv[2], "rb"); if (!f) return 1;
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
        text = malloc(n + 1); fread(text, 1, n, f); text[n] = 0; fclose(f);
    }
    metalmoe *m = metalmoe_load(argv[1], 8192);
    if (!m || metalmoe_gpu_init(m)) return 1;
    int cap = (int)strlen(text) + 16, nv = metalmoe_n_vocab(m);
    int32_t *toks = malloc(cap * sizeof *toks);
    int n = tok_encode(metalmoe_tok(m), text, (int)strlen(text), toks, cap, 1);
    if (n > 8000) n = 8000;

    metalmoe_eval_gpu(m, toks, n < 64 ? n : 64);         // warm the page cache so timings compare compute
    metalmoe_gpu_reset(m);

    double t0 = now();
    float *a = metalmoe_eval_gpu(m, toks, n);
    double t1 = now();
    if (getenv("METALMOE_PROF")) { fprintf(stderr, "blocked prefill:\n"); metalmoe_gpu_prof_dump(); }
    float *blk = malloc(nv * sizeof(float)); memcpy(blk, a, nv * sizeof(float));
    uint32_t *route = malloc(n * sizeof *route); float *margin = malloc(n * sizeof *margin);
    for (int i = 0; i < n; i++) margin[i] = metalmoe_gpu_router_margin(m, i, &route[i]);

    metalmoe_gpu_reset(m);
    double t2 = now();
    float *b = NULL;
    for (int i = 0; i < n; i++) b = metalmoe_step_gpu(m, toks[i]);
    double t3 = now();
    if (getenv("METALMOE_PROF")) { fprintf(stderr, "token by token:\n"); metalmoe_gpu_prof_dump(); }

    double sa = 0, sb = 0, sab = 0, ma = 0, mb = 0, dmax = 0;
    for (int j = 0; j < nv; j++) { ma += blk[j]; mb += b[j]; }
    ma /= nv; mb /= nv;
    for (int j = 0; j < nv; j++) {
        sa += (blk[j] - ma) * (blk[j] - ma); sb += (b[j] - mb) * (b[j] - mb); sab += (blk[j] - ma) * (b[j] - mb);
        if (fabs(blk[j] - b[j]) > dmax) dmax = fabs(blk[j] - b[j]);
    }
    double corr = sab / sqrt(sa * sb);
    // long prompts: float32 paths that only differ in summation order drift apart (MoE routing near-ties feed the
    // recurrent state); CPU, token-by-token and blocked all land ~0.997 from each other at 1.5k tokens
    // the first position where the two runs chose different experts: legitimate only at a router near tie
    int ok = corr > (n > 512 ? 0.99 : 0.999) && argmax(blk, nv) == argmax(b, nv), split = -1;
    float mg = 0;
    for (int i = 0; i < n && split < 0; i++) {
        uint32_t r; float m2 = metalmoe_gpu_router_margin(m, i, &r);
        if (r != route[i]) split = i, mg = fminf(m2, margin[i]);
    }
    int legit = split >= 0 && mg < METALMOE_ROUTER_TIE;
    printf("%d tokens | blocked prefill %.0f tok/s (%.2f s) | token-by-token %.0f tok/s (%.2f s) | corr %.6f maxdiff %.4g %s\n",
           n, n / (t1 - t0), t1 - t0, n / (t3 - t2), t3 - t2, corr, dmax, ok ? "OK" : legit ? "differ after a router near tie: OK" : "MISMATCH");
    if (split >= 0) printf("routes split at position %d, router margin %.2e%s\n", split, mg, legit ? "" : " <-- NOT A NEAR TIE");
    ok = (ok || legit) && (split < 0 || legit);
    return !ok;
}
