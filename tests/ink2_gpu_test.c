// Inkling 2: Metal path vs the CPU reference. The prompt as one block (tiled matmuls), then greedy decode one token at
// a time (matvecs), logits compared at each step: max |gpu - cpu| over the max |cpu|, and the argmax.
// usage: ink2_gpu_test model.gguf [n_decode]
//        ink2_gpu_test model.gguf bench   (GPU only: 2048-token prefill, then 64 decode steps; INK2_BENCH_N=n tokens)
//        ink2_gpu_test model.gguf snap    (GPU only: snapshot restores after 1300 more tokens, or another sequence,
//                                          give bit-identical logits)
#include "inkling2.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// 1 when the GPU logits are off: relative error over 12% or a different argmax with a clear CPU margin. The int8 K/V
// cache gives 2-10%: its rounding moves near-tied router choices (perplexity unchanged); `attn` checks the kernels tightly
static int compare(const char *what, const float *c, const float *gl, int n) {
    double md = 0, mr = 0;
    for (int i = 0; i < n; i++) { md = fmax(md, fabs(gl[i] - c[i])); mr = fmax(mr, fabs(c[i])); }
    int ac = argmax(c, n), ag = argmax(gl, n);
    float second = -INFINITY;
    for (int i = 0; i < n; i++) if (i != ac && c[i] > second) second = c[i];
    int bad = md / mr > 0.12 || (ac != ag && c[ac] - second > 0.5f);
    printf("%-12s rel err %.4f argmax cpu %6d gpu %6d %s\n", what, md / mr, ac, ag, bad ? "FAILED" : "ok");
    return bad;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: ink2_gpu_test model.gguf [n_decode]\n"); return 2; }
    if (argc > 2 && !strcmp(argv[2], "bench")) {
        int N = getenv("INK2_BENCH_N") ? atoi(getenv("INK2_BENCH_N")) : 2048;
        ink2 *m = ink2_load(argv[1], N + 128);
        if (!m || ink2_gpu_init(m, NULL)) return 1;
        int32_t *tk = malloc(sizeof(int32_t) * N);
        for (int i = 0; i < N; i++) tk[i] = 1000 + (i * 7919) % 50000;
        ink2_eval_gpu(m, tk, 16);   // warm up: page in the dense weights
        ink2_reset(m);
        if (getenv("METALMOE_PROF")) { fprintf(stderr, "warm-up:\n"); ink2_prof_dump(); }
        double a = now();
        const float *l = ink2_eval_gpu(m, tk, N);
        double b = now();
        if (getenv("METALMOE_PROF")) { fprintf(stderr, "prefill:\n"); ink2_prof_dump(); }
        int32_t nx = argmax(l, ink2_n_vocab(m));
        for (int s = 0; s < 64; s++) { l = ink2_eval_gpu(m, &nx, 1); nx = argmax(l, ink2_n_vocab(m)); }
        if (getenv("METALMOE_PROF")) { fprintf(stderr, "decode:\n"); ink2_prof_dump(); }
        printf("%d tokens: prefill %.0f tok/s, decode %.1f ms/token\n", N, N / (b - a), (now() - b) * 1e3 / 64);
        return 0;
    }
    if (argc > 2 && !strcmp(argv[2], "attn")) {   // one prefill (ink_fa) vs prefill + decode step (ink_attn_dec)
        int N = 3000;   // past the SWA ring, several prefill blocks
        ink2 *m = ink2_load(argv[1], N + 64);
        if (!m || ink2_gpu_init(m, NULL)) return 1;
        int V = ink2_n_vocab(m);
        int32_t *tk = malloc(sizeof(int32_t) * (N + 1));
        for (int i = 0; i <= N; i++) tk[i] = 1000 + (i * 7919) % 50000;
        float *a = malloc(sizeof(float) * V);
        memcpy(a, ink2_eval_gpu(m, tk, N + 1), sizeof(float) * V);
        ink2_reset(m);
        ink2_eval_gpu(m, tk, N);
        const float *b = ink2_eval_gpu(m, tk + N, 1);
        double md = 0, mr = 0;
        for (int i = 0; i < V; i++) { md = fmax(md, fabs(a[i] - b[i])); mr = fmax(mr, fabs(a[i])); }
        int bad = md / mr > 1e-3;
        printf("%d tokens: prefill vs decode rel err %.1e\n%s\n", N + 1, md / mr, bad ? "FAILED" : "OK");
        return bad;
    }
    if (argc > 2 && !strcmp(argv[2], "snap")) {
        ink2 *m = ink2_load(argv[1], 4096);
        if (!m || ink2_gpu_init(m, NULL)) return 1;
        int V = ink2_n_vocab(m), bad = 0;
        int32_t *tk = malloc(sizeof(int32_t) * 1400), a = 1234;
        for (int i = 0; i < 1400; i++) tk[i] = 1000 + (i * 7919) % 50000;
        float *want = malloc(sizeof(float) * V);
        ink2_eval_gpu(m, tk, 700);
        ink2_snap *s0 = ink2_gpu_snap(m, 0), *s1 = ink2_gpu_snap(m, 1);
        memcpy(want, ink2_eval_gpu(m, &a, 1), sizeof(float) * V);
        ink2_eval_gpu(m, tk, 1300);   // past the SWA ring (n_swa + 512 cells): the rows of s0's window are overwritten
        if (ink2_gpu_restore(m, s0)) return 1;
        bad |= memcmp(ink2_eval_gpu(m, &a, 1), want, sizeof(float) * V) != 0;
        printf("restore after 1300 more tokens: %s\n", bad ? "DIFFERENT" : "identical");
        ink2_reset(m);
        ink2_eval_gpu(m, tk + 100, 1200);   // another sequence: the full-attention rows too
        FILE *f = tmpfile();   // and through a file
        ink2_snap *s2 = f && !ink2_snap_write(s1, f) && !fseek(f, 0, SEEK_SET) ? ink2_snap_read(m, f) : NULL;
        int b2 = !s2 || ink2_gpu_restore(m, s2) || memcmp(ink2_eval_gpu(m, &a, 1), want, sizeof(float) * V) != 0;
        printf("restore (with K/V, from a file) after another sequence: %s\n", b2 ? "DIFFERENT" : "identical");
        ink2_snap_free(s0); ink2_snap_free(s1); ink2_snap_free(s2);
        printf("%s\n", bad | b2 ? "FAILED" : "OK");
        return bad | b2;
    }
    int n_dec = argc > 2 ? atoi(argv[2]) : 8;
    const char *prompt = "<|message_user|>Write a short poem about the sea, then list three prime numbers.<|end_message|><|message_model|>";
    ink2 *cm = ink2_load(argv[1], 512), *gm = ink2_load(argv[1], 512);
    if (!cm || !gm || ink2_gpu_init(gm, NULL)) { fprintf(stderr, "load failed\n"); return 1; }
    int32_t toks[512];
    int n = tok_encode(ink2_tok(cm), prompt, (int)strlen(prompt), toks, 256, 1), V = ink2_n_vocab(cm), bad = 0;
    float *c = NULL, *gl = malloc(sizeof(float) * V);
    double t0 = now();
    for (int i = 0; i < n; i++) c = ink2_step(cm, toks[i]);
    double t1 = now();
    const float *g = ink2_eval_gpu(gm, toks, n);
    double t2 = now();
    if (!c || !g) { fprintf(stderr, "eval failed\n"); return 1; }
    printf("prompt %d tokens: cpu %.1f s, gpu %.3f s\n", n, t1 - t0, t2 - t1);
    memcpy(gl, g, sizeof(float) * V);
    bad |= compare("prompt", c, gl, V);
    double tg = 0;
    for (int s = 0; s < n_dec; s++) {
        int32_t nx = argmax(c, V);
        c = ink2_step(cm, nx);
        double a = now();
        g = ink2_eval_gpu(gm, &nx, 1);
        tg += now() - a;
        if (!c || !g) { fprintf(stderr, "eval failed\n"); return 1; }
        char what[32]; snprintf(what, sizeof what, "decode %d", s);
        bad |= compare(what, c, g, V);
    }
    if (n_dec) printf("gpu decode %.1f ms/token\n", tg * 1e3 / n_dec);
    printf("%s\n", bad ? "FAILED" : "OK");
    return bad;
}
