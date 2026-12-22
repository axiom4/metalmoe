// Muse Glimmer: our tokenizer vs llama_tokenize, then the same tokens through llama.cpp and our Metal path, logits
// compared. The default prompt is ~2600 tokens (past the 2048-token sliding window): all but the last 8 tokens in one
// call (blocks of 512), then 8 single tokens (decode), compared after each call. llama.cpp runs first and is freed
// before ours loads. GLIM_CHUNK=k: calls of k tokens each instead.
// usage: glim_logits_test model.gguf ["prompt" | bench]
#include "glimmer.h"
#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ours alone: 2048 tokens in one call, then 32 decode steps (GLIM_BENCH_N=n: n tokens)
static int bench(const char *path) {
    int n = getenv("GLIM_BENCH_N") ? atoi(getenv("GLIM_BENCH_N")) : 2048, ng = 32;
    glim *m = glim_load(path, n + ng + 1);
    int32_t *t = malloc(n * sizeof *t);
    if (!m || !t) return 1;
    for (int i = 0; i < n; i++) t[i] = 1000 + i * 7919 % 100000;
    float *lg = glim_eval_gpu(m, t, 1);   // first use: pages in, pipelines warm
    for (int i = 0; lg && i < 3; i++) lg = glim_eval_gpu(m, t, 1);
    glim_reset(m); glim_prof_dump();
    double t0 = now();
    if (!lg || !(lg = glim_eval_gpu(m, t, n))) return 1;
    double t1 = now();
    printf("prefill %d: %.0f tok/s\n", n, n / (t1 - t0)); fflush(stdout); glim_prof_dump();
    t1 = now();
    for (int i = 0; i < ng; i++) { int32_t k = argmax(lg, glim_n_vocab(m)); if (!(lg = glim_eval_gpu(m, &k, 1))) return 1; }
    printf("decode %d: %.1f tok/s, %.1f ms per token\n", ng, ng / (now() - t1), (now() - t1) * 1e3 / ng); fflush(stdout); glim_prof_dump();
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: glim_logits_test model.gguf [prompt]\n"); return 2; }
    if (argc > 2 && !strcmp(argv[2], "bench")) return bench(argv[1]);
    const char *prompt = argv[2];
    if (argc <= 2) {   // numbered lines, so the far context matters for the next number
        char *s = malloc(1 << 17);
        int o = sprintf(s, "<|begin_of_text|><|start|>user<|message|>Continue the list. café naïve ÉCOLE 1234567\n");
        for (int i = 0; i < 190; i++) o += sprintf(s + o, "Line %d: the %s fox number %d jumps over %d lazy dogs.\n", i, i % 3 ? "red" : "brown", i * 7 % 101, i % 13);
        sprintf(s + o, "<|eot|><|start|>assistant to=user<|message|>Line 190:");
        prompt = s;
    }
    gguf g;
    if (gguf_open(&g, argv[1])) return 1;
    tokenizer *t = tok_load(&g);
    int len = (int)strlen(prompt), cap = len + 16;
    int32_t *toks = malloc(cap * sizeof *toks), *ltoks = malloc(cap * sizeof *ltoks);
    int n = tok_encode(t, prompt, len, toks, cap, 1);

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    struct llama_model *lm = llama_model_load_from_file(argv[1], mp);
    if (!lm) return 1;
    int ln = llama_tokenize(llama_model_get_vocab(lm), prompt, len, ltoks, cap, 0, 1);
    int tok_ok = ln == n && !memcmp(toks, ltoks, n * sizeof *toks);
    printf("tokens: ours %d, llama %d %s\n", n, ln, tok_ok ? "identical" : "<-- DIFFER");
    if (!tok_ok) {
        for (int i = 0; i < n && i < ln; i++) if (toks[i] != ltoks[i]) { printf("  first difference at %d: ours %d, llama %d\n", i, toks[i], ltoks[i]); break; }
        memcpy(toks, ltoks, ln * sizeof *toks); n = ln;   // compare the model on llama's tokens
    }
    if (n < 9) return 1;
    int ck = getenv("GLIM_CHUNK") ? atoi(getenv("GLIM_CHUNK")) : 0;
    int nc = ck > 0 ? (n + ck - 1) / ck : 9, *end = malloc(sizeof(int) * (nc + 1));
    for (int c = 0; c < nc; c++) end[c] = ck > 0 ? ((c + 1) * ck < n ? (c + 1) * ck : n) : n - 8 + c;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + 64; cp.n_batch = cp.n_ubatch = n;
    struct llama_context *lc = llama_init_from_model(lm, cp);
    if (!lc) return 1;
    int nv = llama_vocab_n_tokens(llama_model_get_vocab(lm));
    float *ref = malloc((size_t)nc * nv * sizeof(float));
    for (int c = 0; c < nc; c++) {
        int i0 = c ? end[c - 1] : 0;
        if (llama_decode(lc, llama_batch_get_one(&toks[i0], end[c] - i0))) { fprintf(stderr, "llama_decode failed at %d\n", i0); return 1; }
        memcpy(ref + (size_t)c * nv, llama_get_logits_ith(lc, -1), nv * sizeof(float));
    }
    llama_free(lc); llama_model_free(lm); llama_backend_free();

    glim *m = glim_load(argv[1], n + 1);
    if (!m) return 1;
    if (glim_n_vocab(m) != nv) { printf("vocab: ours %d, llama %d\n", glim_n_vocab(m), nv); return 1; }
    int fails = 0; double tt = 0, worst = 1;
    for (int c = 0; c < nc; c++) {
        int i0 = c ? end[c - 1] : 0;
        double t0 = now();
        float *a = glim_eval_gpu(m, &toks[i0], end[c] - i0);
        tt += now() - t0;
        if (c == 0 || c == nc - 1) { fprintf(stderr, "%s:\n", c ? "decode" : "prefill"); glim_prof_dump(); }   // METALMOE_PROF=1
        if (!a) { fprintf(stderr, "eval failed at %d\n", i0); return 1; }
        const float *b = ref + (size_t)c * nv;
        double dmax = 0, sa = 0, sb = 0, sab = 0, ma = 0, mb = 0;
        for (int i = 0; i < nv; i++) { ma += a[i]; mb += b[i]; }
        ma /= nv; mb /= nv;
        for (int i = 0; i < nv; i++) {
            double x = a[i] - ma, y = b[i] - mb, d = fabs(a[i] - b[i]);
            sa += x * x; sb += y * y; sab += x * y; if (d > dmax) dmax = d;
        }
        int ia = argmax(a, nv), ib = argmax(b, nv);
        double corr = sab / sqrt(sa * sb);
        if (corr < worst) worst = corr;
        int ok = corr > 0.99 && (ia == ib || fabs(b[ia] - b[ib]) < 0.5);
        fails += !ok;
        char pa[64] = "", pb[64] = "";
        tok_piece(t, ia, pa, sizeof pa - 1); tok_piece(t, ib, pb, sizeof pb - 1);
        printf("pos %5d (+%4d): corr %.5f max|d| %.3f  argmax ours %d '%s' llama %d '%s'%s\n", end[c] - 1, end[c] - i0, corr, dmax,
               ia, pa, ib, pb, ok ? "" : "  <-- MISMATCH");
    }
    // snapshot round trip: state at n - 1, the cache overwritten by other tokens, restored: the same bits again
    float *want = malloc(nv * sizeof *want);
    glim_reset(m);
    int snap_ok = glim_eval_gpu(m, toks, n - 1) != NULL;
    glim_snap *s = snap_ok ? glim_gpu_snap(m, 1) : NULL;
    float *a = s ? glim_eval_gpu(m, &toks[n - 1], 1) : NULL;
    if (a) memcpy(want, a, nv * sizeof *want);
    glim_reset(m);
    for (int i = 0; i < n; i++) ltoks[i] = toks[n - 1 - i];
    snap_ok = a && glim_eval_gpu(m, ltoks, n) && !glim_gpu_restore(m, s) && (a = glim_eval_gpu(m, &toks[n - 1], 1)) && !memcmp(a, want, nv * sizeof *want);
    printf("snapshot restore: %s\n", snap_ok ? "identical" : "<-- DIFFERS");
    fails += !snap_ok;
    glim_snap_free(s);
    printf("%d positions, %d compared, %d mismatches, worst corr %.5f, ours %.1f ms prefill+decode total %.2f s\n", n, nc, fails, worst,
           tt * 1e3 / n, tt);
    return fails != 0 || !tok_ok;
}
