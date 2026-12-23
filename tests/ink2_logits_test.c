// Inkling 2: our tokenizer vs llama_tokenize, then the same tokens through llama.cpp and our CPU reference one at a
// time, logits compared at every position. llama.cpp runs first and is freed before ours loads.
// INK2_GPU=1: our Metal path instead, on a ~1800-token prompt (past the 1024-token window and relative extent): all but
// the last 8 tokens in one call (blocks, flash attention), then 8 single tokens (decode), logits compared after each call;
// INK2_CHUNK=k: calls of k tokens each, for both.
// usage: ink2_logits_test model.gguf ["prompt"]
#include "inkling2.h"
#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: ink2_logits_test model.gguf [prompt]\n"); return 2; }
    int gpu = getenv("INK2_GPU") != NULL;
    const char *prompt = argc > 2 ? argv[2] :
        "<|message_user|>What's the capital of Italy? Answer in one word, then count: 1234567 — ÉCOLE café naïve.\n"
        "  def f(x):\n\treturn x**2  // ok?<|end_message|><|message_model|>";
    if (gpu && argc <= 2) {   // numbered lines, so the far context matters for the next number
        char *s = malloc(1 << 16); int o = sprintf(s, "<|message_user|>Continue the list.\n");
        for (int i = 0; i < 130; i++) o += sprintf(s + o, "Line %d: the %s fox number %d jumps over %d lazy dogs.\n", i, i % 3 ? "red" : "brown", i * 7 % 101, i % 13);
        sprintf(s + o, "Line 130:");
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
    if (getenv("REF_CPU")) mp.n_gpu_layers = 0;
    struct llama_model *lm = llama_model_load_from_file(argv[1], mp);
    if (!lm) return 1;
    int ln = llama_tokenize(llama_model_get_vocab(lm), prompt, len, ltoks, cap, 0, 1);
    int tok_ok = ln == n && !memcmp(toks, ltoks, n * sizeof *toks);
    printf("tokens: ours %d, llama %d %s\n", n, ln, tok_ok ? "identical" : "<-- DIFFER");
    if (!tok_ok) {
        for (int i = 0; i < (n > ln ? n : ln); i++) {
            char a[64] = "", b[64] = "";
            if (i < n) a[tok_piece(t, toks[i], a, 63)] = 0;
            if (i < ln) b[tok_piece(t, ltoks[i], b, 63)] = 0;
            printf("  %3d %7d %-14s %7d %-14s%s\n", i, i < n ? toks[i] : -1, a, i < ln ? ltoks[i] : -1, b,
                   i < n && i < ln && toks[i] == ltoks[i] ? "" : " *");
        }
    }
    // calls: [end[c-1], end[c]) per call; CPU: one token each
    // INK2_CHUNK=k (GPU): calls of k tokens over the whole prompt instead, compared after each
    int ck = gpu && getenv("INK2_CHUNK") ? atoi(getenv("INK2_CHUNK")) : 0;
    int nc = ck > 0 ? (n + ck - 1) / ck : gpu ? 9 : n, *end = malloc(sizeof(int) * (n + 9));
    for (int c = 0; c < nc; c++) end[c] = ck > 0 ? (c + 1) * ck < n ? (c + 1) * ck : n : gpu ? n - 8 + c : c + 1;
    if (n < 9) return 1;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + 64 > 1024 ? n + 64 : 1024; cp.n_batch = cp.n_ubatch = n;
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

    ink2 *m = ink2_load(argv[1], n + 1);
    if (!m || (gpu && ink2_gpu_init(m, NULL))) return 1;
    if (ink2_n_vocab(m) != nv) { printf("vocab: ours %d, llama %d\n", ink2_n_vocab(m), nv); return 1; }
    int fails = 0; double tt = 0, worst = 1;
    for (int c = 0; c < nc; c++) {
        int i0 = c ? end[c - 1] : 0, i = end[c] - 1;
        double t0 = now();
        float *a = gpu ? ink2_eval_gpu(m, &toks[i0], end[c] - i0) : ink2_step(m, toks[i]);
        tt += now() - t0;
        if (!a) { fprintf(stderr, "eval failed at %d\n", i0); return 1; }
        const float *b = ref + (size_t)c * nv;
        double dmax = 0, sa = 0, sb = 0, sab = 0, ma = 0, mb = 0;
        for (int j = 0; j < nv; j++) { ma += a[j]; mb += b[j]; }
        ma /= nv; mb /= nv;
        for (int j = 0; j < nv; j++) {
            double d = fabs(a[j] - b[j]); if (d > dmax) dmax = d;
            sa += (a[j] - ma) * (a[j] - ma); sb += (b[j] - mb) * (b[j] - mb); sab += (a[j] - ma) * (b[j] - mb);
        }
        int ia = argmax(a, nv), ib = argmax(b, nv);
        double corr = sab / sqrt(sa * sb);
        if (corr < worst) worst = corr;
        int ok = corr > 0.99 && (ia == ib || fabs(b[ia] - b[ib]) < 0.5);
        fails += !ok;
        if (!ok || gpu || i < 5 || i == n - 1) {
            char pa[64] = "", pb[64] = "";
            pa[tok_piece(t, ia, pa, 63)] = 0; pb[tok_piece(t, ib, pb, 63)] = 0;
            for (char *c = pa; *c; c++) if (*c == '\n') *c = ' ';
            for (char *c = pb; *c; c++) if (*c == '\n') *c = ' ';
            printf("pos %4d | ours %6d %-12.12s | llama %6d %-12.12s | corr %.5f maxdiff %.3f %s\n",
                   i, ia, pa, ib, pb, corr, dmax, ok ? "" : "<-- MISMATCH");
        }
    }
    printf("%d positions, %d compared, %d mismatches, worst corr %.5f, ours %.3f s/token\n", n, nc, fails, worst, tt / n);
    return fails != 0 || !tok_ok;
}
