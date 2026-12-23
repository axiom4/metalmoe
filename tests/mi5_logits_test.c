// Mistral 5 (nemochonk): our tokenizer vs llama_tokenize, then the same tokens through llama.cpp (CPU) and our Metal
// path, logits compared: all but the last 8 tokens in one call, then 8 single tokens. llama.cpp runs first and is freed
// before ours loads. MI5_CHUNK=k: calls of k tokens each instead. MI5_LINES=n: length of the default prompt (190 lines,
// 3274 tokens). tests/gen_mi5_tiny.py makes small models with the shapes of Flash and Nano.
// The CPU reference rounds activations to 8 bits: on Nano that alone takes the correlation down to 0.988 (0.998 with its
// dot products patched to f32), so 0.98 passes. A random model amplifies it: MI5_REF_GPU=1 runs llama.cpp on Metal (f32).
// MI5_REF=file: the reference logits are kept there and llama.cpp runs only when the file is missing or for other tokens
// (Nano: 53 GB of weights through 36 GB of memory).
// MI5_MTP=file: ours runs with this MTP head, and at the end the speculative steps must give the tokens of plain decoding
// (METALMOE_DRAFTS_ALL=1: every draft is verified, with a random head at temperature 30 some are right and some wrong).
// usage: mi5_logits_test model.gguf ["prompt" | bench]
#include "mistral5.h"
#include "metalmoe.h"
#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ours alone: 2048 tokens in one call, then 32 decode steps (MI5_BENCH_N=n: n tokens)
static int bench(const char *path) {
    int n = getenv("MI5_BENCH_N") ? atoi(getenv("MI5_BENCH_N")) : 2048, ng = 32;
    mi5 *m = mi5_load(path, NULL, NULL, n + ng + 1);
    int32_t *t = malloc(n * sizeof *t);
    if (!m || !t) return 1;
    for (int i = 0; i < n; i++) t[i] = 1000 + i * 7919 % 100000;
    float *lg = mi5_eval_gpu(m, t, 1);   // first use: pages in, pipelines warm
    for (int i = 0; lg && i < 3; i++) lg = mi5_eval_gpu(m, t, 1);
    mi5_reset(m); mi5_prof_dump();
    double t0 = now();
    if (!lg || !(lg = mi5_eval_gpu(m, t, n))) return 1;
    double t1 = now();
    printf("prefill %d: %.0f tok/s\n", n, n / (t1 - t0)); fflush(stdout); mi5_prof_dump();
    t1 = now();
    for (int i = 0; i < ng; i++) { int32_t k = argmax(lg, mi5_n_vocab(m)); if (!(lg = mi5_eval_gpu(m, &k, 1))) return 1; }
    printf("decode %d: %.1f tok/s, %.1f ms per token\n", ng, ng / (now() - t1), (now() - t1) * 1e3 / ng); fflush(stdout); mi5_prof_dump();
    return 0;
}

// speculative steps from got[g - 1] on, up to G tokens; *mid: a snapshot after the first g >= G / 2, at *at
static int spec(mi5 *m, float temp, int32_t *got, int g, int G, mi5_snap **mid, int *at) {
    int steps = 0;
    for (; g < G; steps++) {
        int k = mi5_spec_next(m, got[g - 1], temp, 0.005f, 0, 1, 42, got + g);
        if (k < 0) return -1;
        g += k;
        if (!*mid && g >= G / 2) *mid = mi5_gpu_snap(m, 1), *at = g;
    }
    return steps;
}
// plain and speculative decoding after n tokens, the second also from a snapshot between two of its steps: same tokens?
static int check_mtp(mi5 *m, const int32_t *toks, int n) {
    enum { G = 170 };   // past the 128 plain steps that follow drafts that do not pay
    int fails = 0;
    for (int c = 0; c < 3; c++) {
        float temp = (float[]){ 0, 1, 30 }[c];
        int32_t want[G], got[G + MI5_SPEC_MAX]; mi5_snap *mid = NULL; int at = 0, d1 = 0, d2 = 0;
        mi5_reset(m);
        float *a = mi5_eval_gpu(m, toks, n);
        mi5_snap *s = mi5_gpu_snap(m, 1);
        for (int i = 0; a && i < G; i++) { want[i] = metalmoe_sample(a, mi5_n_vocab(m), temp, 0.005f, 0, 1, 42, n + i); a = mi5_eval_gpu(m, &want[i], 1); }
        if (!a || !s || mi5_gpu_restore(m, s)) return 1;
        got[0] = want[0];
        int steps = spec(m, temp, got, 1, G, &mid, &at);
        while (d1 < G && got[d1] == want[d1]) d1++;
        memset(got + at, 0, (G - at) * sizeof *got);
        if (steps < 0 || mi5_gpu_restore(m, mid) || spec(m, temp, got, at, G, &mid, &at) < 0) return 1;
        while (d2 < G && got[d2] == want[d2]) d2++;
        printf("MTP, temperature %2g: %d tokens in %d steps: %s\n", temp, G - 1, steps, d1 < G ? "<-- DIFFER from plain decoding" : d2 < G ? "<-- DIFFER after a snapshot" : "the same as plain decoding");
        if (d1 < G || d2 < G) printf("  first difference at %d, after the snapshot at %d\n", d1, d2);
        fails += d1 < G || d2 < G;
        mi5_snap_free(s); mi5_snap_free(mid);
    }
    return fails;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: mi5_logits_test model.gguf [prompt]\n"); return 2; }
    if (argc > 2 && !strcmp(argv[2], "bench")) return bench(argv[1]);
    const char *prompt = argv[2];
    // numbered lines, so the far context matters for the next number. The positions compared are in the reply: inside the
    // user's turn an instruct model is not trained to predict, and router near ties (margins under 1e-6) move its logits a lot
    if (argc <= 2) {
        int nl = getenv("MI5_LINES") ? atoi(getenv("MI5_LINES")) : 190;
        char *s = malloc(512 + (size_t)nl * 80);
        int o = sprintf(s, "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Continue the list. café naïve ÉCOLE 1234567\n");
        for (int i = 0; i < nl; i++) o += sprintf(s + o, "Line %d: the %s fox number %d jumps over %d lazy dogs.\n", i, i % 3 ? "red" : "brown", i * 7 % 101, i % 13);
        sprintf(s + o, "[/INST]Line %d: the %s fox number %d jumps over %d", nl, nl % 3 ? "red" : "brown", nl * 7 % 101, nl % 13);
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
    mp.vocab_only = 1;
    struct llama_model *lm = llama_model_load_from_file(argv[1], mp);
    if (!lm) return 1;
    int ln = llama_tokenize(llama_model_get_vocab(lm), prompt, len, ltoks, cap, 0, 1);
    int tok_ok = ln == n && !memcmp(toks, ltoks, n * sizeof *toks);
    printf("tokens: ours %d, llama %d %s\n", n, ln, tok_ok ? "identical" : "<-- DIFFER");
    if (!tok_ok) {
        for (int i = 0; i < n && i < ln; i++) if (toks[i] != ltoks[i]) { printf("  first difference at %d: ours %d, llama %d\n", i, toks[i], ltoks[i]); break; }
        memcpy(toks, ltoks, ln * sizeof *toks); n = ln;   // compare the model on llama's tokens
    }
    int nv = llama_vocab_n_tokens(llama_model_get_vocab(lm));
    llama_model_free(lm);
    if (n < 9) return 1;
    int ck = getenv("MI5_CHUNK") ? atoi(getenv("MI5_CHUNK")) : 0;
    int nc = ck > 0 ? (n + ck - 1) / ck : 9, *end = malloc(sizeof(int) * (nc + 1));
    for (int c = 0; c < nc; c++) end[c] = ck > 0 ? ((c + 1) * ck < n ? (c + 1) * ck : n) : n - 8 + c;
    float *ref = malloc((size_t)nc * nv * sizeof(float));
    int32_t *key = malloc((n + nc) * sizeof *key), *was = malloc((n + nc) * sizeof *was);   // what the kept logits are for
    memcpy(key, toks, n * sizeof *key); memcpy(key + n, end, nc * sizeof *key);
    const char *rf = getenv("MI5_REF");
    FILE *f = rf ? fopen(rf, "rb") : NULL;
    int kept = f && fread(was, sizeof *was, n + nc, f) == (size_t)(n + nc) && !memcmp(was, key, (n + nc) * sizeof *was) &&
               fread(ref, sizeof(float), (size_t)nc * nv, f) == (size_t)nc * nv;
    if (f) fclose(f);
    if (!kept) {
        int gpu = getenv("MI5_REF_GPU") != NULL;
        mp.vocab_only = 0; mp.n_gpu_layers = gpu ? 99 : 0; mp.use_extra_bufts = 0;   // CPU, weights mapped: the model can be larger than the memory
        if (!(lm = llama_model_load_from_file(argv[1], mp))) return 1;
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n + 64; cp.n_batch = n; cp.n_ubatch = n < 4096 ? n : 4096; cp.offload_kqv = gpu; cp.op_offload = gpu;
        cp.n_threads = cp.n_threads_batch = 12;
        struct llama_context *lc = llama_init_from_model(lm, cp);
        if (!lc) return 1;
        double t0 = now();
        for (int c = 0; c < nc; c++) {
            int i0 = c ? end[c - 1] : 0;
            if (llama_decode(lc, llama_batch_get_one(&toks[i0], end[c] - i0))) { fprintf(stderr, "llama_decode failed at %d\n", i0); return 1; }
            memcpy(ref + (size_t)c * nv, llama_get_logits_ith(lc, -1), nv * sizeof(float));
        }
        printf("llama.cpp: %.1f s\n", now() - t0); fflush(stdout);
        llama_free(lc); llama_model_free(lm);
        if (rf && (f = fopen(rf, "wb"))) { fwrite(key, sizeof *key, n + nc, f); fwrite(ref, sizeof(float), (size_t)nc * nv, f); fclose(f); }
    }
    llama_backend_free();

    const char *mtp = getenv("MI5_MTP");
    mi5 *m = mi5_load(argv[1], mtp, NULL, n + 1 + (mtp ? 192 : 0));
    if (!m) return 1;
    if (mi5_n_vocab(m) != nv) { printf("vocab: ours %d, llama %d\n", mi5_n_vocab(m), nv); return 1; }
    int fails = 0; double tt = 0, worst = 1;
    for (int c = 0; c < nc; c++) {
        int i0 = c ? end[c - 1] : 0;
        double t0 = now();
        float *a = mi5_eval_gpu(m, &toks[i0], end[c] - i0);
        tt += now() - t0;
        if (c == 0 || c == nc - 1) { fprintf(stderr, "%s:\n", c ? "decode" : "prefill"); mi5_prof_dump(); }   // METALMOE_PROF=1
        if (!a) { fprintf(stderr, "eval failed at %d\n", i0); return 1; }
        const float *b = ref + (size_t)c * nv;
        if (c == 0) { uint64_t h, l; int sl; mi5_cache_stats(m, &h, &l, &sl); fprintf(stderr, "expert cache: %d slots, %llu hits, %llu loads\n", sl, (unsigned long long)h, (unsigned long long)l); }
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
        int ok = corr > 0.98 && (ia == ib || fabs(b[ia] - b[ib]) < 0.5);
        fails += !ok;
        char pa[64] = "", pb[64] = "";
        tok_piece(t, ia, pa, sizeof pa - 1); tok_piece(t, ib, pb, sizeof pb - 1);
        printf("pos %5d (+%4d): corr %.5f max|d| %.3f  argmax ours %d '%s' llama %d '%s'%s\n", end[c] - 1, end[c] - i0, corr, dmax,
               ia, pa, ib, pb, ok ? "" : "  <-- MISMATCH");
    }
    // snapshot round trip: state at n - 1, the cache overwritten by other tokens, restored: the same bits again
    float *want = malloc(nv * sizeof *want);
    mi5_reset(m);
    int snap_ok = mi5_eval_gpu(m, toks, n - 1) != NULL;
    mi5_snap *s = snap_ok ? mi5_gpu_snap(m, 1) : NULL;
    float *a = s ? mi5_eval_gpu(m, &toks[n - 1], 1) : NULL;
    if (a) memcpy(want, a, nv * sizeof *want);
    mi5_reset(m);
    for (int i = 0; i < n; i++) ltoks[i] = toks[n - 1 - i];
    snap_ok = a && mi5_eval_gpu(m, ltoks, n) && !mi5_gpu_restore(m, s) && (a = mi5_eval_gpu(m, &toks[n - 1], 1)) && !memcmp(a, want, nv * sizeof *want);
    printf("snapshot restore: %s\n", snap_ok ? "identical" : "<-- DIFFERS");
    fails += !snap_ok;
    mi5_snap_free(s);
    if (mtp) fails += check_mtp(m, toks, n);
    printf("%d positions, %d compared, %d mismatches, worst corr %.5f, ours %.1f ms prefill+decode total %.2f s\n", n, nc, fails, worst,
           tt * 1e3 / n, tt);
    return fails != 0 || !tok_ok;
}
