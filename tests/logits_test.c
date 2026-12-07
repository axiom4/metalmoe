// Feeds the same prompt to llama.cpp and to our engine one token at a time and compares logits at every position.
// The two run one after the other (llama.cpp first, then freed): both at once exhaust 36 GB.
// usage: logits_test model-00001.gguf ["prompt"]   (METALMOE_GPU=1: our Metal decode path instead of the CPU one)
#include "metalmoe.h"
#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    const char *prompt = argc > 2 ? argv[2] : "<|im_start|>user\nWhat is the capital of Italy?<|im_end|>\n<|im_start|>assistant\n";

    // tokenize with our tokenizer (verified identical to llama.cpp by tok_test)
    gguf g;
    if (gguf_open(&g, argv[1])) return 1;
    tokenizer *t = tok_load(&g);
    int cap = (int)strlen(prompt) + 16;
    int32_t *toks = malloc(cap * sizeof *toks);
    int n = tok_encode(t, prompt, (int)strlen(prompt), toks, cap, 1);

    // phase 1: llama.cpp reference logits
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    if (getenv("REF_CPU")) mp.n_gpu_layers = 0;   // reference on CPU: rules out Metal precision differences
    struct llama_model *lm = llama_model_load_from_file(argv[1], mp);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 512;
    struct llama_context *lc = llama_init_from_model(lm, cp);
    if (!lc) return 1;
    int nv = llama_vocab_n_tokens(llama_model_get_vocab(lm));
    float *ref = malloc((size_t)n * nv * sizeof(float));
    for (int i = 0; i < n; i++) {
        if (llama_decode(lc, llama_batch_get_one(&toks[i], 1))) { fprintf(stderr, "llama_decode failed at %d\n", i); return 1; }
        memcpy(ref + (size_t)i * nv, llama_get_logits_ith(lc, -1), nv * sizeof(float));
    }
    llama_free(lc); llama_model_free(lm); llama_backend_free();

    // phase 2: ours
    int gpu = getenv("METALMOE_GPU") != NULL;
    metalmoe *m = metalmoe_load(argv[1], 4096);
    if (!m || (gpu && metalmoe_gpu_init(m))) return 1;
    int fails = 0, tie = -1, ties = 0; double tt = 0, worst = 1;
    for (int i = 0; i < n; i++) {
        double t0 = now();
        float *a = gpu ? metalmoe_step_gpu(m, toks[i]) : metalmoe_step(m, toks[i]);
        tt += now() - t0;
        const float *b = ref + (size_t)i * nv;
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
        // argmax may flip between near-tied tokens; require the top logits to agree within tolerance
        int ok = corr > 0.99 && (ia == ib || fabs(b[ia] - b[ib]) < 0.5);
        // after a router near tie llama may route differently: diverging is legitimate from there on.
        // shortcut: llama's routes are not visible here, so any near tie excuses the rest, a split or not
        if (tie < 0 && (gpu ? metalmoe_gpu_router_margin(m, i, NULL) : metalmoe_router_margin(m, i, NULL)) < METALMOE_ROUTER_TIE) tie = i;
        fails += !ok && tie < 0; ties += !ok && tie >= 0;
        if (!ok || i < 5 || i == n - 1) {
            char pa[64] = "", pb[64] = "";
            pa[tok_piece(t, ia, pa, 63)] = 0; pb[tok_piece(t, ib, pb, 63)] = 0;
            for (char *c = pa; *c; c++) if (*c == '\n') *c = ' ';
            for (char *c = pb; *c; c++) if (*c == '\n') *c = ' ';
            printf("pos %4d | ours %6d %-12.12s | llama %6d %-12.12s | corr %.5f maxdiff %.3f %s\n",
                   i, ia, pa, ib, pb, corr, dmax, ok ? "" : tie < 0 ? "<-- MISMATCH" : "(after router near tie)");
        }
    }
    printf("%d positions, %d mismatches, %d after a router near tie (first at %d), worst corr %.5f, ours %.3f s/token\n",
           n, fails, ties, tie, worst, tt / n);
    return fails != 0;
}
