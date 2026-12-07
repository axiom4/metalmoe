// Speculative decoding with the MTP layer vs plain greedy decoding: same tokens expected; acceptance and speed.
// usage: spec_test model-00001.gguf mtp.gguf [n_gen] [prompt]   (SPEC_TEMP=t: sampling at temperature t, seed 1,
// min-p 0.05, top-k SPEC_TOPK (20), top-p SPEC_TOPP (0.95))
#include "metalmoe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: spec_test model-00001.gguf mtp.gguf [n_gen] [prompt]\n"); return 1; }
    int n_gen = argc > 3 ? atoi(argv[3]) : 128;
    const char *prompt = argc > 4 ? argv[4] :
        "<|im_start|>user\nExplain how photosynthesis works in plants, including the light reactions and the Calvin cycle."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    metalmoe *m = metalmoe_load(argv[1], 4096);
    if (!m || metalmoe_load_mtp(m, argv[2]) || metalmoe_gpu_init(m)) return 1;
    int32_t toks[4096], ref[4096], spec[4096];
    int n = tok_encode(metalmoe_tok(m), prompt, (int)strlen(prompt), toks, 2048, 1), nv = metalmoe_n_vocab(m);
    float temp = getenv("SPEC_TEMP") ? (float)atof(getenv("SPEC_TEMP")) : 0;
    int top_k = getenv("SPEC_TOPK") ? atoi(getenv("SPEC_TOPK")) : 20;
    float top_p = getenv("SPEC_TOPP") ? (float)atof(getenv("SPEC_TOPP")) : 0.95f;
    metalmoe_set_sampling(m, temp, 0.05f, top_k, top_p, 1);
    #define PICK(lg) metalmoe_sample(lg, nv, temp, 0.05f, top_k, top_p, 1, metalmoe_n_past(m))   // the plain path's token, as the spec path picks

    // warm-up, untimed: page in the weights and both paths' MTP / expert rows (a cold mmap costs more than decoding)
    for (int pass = 0; pass < 2; pass++) {
        int32_t t = argmax(metalmoe_eval_gpu(m, toks, n), nv), out[METALMOE_SPEC_MAX];
        for (int i = 0; i < n_gen / 2; i++) if (pass) metalmoe_spec_next(m, t, out), t = out[0]; else t = argmax(metalmoe_step_gpu(m, t), nv);
        metalmoe_gpu_reset(m);
    }
    // plain greedy; plain[i]: the logits that chose ref[i]
    float *plain = getenv("SPEC_DIFF") ? malloc(sizeof(float) * nv * n_gen) : NULL, *lg0 = metalmoe_eval_gpu(m, toks, n);
    ref[0] = PICK(lg0);
    if (plain) memcpy(plain, lg0, sizeof(float) * nv);
    double t0 = now();
    for (int i = 1; i < n_gen; i++) {
        float *lg = metalmoe_step_gpu(m, ref[i - 1]);
        ref[i] = PICK(lg);
        if (plain) memcpy(plain + (size_t)nv * i, lg, sizeof(float) * nv);
    }
    double t_ref = now() - t0;

    // speculative
    metalmoe_gpu_reset(m);
    spec[0] = PICK(metalmoe_eval_gpu(m, toks, n));
    int g = 1, steps = 0;
    t0 = now();
    while (g < n_gen) {
        int32_t out[METALMOE_SPEC_MAX];
        int k = metalmoe_spec_next(m, spec[g - 1], out);
        if (k < 0) { fprintf(stderr, "spec_next failed\n"); return 1; }
        if (plain && g + k <= n_gen) {   // SPEC_DIFF: verify rows vs the plain logits of the same positions
            for (int r = 0; r < k; r++) {
                double md = 0; const float *a = lg0 + (size_t)nv * r, *b = plain + (size_t)nv * (g + r);
                for (int i = 0; i < nv; i++) { double d = fabs(a[i] - b[i]); if (d > md) md = d; }
                printf("gen %d row %d k %d maxdiff %.4f\n", g + r, r, k, md);
            }
        }
        for (int i = 0; i < k && g < n_gen; i++) spec[g++] = out[i];
        steps++;
    }
    double t_spec = now() - t0;

    int same = 0;
    while (same < n_gen && ref[same] == spec[same]) same++;
    printf("prompt %d tok | plain %.1f tok/s | spec %.1f tok/s (%.2fx) | %.2f tok/step | identical %d/%d\n",
           n, (n_gen - 1) / t_ref, (n_gen - 1) / t_spec, t_ref / t_spec, (double)(n_gen - 1) / steps, same, n_gen);
    if (same < n_gen) {   // the plain run's top-2 logit gap there: a near tie flips under T=2 vs T=1 rounding
        metalmoe_gpu_reset(m);
        float *lg = metalmoe_eval_gpu(m, toks, n);
        for (int i = 0; i < same; i++) lg = metalmoe_step_gpu(m, ref[i]);
        int a = argmax(lg, nv); float t1 = lg[a], t2 = -1e30f;
        for (int i = 0; i < nv; i++) if (i != a && lg[i] > t2) t2 = lg[i];
        printf("plain top-2 gap at %d: %.4f (spec token logit gap %.4f)\n", same, t1 - t2, t1 - lg[spec[same]]);
        char p[256]; int l;
        printf("first difference at %d: plain %d spec %d\n", same, ref[same], spec[same]);
        printf("plain: "); for (int i = 0; i < n_gen; i++) { l = tok_piece(metalmoe_tok(m), ref[i], p, sizeof p); fwrite(p, 1, l, stdout); } printf("\n");
        printf("spec:  "); for (int i = 0; i < n_gen; i++) { l = tok_piece(metalmoe_tok(m), spec[i], p, sizeof p); fwrite(p, 1, l, stdout); } printf("\n");
    }
    return same == n_gen ? 0 : 2;
}
