// DSpark drafter against Inkling 2's own greedy decoding. CPU: at every generated position the drafter proposes 7
// tokens after the target's pick; the report is how many lead the continuation the target then produced.
// gpu: speculative decoding (ink2_spec_next) against plain GPU decoding: the same tokens, tokens per step, speed.
// usage: ink2_dspark_test model.gguf mtp.safetensors [gpu] [n_gen] ["prompt"]
#include "ink2_dspark.h"
#include "inkling2.h"
#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int gpu_main(const char *model, const char *mtp, int n_gen, const char *prompt) {
    int32_t toks[4096], ref[4096], got[4096 + 8];
    ink2 *m = ink2_load(model, 4096);
    if (!m || ink2_gpu_init(m, NULL)) return 1;
    ink2_dspark *d = ink2_dspark_load(m, mtp);
    int n = tok_encode(ink2_tok(m), prompt, strlen(prompt), toks, 2048, 1), V = ink2_n_vocab(m);
    if (!d || n <= 0 || n + n_gen + 8 > 4096) return 1;
    for (int pass = 0; pass < 2; pass++) {   // the first pass warms up (pages the weights in)
        ink2_reset(m);
        const float *lg = ink2_eval_gpu(m, toks, n);
        double t0 = now();
        for (int i = 0; i < n_gen; i++) { ref[i] = argmax(lg, V); lg = ink2_eval_gpu(m, &ref[i], 1); }
        double t_plain = now() - t0;
        ink2_reset(m);
        lg = ink2_eval_gpu(m, toks, n);
        int32_t last = argmax(lg, V), out[INK2_DSPARK_MAX + 1];
        long s0, k0; ink2_dspark_stats(d, &s0, &k0);
        int ng = 0;
        t0 = now();
        while (ng < n_gen) {
            got[ng++] = last;
            int k = ink2_spec_next(d, last, out);
            if (k < 0) { fprintf(stderr, "spec step failed\n"); return 1; }
            for (int j = 0; j < k - 1; j++) got[ng++] = out[j];
            last = out[k - 1];
        }
        double t_spec = now() - t0;
        long s1, k1; ink2_dspark_stats(d, &s1, &k1);
        int same = 0;
        while (same < n_gen && got[same] == ref[same]) same++;
        if (pass) {
            for (int i = 0; i < n_gen; i++) { char s[64]; s[tok_piece(ink2_tok(m), got[i], s, 63)] = 0; fputs(s, stdout); }
            printf("\n%s (first %d of %d tokens as plain decoding)\n", same == n_gen ? "SAME" : "DIFFERENT", same, n_gen);
            printf("plain %.1f ms/token, speculative %.1f ms/token (%.2fx), %.2f tokens per step\n", t_plain * 1e3 / n_gen,
                   t_spec * 1e3 / ng, t_plain / n_gen / (t_spec / ng), (double)(k1 - k0) / (s1 - s0));
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: ink2_dspark_test model.gguf mtp.safetensors [gpu] [n_gen] [prompt]\n"); return 2; }
    int gpu = argc > 3 && !strcmp(argv[3], "gpu");
    if (gpu) { for (int i = 3; i + 1 < argc; i++) argv[i] = argv[i + 1]; argc--; }
    int n_gen = argc > 3 ? atoi(argv[3]) : 48;
    const char *prompt = argc > 4 ? argv[4] :
        "<|message_user|>Write a C function that returns the sum of an int array, then explain it briefly.<|end_message|>"
        "<|message_assistant|>";
    if (gpu) return gpu_main(argv[1], argv[2], n_gen, prompt);
    int32_t toks[4096];
    ink2 *m = ink2_load(argv[1], 4096);
    if (!m) return 1;
    int n = tok_encode(ink2_tok(m), prompt, strlen(prompt), toks, 2048, 1);
    ink2_dspark *d = ink2_dspark_load(m, argv[2]);
    if (!d || n <= 0) return 1;
    float *lg = NULL;
    for (int i = 0; i < n; i++) { lg = ink2_step(m, toks[i]); ink2_dspark_ctx(d, i); }
    int32_t drafts[512][INK2_DSPARK_MAX];
    int total = n + n_gen;
    for (int p = n; p < total; p++) {   // the target's pick for position p is the anchor; then the target evaluates it
        toks[p] = argmax(lg, ink2_n_vocab(m));
        ink2_dspark_draft(d, toks[p], p, INK2_DSPARK_MAX, drafts[p - n]);
        lg = ink2_step(m, toks[p]); ink2_dspark_ctx(d, p);
        char s[64]; s[tok_piece(ink2_tok(m), toks[p], s, 63)] = 0; fputs(s, stdout); fflush(stdout);
    }
    toks[total] = argmax(lg, ink2_n_vocab(m));
    int hit[INK2_DSPARK_MAX] = {0}, steps = 0; double run = 0;
    for (int p = n; p + INK2_DSPARK_MAX < total; p++, steps++) {
        int k = 0;
        while (k < INK2_DSPARK_MAX && drafts[p - n][k] == toks[p + 1 + k]) k++;
        run += k;
        for (int j = 0; j < k; j++) hit[j]++;
    }
    printf("\n%d steps: %.2f drafts accepted per step (%.2f tokens per target pass)\naccepted at depth:", steps, run / steps, 1 + run / steps);
    for (int j = 0; j < INK2_DSPARK_MAX; j++) printf(" %.2f", (double)hit[j] / steps);
    printf("\n");
    return 0;
}
