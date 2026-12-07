// Times the Metal path alone: prompt fed token by token, then greedy generation.
// usage: gpu_bench model-00001.gguf [n_gen]
#include "metalmoe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

int main(int argc, char **argv) {
    const char *prompt = "<|im_start|>user\nWrite a haiku about the sea.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    int n_gen = argc > 2 ? atoi(argv[2]) : 64;
    metalmoe *m = metalmoe_load(argv[1], 4096);
    if (!m || metalmoe_gpu_init(m)) return 1;
    const tokenizer *t = metalmoe_tok(m);
    int32_t toks[512];
    int n = tok_encode(t, prompt, (int)strlen(prompt), toks, 512, 1), nv = metalmoe_n_vocab(m);
    double t0 = now();
    float *lg = NULL;
    for (int i = 0; i < n; i++) lg = metalmoe_step_gpu(m, toks[i]);
    double t1 = now();
    metalmoe_gpu_prof_dump();   // reset counters; prints the prompt's stages under METALMOE_PROF
    int gen = 0;
    for (; gen < n_gen; gen++) {
        int id = argmax(lg, nv);
        if (tok_is_eog(t, id)) break;
        char p[128]; int l = tok_piece(t, id, p, sizeof p);
        fwrite(p, 1, l, stdout); fflush(stdout);
        lg = metalmoe_step_gpu(m, id);
    }
    double t2 = now();
    fprintf(stderr, "generation:\n");
    metalmoe_gpu_prof_dump();
    printf("\n[prompt %d tok %.1f ms/tok | gen %d tok %.1f ms/tok = %.1f tok/s]\n", n, (t1 - t0) / n * 1e3, gen, (t2 - t1) / gen * 1e3, gen / (t2 - t1));
    return 0;
}
