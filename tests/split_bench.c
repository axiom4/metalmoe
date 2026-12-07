// Decode speed at long context for several split-K settings of the decode attention, interleaved.
// Prefill once, cool down, then per round time each setting over the same positions (n_past is rewound: the
// recurrent state drifts, the timing does not). Median of the rounds.
// usage: split_bench model-00001.gguf text-file [cooldown_s]
#include "metalmoe_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

extern int att_split_keys, att_split_max;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

enum { STEPS = 64, ROUNDS = 5 };
static const int cfg[][2] = { { 64, 1 }, { 32, 64 }, { 64, 64 }, { 128, 32 }, { 128, 64 }, { 64, 128 }, { 256, 128 } };
#define NCFG (int)(sizeof cfg / sizeof *cfg)

int main(int argc, char **argv) {
    FILE *f = fopen(argv[2], "rb"); if (!f) return 1;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *text = malloc(n + 1); fread(text, 1, n, f); text[n] = 0;
    int cool = argc > 3 ? atoi(argv[3]) : 60;
    metalmoe *m = metalmoe_load(argv[1], 32768);
    if (!m || metalmoe_gpu_init(m)) return 1;
    int32_t *toks = malloc((n + 16) * 4);
    int nt = tok_encode(metalmoe_tok(m), text, (int)n, toks, (int)n + 16, 1), N = nt - STEPS;
    metalmoe_eval_gpu(m, toks, N);
    sleep(cool);
    double t[NCFG][ROUNDS];
    for (int r = 0; r < ROUNDS; r++)
        for (int c = 0; c < NCFG; c++) {
            att_split_keys = cfg[c][0]; att_split_max = cfg[c][1];
            m->n_past = N;
            double t0 = now();
            for (int i = 0; i < STEPS; i++) metalmoe_step_gpu(m, toks[N + i]);
            t[c][r] = now() - t0;
            sleep(2);
        }
    printf("context %d, %d steps, median of %d rounds after %d s cooldown\n", N, STEPS, ROUNDS, cool);
    for (int c = 0; c < NCFG; c++) {
        qsort(t[c], ROUNDS, sizeof(double), cmpd);
        printf("  keys %3d max %3d: %5.1f tok/s  (min %.1f max %.1f)\n", cfg[c][0], cfg[c][1], STEPS / t[c][ROUNDS / 2],
               STEPS / t[c][ROUNDS - 1], STEPS / t[c][0]);
    }
    return 0;
}
