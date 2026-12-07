// Perplexity on the GPU path: prefill the first n_prefill tokens of a text, then feed the next n_score one by one
// (teacher-forced decode) and score each prediction. Prints the perplexity of the scored tokens, the decode speed and
// the expert cache counters, so cache / shadow settings can be compared on the same text.
// usage: ppl model-00001.gguf text-file [n_prefill=512] [n_score=512]
#include "metalmoe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static double nll(const float *lg, int nv, int tok) {
    double mx = -INFINITY, z = 0;
    for (int j = 0; j < nv; j++) if (lg[j] > mx) mx = lg[j];
    for (int j = 0; j < nv; j++) z += exp(lg[j] - mx);
    return mx + log(z) - lg[tok];
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: ppl model-00001.gguf text-file [n_prefill] [n_score]\n"); return 1; }
    int np = argc > 3 ? atoi(argv[3]) : 512, ns = argc > 4 ? atoi(argv[4]) : 512;
    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    static char text[1 << 21]; size_t len = fread(text, 1, sizeof text - 1, f); fclose(f);
    metalmoe *m = metalmoe_load(argv[1], np + ns + 16);
    if (!m || metalmoe_gpu_init(m)) return 1;
    int32_t *t = malloc(sizeof *t * (len + 16));
    int n = tok_encode(metalmoe_tok(m), text, (int)len, t, (int)len + 16, 1), nv = metalmoe_n_vocab(m);
    if (np < 1 || n < np + ns + 1) { fprintf(stderr, "text too short: %d tokens, need %d\n", n, np + ns + 1); return 1; }
    double t0 = now(), sum = 0;
    float *lg = metalmoe_eval_gpu(m, t, np);
    double t1 = now();
    for (int i = np; i < np + ns; i++) {
        sum += nll(lg, nv, t[i]);
        lg = metalmoe_step_gpu(m, t[i]);
    }
    double t2 = now();
    uint64_t hits, loads; int slots;
    metalmoe_gpu_expert_cache_stats(m, &hits, &loads, &slots, NULL, NULL);
    uint64_t sh = metalmoe_gpu_expert_shadowed(m);
    printf("ppl %.4f over %d tokens | prefill %d tok %.0f tok/s | decode %.1f ms/tok | cache %d slots, %llu loads, "
           "%llu of %llu routings shadowed (%.1f%%)\n", exp(sum / ns), ns, np, np / (t1 - t0), (t2 - t1) / ns * 1e3, slots,
           (unsigned long long)loads, (unsigned long long)sh, (unsigned long long)hits, 100.0 * sh / (hits ? hits : 1));
    return 0;
}
