// last-token logits of a long prompt: sparse fa (gathers only the selected QSA pools) vs the masked dense walk.
// usage: sparse_cmp model-00001.gguf text-file [n_ctx]. Sparse engages past 4x the pool budget (~8k tokens).
#include "metalmoe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
    FILE *f = fopen(argv[2], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *text = malloc(n + 1); fread(text, 1, n, f); text[n] = 0;
    metalmoe *m = metalmoe_load(argv[1], argc > 3 ? atoi(argv[3]) : 8192); metalmoe_gpu_init(m);
    int nv = metalmoe_n_vocab(m); int32_t *toks = malloc((n + 16) * 4);
    int nt = tok_encode(metalmoe_tok(m), text, (int)n, toks, (int)n + 16, 1);
    metalmoe_eval_gpu(m, toks, 64); metalmoe_gpu_reset(m);
    float *r[2]; double dt[2];
    for (int k = 0; k < 2; k++) {
        if (k) setenv("METALMOE_FA_DENSE", "1", 1);
        metalmoe_gpu_reset(m);
        double t0 = now(); float *a = metalmoe_eval_gpu(m, toks, nt); dt[k] = now() - t0;
        r[k] = malloc(nv * 4); memcpy(r[k], a, nv * 4);
    }
    double ma = 0, mb = 0, sab = 0, sa = 0, sb = 0, md = 0; int ia = 0, ib = 0;
    for (int j = 0; j < nv; j++) { ma += r[0][j]; mb += r[1][j]; if (r[0][j] > r[0][ia]) ia = j; if (r[1][j] > r[1][ib]) ib = j; }
    ma /= nv; mb /= nv;
    for (int j = 0; j < nv; j++) { double x = r[0][j] - ma, y = r[1][j] - mb; sab += x * y; sa += x * x; sb += y * y; if (fabs(r[0][j] - r[1][j]) > md) md = fabs(r[0][j] - r[1][j]); }
    printf("%d tokens | sparse %.0f tok/s, masked %.0f tok/s | corr %.6f maxdiff %.4g argmax %d/%d\n", nt, nt / dt[0], nt / dt[1], sab / sqrt(sa * sb), md, ia, ib);
    return 0;
}
